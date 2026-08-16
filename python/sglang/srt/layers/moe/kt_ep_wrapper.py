# SPDX-License-Identifier: Apache-2.0
"""
KT Expert Parallelism Wrapper for MoE layers.

This module provides a generic wrapper that enables CPU-GPU expert parallelism
for any MoE quantization method. It coordinates parallel execution of GPU experts
(using any quantization method) and CPU experts (using AMX/AVX instructions).

Staging/overlap ("P4") environment variables:

    KT_P4_OVERLAP=1
        Overlap CPU-side expert weight staging for layer N+1 with GPU compute
        for layer N during the full-GPU-experts prefill shortcut, using two
        alternating SharedFullContext slots. KT_FULLCTX_PREBUILD=1 builds both
        slots at boot instead of the first two layers of the first request.
        KT_P4_MIN_FREE_GB (default 6.0) is the safety floor before arming.

    KT_P4_REPACK=1
        Have the CPU-side stager write marlin-final bytes directly (see
        p4-repack.hpp in the kt-kernel package), skipping the GPU-side
        postprocess. Required for KT_SKIP_RESIDENT below (it depends on
        resident and staged bytes being provably identical).

    KT_SKIP_RESIDENT=1 / KT_SKIP_RESIDENT_CHECK=1
        Skip re-staging experts that are already GPU-resident on a full-GPU
        prefill pass (they're byte-identical under KT_P4_REPACK) instead of
        re-streaming all 256 from CPU stores. _CHECK runs a bitwise audit of
        every resident expert's staged-vs-live bytes; enable when validating
        a change to the residency selector or the repack path, not in
        steady-state production.

    KT_P4_AFFINITY_RESTORE (default on)
        The staging entry points pin the calling thread to a NUMA-local core
        for the duration of the write; restore the prior affinity mask on
        every exit path. Leave this on -- see the comment at its wrapper
        definition for what regressed before it existed.

    KT_STAGE_SLOTS (default 2)
        Double-buffering depth for the CPU-expert write pipeline.

    KT_DEFER_DISTANCE
        Distance-k deferred-expert execution lane (see [KT-DEFDIST] in the
        kt-kernel package). Measured as a net loss on this workload and not
        wired into any active configuration; kept as a documented negative
        result, not a knob to reach for.

Diagnostic / escape-hatch environment variables (KT-DEBUG-ONLY; not for prod):

    SGLANG_KT_HYBRID_TIMING=1
        Per-call wall-time breakdown of submit / mask / gpu / sync / merge
        / cpu_wait stages. Logged at DEBUG for layers (0, 5, 20, 35) on TP0.

    SGLANG_KT_HYBRID_TIMING_DEEP=1
        Insert torch.cuda.synchronize() at each timing stage so DEEP numbers
        reflect real GPU work rather than async-launch return time. Slows
        decode meaningfully; only enable for one-shot triage.

    SGLANG_KT_HYBRID_NO_CPU_STREAM=1
        Collapse the CPU-experts CUDA stream onto the main stream. Useful
        when isolating regressions caused by the multi-stream submit path.

    SGLANG_KT_BYPASS_GPU_MOE=1
        Force GPU-experts apply() to a zero return; routed expert output
        comes purely from the CPU side. "Plan-C" fallback for diagnosing
        whether a regression sits in the GPU MoE path or the merge math.
"""

import copy
import ctypes
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, replace
from multiprocessing import shared_memory
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from sglang.srt.layers.quantization.base_config import FusedMoEMethodBase
from sglang.srt.layers.quantization.marlin_utils import marlin_permute_scales
from sglang.srt.utils import get_compiler_backend, is_cuda

# Staging copy-pipeline depth (default 2 = original double-buffering; raise via env)
_KT_STAGE_SLOTS = int(os.environ.get("KT_STAGE_SLOTS", "2"))
# [P4-PY] C++ repack-during-write armed => python GPU postprocess must be a no-op
# (same env as the kt-kernel side; p4_repack_integration.md §7 Step 0).
_KT_P4_REPACK = os.environ.get("KT_P4_REPACK", "0") == "1"
# [SKIPRES] resident-expert staging skip (W3): see patches/skipres/patch_skipres.py
_KT_SKIP_RESIDENT = os.environ.get("KT_SKIP_RESIDENT", "0") == "1"
_KT_SKIP_RESIDENT_CHECK = os.environ.get("KT_SKIP_RESIDENT_CHECK", "0") == "1"
_KT_TRANSPOSE_SCRATCH = {}  # (shape,dtype)->preallocated buffer, reused across layers (Lever A)

if is_cuda():
    from sglang.jit_kernel.gptq_marlin_repack import gptq_marlin_repack

if TYPE_CHECKING:
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.server_args import ServerArgs

try:
    from kt_kernel import KTMoEWrapper, generate_gpu_experts_masks

    KTRANSFORMERS_AVAILABLE = True
except ImportError:
    KTRANSFORMERS_AVAILABLE = False


logger = logging.getLogger(__name__)

# Global cache for GPU experts masks (initialized once per session)
_KT_GPU_EXPERTS_MASKS: Optional[torch.Tensor] = None


@dataclass
class KTConfig:
    """Configuration for KTransformers heterogeneous computing CPU part.

    Args:
        layer_idx: Layer index in the model
        gpu_experts_mask: Boolean tensor of shape [num_experts] indicating which experts are on GPU
        cpuinfer_threads: Number of CPU inference threads
        threadpool_count: Number of thread pools for CPU computation
        numa_nodes: Optional explicit NUMA node ids for each KT threadpool
        weight_path: Path to CPU quantized weights
        chunked_prefill_size: Chunk size for prefill computation
        method: CPU computation method (e.g., "int4")
        num_layers: Total number of layers in the model (optional)
        gpu_prefill_token_threshold: token threshold for enabling full GPU fallback
        kt_enable_dynamic_expert_update: Enable dynamic GPU expert updates based on runtime statistics
        expert_lora_path: Optional PEFT adapter directory for KT CPU expert LoRA
    """

    layer_idx: int
    gpu_experts_mask: torch.Tensor  # bool tensor of shape [num_experts]
    cpuinfer_threads: int
    threadpool_count: int
    weight_path: str
    chunked_prefill_size: int
    max_deferred_experts_per_token: int
    method: str
    numa_nodes: Optional[List[int]] = None
    num_layers: Optional[int] = None
    gpu_prefill_token_threshold: Optional[int] = None
    kt_enable_dynamic_expert_update: bool = False
    expert_lora_path: Optional[str] = None


@dataclass
class KTExpertLoraWeights:
    gate_lora_a: torch.Tensor
    gate_lora_b: torch.Tensor
    up_lora_a: torch.Tensor
    up_lora_b: torch.Tensor
    down_lora_a: torch.Tensor
    down_lora_b: torch.Tensor
    rank: int
    alpha: float


_KT_SFT_METHOD_BY_INFERENCE_METHOD = {
    "AMXBF16": "AMXBF16_SFT",
    "BF16": "AMXBF16_SFT",
    "AMXINT8": "AMXINT8_SFT",
    "AMXINT4": "AMXINT4_SFT",
}


def _map_kt_method_to_sft_method(method: str) -> str:
    normalized = method.upper()
    if normalized in _KT_SFT_METHOD_BY_INFERENCE_METHOD:
        return _KT_SFT_METHOD_BY_INFERENCE_METHOD[normalized]
    raise ValueError(
        f"--kt-expert-lora-path currently supports only AMX/BF16 SFT-compatible "
        f"KT methods {sorted(_KT_SFT_METHOD_BY_INFERENCE_METHOD)}, got {method!r}."
    )


def _load_adapter_config(adapter_path: Path) -> Tuple[Optional[int], float]:
    config_path = adapter_path / "adapter_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"KT expert LoRA adapter config not found: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    rank = config.get("r")
    if rank is not None:
        rank = int(rank)
    alpha = float(config.get("lora_alpha", rank if rank is not None else 1.0))
    return rank, alpha


def _find_adapter_weight_file(adapter_path: Path) -> Path:
    preferred = adapter_path / "adapter_model.safetensors"
    if preferred.is_file():
        return preferred
    candidates = sorted(adapter_path.glob("*.safetensors"))
    if not candidates:
        raise FileNotFoundError(
            f"No safetensors adapter weights found under {adapter_path}"
        )
    if len(candidates) > 1:
        logger.warning(
            "Multiple safetensors files found under %s; using %s for KT expert LoRA",
            adapter_path,
            candidates[0],
        )
    return candidates[0]


def _get_expert_lora_tensor(
    state_dict: Dict[str, torch.Tensor],
    layer_idx: int,
    expert_idx: int,
    proj_name: str,
    lora_name: str,
) -> torch.Tensor:
    suffixes = [
        f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}.{lora_name}.weight",
        f"model.layers.{layer_idx}.mlp.experts.{expert_idx}.{proj_name}.{lora_name}.default.weight",
    ]
    prefixes = ["", "base_model.", "base_model.model.", "base_model.model.model."]
    for suffix in suffixes:
        for prefix in prefixes:
            key = prefix + suffix
            if key in state_dict:
                return state_dict[key]
    for key, tensor in state_dict.items():
        if any(key.endswith(suffix) for suffix in suffixes):
            return tensor
    raise KeyError(
        f"Missing KT expert LoRA tensor for layer={layer_idx}, expert={expert_idx}, "
        f"proj={proj_name}, lora={lora_name}. Expected suffix like {suffixes[0]!r}."
    )


_KT_LORA_STATE_DICT_CACHE: Dict[str, Dict[str, torch.Tensor]] = {}


def _load_kt_expert_lora_weights(
    adapter_path: str,
    layer_idx: int,
    num_experts: int,
    hidden_size: int,
    moe_intermediate_size: int,
    dtype: torch.dtype = torch.bfloat16,
) -> KTExpertLoraWeights:
    adapter_dir = Path(adapter_path)
    rank_from_config, alpha = _load_adapter_config(adapter_dir)
    weight_file = _find_adapter_weight_file(adapter_dir)
    weight_file_str = str(weight_file)
    if weight_file_str not in _KT_LORA_STATE_DICT_CACHE:
        from safetensors.torch import load_file

        _KT_LORA_STATE_DICT_CACHE[weight_file_str] = load_file(
            weight_file_str, device="cpu"
        )
    state_dict = _KT_LORA_STATE_DICT_CACHE[weight_file_str]
    sample = _get_expert_lora_tensor(
        state_dict, layer_idx, 0, "gate_proj", "lora_A"
    )
    rank = rank_from_config or int(sample.shape[0])
    if int(sample.shape[0]) != rank:
        raise ValueError(
            f"KT expert LoRA rank mismatch for layer {layer_idx}: "
            f"adapter_config r={rank}, sample tensor rank={int(sample.shape[0])}"
        )

    # SGLang may set the default torch device to CUDA during model loading.
    # KT SFT CPU kernels consume raw host pointers, so these adapter staging
    # buffers must be explicitly allocated on CPU.
    device = torch.device("cpu")
    gate_lora_a = torch.zeros((num_experts, rank, hidden_size), dtype=dtype, device=device)
    gate_lora_b = torch.zeros((num_experts, moe_intermediate_size, rank), dtype=dtype, device=device)
    up_lora_a = torch.zeros((num_experts, rank, hidden_size), dtype=dtype, device=device)
    up_lora_b = torch.zeros((num_experts, moe_intermediate_size, rank), dtype=dtype, device=device)
    down_lora_a = torch.zeros((num_experts, rank, moe_intermediate_size), dtype=dtype, device=device)
    down_lora_b = torch.zeros((num_experts, hidden_size, rank), dtype=dtype, device=device)

    targets = [
        ("gate_proj", "lora_A", gate_lora_a),
        ("gate_proj", "lora_B", gate_lora_b),
        ("up_proj", "lora_A", up_lora_a),
        ("up_proj", "lora_B", up_lora_b),
        ("down_proj", "lora_A", down_lora_a),
        ("down_proj", "lora_B", down_lora_b),
    ]
    for expert_idx in range(num_experts):
        for proj_name, lora_name, dst in targets:
            tensor = _get_expert_lora_tensor(
                state_dict, layer_idx, expert_idx, proj_name, lora_name
            )
            if tuple(tensor.shape) != tuple(dst[expert_idx].shape):
                raise ValueError(
                    f"KT expert LoRA shape mismatch for layer={layer_idx}, "
                    f"expert={expert_idx}, {proj_name}.{lora_name}: expected "
                    f"{tuple(dst[expert_idx].shape)}, got {tuple(tensor.shape)}"
                )
            dst[expert_idx].copy_(tensor.to(dtype=dtype, device=device))

    return KTExpertLoraWeights(
        gate_lora_a=gate_lora_a.contiguous(),
        gate_lora_b=gate_lora_b.contiguous(),
        up_lora_a=up_lora_a.contiguous(),
        up_lora_b=up_lora_b.contiguous(),
        down_lora_a=down_lora_a.contiguous(),
        down_lora_b=down_lora_b.contiguous(),
        rank=rank,
        alpha=alpha,
    )


_SHARED_FULL_CONTEXT = None
_KT_FULLCTX_PREBUILT = set()  # [KT-FULLCTX-PREBUILD] layer_idx already warmed through full-context
_SHARED_STAGING_BUFFER = None  # Global shared staging buffer for all MoE layers


# ============================================================================
# [P4-OVERLAP] Cross-layer staging/compute overlap for the full-GPU prefill
# path. Design: server_state/2026-07-16_p4_staging_recon.txt (P4).
#
# With --kt-gpu-prefill-token-threshold, each MoE layer's full-GPU prefill is
# strictly serial today: stage(N) [~118 ms, PCIe-floor-bound] -> compute(N)
# [~90-260 ms at 32k]. Staging cannot be shrunk, only HIDDEN. When armed
# (KT_P4_OVERLAP=1), TWO SharedFullContext slots (A/B) alternate by MoE-layer
# ordinal, and ONE persistent worker thread stages layer N+1 into the idle
# slot while layer N's kernels run. Default OFF = the legacy singleton path,
# byte-for-byte semantics.
#
# How each recon risk is handled:
#  R1 VRAM +5.4GB: the second context is built ONLY when armed, always on the
#     main thread, gated by a free-VRAM check (KT_P4_MIN_FREE_GB, default
#     6.0). If it fails, P4 self-disables and adopts slot A as the legacy
#     singleton (no VRAM wasted, serving continues serially).
#  R2 GIL contention: the staging thread's ~110 ms Python dispatch loop
#     contends with main-thread launches. Accepted: the main thread spends
#     the bulk of the window blocked in torch.cuda.synchronize (GIL
#     released); kt-kernel writes + cudaMemcpyAsync release the GIL in C++.
#     KT_BATCHED_REPACK is deliberately forced OFF for async loads (it
#     touches the ambient stream + a module-global scratch — unsafe from a
#     worker thread; it is honored unchanged for synchronous loads).
#  R3 kt-kernel concurrency: submit/sync_write_weight_scale_to_buffer runs on
#     the worker thread. Within one full-GPU forward the CPU expert pools are
#     otherwise idle (the full-GPU branch never submits CPU expert work), and
#     do_numa_job is mutex-serialized since the CREATEFIX/bs1fix kt-kernel
#     rebuild. Residual window: a stale mispredicted job (aborted forward)
#     could overlap the NEXT forward's CPU decode for <~120 ms — rare,
#     bounded, and the consumer drains stale jobs before reusing a slot.
#  R4 slot lifetime vs dynamic expert update: a slot is released only AFTER
#     apply() AND _update_gpu_experts_from_batch() (which reads
#     ctx.gpu_layer) — see the _p4_release_slot call at the end of the
#     full-GPU branch; both are torch.cuda.synchronize-bracketed there.
#  R5 sync removal / SHM-ring safety: each SharedFullContext owns its own
#     uuid-named POSIX-SHM pinned ring (slots NEVER share staging buffers).
#     load()'s device-wide syncs are skipped only for ASYNC loads; the async
#     staging tail records the slot-ready event on post_stream and HOST-
#     DRAINS post_stream, which (a) keeps the KTPROF/prepare-weight timing
#     logs truthful and (b) makes the ring safe for that slot's next round.
#  R6 boot: contexts are ONLY built on the main thread; with
#     KT_FULLCTX_PREBUILD=1 (live) both slots are built during boot warmup
#     (the first two MoE layers to prebuild). A warning is logged if PREBUILD
#     is off, because slot B would then build mid-serving (MoE-pool-creation-
#     race lesson). The worker thread + per-slot CUDA events are created at
#     driver init / context build (boot), never mid-serving.
#  R7 SM contention from post_stream repack kernels during compute N:
#     accepted as minor vs the 32k GEMMs (recon estimate); no mitigation.
#
# NOTE: _prepare_weight_int4 pins the CALLING thread to a NUMA-local core via
# os.sched_setaffinity for the duration of each full-GPU-layer write -- on the
# legacy/synchronous path that is the MAIN scheduler thread. This used to leak
# (the pin was never released, so the thread issuing every CUDA launch for the
# rest of the process spent its life on one core -- see KT_P4_AFFINITY_RESTORE
# in the module docstring). The staging entry points now restore the prior
# affinity mask on every exit path; the pin itself is intentional and stays.
import queue as _p4_queue
import threading as _p4_threading

_KT_P4_OVERLAP = os.environ.get("KT_P4_OVERLAP", "0") == "1"
# [P4-SUBSPLIT] sub-layer staged/compute overlap: number of staging chunks per layer (0/1 = off).
_KT_P4_SUBSPLIT = int(os.environ.get("KT_P4_SUBSPLIT", "0") or "0")
_KT_P4_SUBSPLIT_CHECK = os.environ.get("KT_P4_SUBSPLIT_CHECK", "0") == "1"
_KT_P4_MIN_FREE_GB = float(os.environ.get("KT_P4_MIN_FREE_GB", "6.0"))
_KT_P4_REGISTRY: Dict[int, tuple] = {}  # layer_idx -> (method, layer, kt_config)
_KT_P4_DRIVER = None
_KT_P4_LOGGED = set()


def _p4_log_once(key, level, msg, *args):
    """One-shot logging so hot paths never spam."""
    if key in _KT_P4_LOGGED:
        return
    _KT_P4_LOGGED.add(key)
    logger.log(level, msg, *args)


def _p4_subsplit_full_gpu(method, layer, dispatch_output):
    """[P4-SUBSPLIT] Sub-layer staging/compute overlap on the legacy singleton.

    Experts are staged in C chunks; each chunk's masked additive apply() runs
    while the NEXT chunk stages (CPU kt-writes + H2D DMA under the running
    grouped-GEMM). Zero extra VRAM (no second context). Returns
    (ctx, combine_input, t_compute) or None => caller uses the legacy path.
    """
    global _SHARED_FULL_CONTEXT
    ctx = None
    try:
        if get_tensor_model_parallel_world_size() != 1:
            _p4_log_once("subsplit-tp", logging.WARNING,
                         "[P4-SUBSPLIT] requires TP world size 1; using legacy path")
            return None
        if os.environ.get("KT_P4_REPACK") != "1":
            _p4_log_once("subsplit-norepack", logging.WARNING,
                         "[P4-SUBSPLIT] requires KT_P4_REPACK=1 (GPU postprocess must be a "
                         "no-op so chunk readiness == its H2D copies); using legacy path")
            return None
        if _SHARED_FULL_CONTEXT is None:
            _SHARED_FULL_CONTEXT = SharedFullContext(
                layer=layer,
                init_args=method._full_init_args,
                global_num_experts=method.global_num_experts,
                moe_runner_config=method.moe_runner_config,
            )
        ctx = _SHARED_FULL_CONTEXT
        if not _p4_ctx_is_int4(ctx):
            _p4_log_once("subsplit-quant", logging.WARNING,
                         "[P4-SUBSPLIT] INT4 Marlin path only; using legacy path")
            return None

        num_experts = int(ctx.gpu_layer.num_experts)
        C = max(2, min(int(_KT_P4_SUBSPLIT), 16))
        bounds = [(num_experts * k) // C for k in range(C + 1)]

        # load()'s prelude: rebind original params/buffers + the synchronous
        # load's device-wide bracket (main thread, before any pass launches).
        for name, param in ctx.original_params.items():
            setattr(ctx.gpu_layer, name, param)
        for name, buf in ctx.original_buffers.items():
            ctx.gpu_layer.register_buffer(name, buf)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_compute = time.perf_counter()
        topk_output = dispatch_output.topk_output
        ids = topk_output.topk_ids
        neg1 = torch.full_like(ids, -1)
        acc = None
        r = None
        for k in range(C):
            lo, hi = bounds[k], bounds[k + 1]
            if lo >= hi:
                continue
            # Stage experts [lo, hi): host-blocks until this chunk's copies are
            # physically complete (async-tail host-drains post_stream only, so
            # the previous chunk's still-running apply() is NOT waited on).
            ctx._subsplit_range = (lo, hi)
            ctx._p4_async_load = True
            ctx._p4_slot_ready_event = torch.cuda.Event()
            try:
                ctx._prepare_weight_int4(method.wrapper)
            finally:
                ctx._subsplit_range = None
                ctx._p4_async_load = False
                ctx._p4_slot_ready_event = None
            # Masked additive pass over exactly this chunk's experts (the
            # hybrid path's proven mask -> apply -> sum pattern).
            m_ids = torch.where((ids >= lo) & (ids < hi), ids, neg1)
            m_disp = dispatch_output._replace(
                topk_output=topk_output._replace(topk_ids=m_ids)
            )
            r = ctx.gpu_method.apply(ctx.gpu_layer, m_disp)  # async launch
            acc = r.hidden_states if acc is None else acc + r.hidden_states

        if _KT_P4_SUBSPLIT_CHECK:
            # Equivalence audit: legacy full load + unmasked apply on the same
            # inputs; report deviation (expected: bf16 reassociation ULPs).
            # The audited legacy result is returned (conservative).
            torch.cuda.synchronize()
            ctx.load(
                layer_idx=method.kt_config.layer_idx,
                wrapper=method.wrapper,
                original_layer=layer,
                gpu_experts_mask=method.gpu_experts_mask,
                logical_to_gpu_index=method.logical_to_gpu_index,
            )
            r_full = ctx.gpu_method.apply(ctx.gpu_layer, dispatch_output)
            torch.cuda.synchronize()
            _d = (acc.float() - r_full.hidden_states.float()).abs().max().item()
            _ref = r_full.hidden_states.float().abs().max().item()
            logger.info(
                "[P4-SUBSPLIT-CHECK] layer=%s C=%d tokens=%d maxdiff=%.3e refmax=%.3e",
                getattr(method.kt_config, "layer_idx", "?"), C,
                int(ids.shape[0]), _d, _ref,
            )
            return ctx, r_full, t_compute

        _p4_log_once(
            "subsplit-on", logging.INFO,
            "[P4-SUBSPLIT] active: %d chunks x ~%d experts on the singleton context "
            "(zero extra VRAM)", C, num_experts // C,
        )
        try:
            out = r._replace(hidden_states=acc)
        except AttributeError:
            out = type(r)(hidden_states=acc)
        return ctx, out, t_compute
    except Exception:
        logger.exception("[P4-SUBSPLIT] failed; falling back to the legacy full-GPU load")
        try:
            if ctx is not None:
                ctx._subsplit_range = None
                ctx._p4_async_load = False
                ctx._p4_slot_ready_event = None
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return None


def _p4_register_layer(layer_idx, method, layer, kt_config):
    """[P4-OVERLAP] Module-level registry layer_idx -> (wrapper, layer,
    kt_config), populated at wrapper creation so layer N's forward can launch
    staging for the next MoE layer. Pure dict insert — inert when disarmed."""
    _KT_P4_REGISTRY[int(layer_idx)] = (method, layer, kt_config)


class _P4Slot:
    __slots__ = ("ctx", "free", "job", "ready_ev", "current_layer")

    def __init__(self):
        self.ctx = None                  # SharedFullContext (main-thread built)
        self.free = _p4_threading.Event()  # set == nobody staging into / computing from it
        self.free.set()
        self.job = None                  # pending/in-flight prefetch job (dict)
        self.ready_ev = None             # per-slot torch.cuda.Event, preallocated at build (R6)
        self.current_layer = None


class _P4Driver:
    """One persistent staging worker + a two-slot state machine.

    Ownership rules (this is what makes it race-free):
      * slot.job pointer is mutated ONLY on the main thread (enqueue/take);
        the worker only reads job fields and sets done/error.
      * slot.free is WAITED only by the worker; cleared by whoever starts
        using the slot; SET only by the consumer's release (end of the
        full-GPU branch, after the dyn-expert update — R4).
      * contexts are built ONLY on the main thread (R6).
    """

    def __init__(self):
        self._lock = _p4_threading.Lock()
        self.queue = _p4_queue.Queue()
        self.slots = (_P4Slot(), _P4Slot())
        self.disabled = False
        self._thread = _p4_threading.Thread(
            target=self._worker_loop, name="kt-p4-staging", daemon=True
        )
        self._thread.start()  # created at driver init (boot path), not mid-serving (R6)
        # [P4-OVERLAP] 2026-07-17 round-3 discriminator: async staging ran 260-280ms vs 113ms
        # sync even after the core split. Candidate 1 = GIL handoff starvation (the per-expert
        # dispatch loop makes ~5k tiny GIL acquisitions against a busy main thread; python's
        # default switch interval is 5ms). 10x faster GIL handoff, armed boots only:
        import sys as _p4_sys
        _p4_sys.setswitchinterval(0.0005)
        logger.info("[P4-OVERLAP] sys.setswitchinterval(0.0005) set (GIL-handoff discriminator)")

    # ---- MoE-layer ordinal helpers (registry is fully populated at model
    # build, which strictly precedes any apply()) ----------------------------
    def ordinal(self, layer_idx):
        keys = sorted(_KT_P4_REGISTRY.keys())
        return keys.index(layer_idx)

    def successor(self, layer_idx):
        keys = sorted(_KT_P4_REGISTRY.keys())
        i = keys.index(layer_idx)
        return keys[i + 1] if i + 1 < len(keys) else None

    def disable(self, reason):
        """Self-disable and fall back to the legacy singleton (slot A is
        adopted so its VRAM is not wasted)."""
        global _SHARED_FULL_CONTEXT
        if not self.disabled:
            self.disabled = True
            logger.error(
                "[P4-OVERLAP] disabled: %s — falling back to the legacy "
                "single-context serial path", reason
            )
            if _SHARED_FULL_CONTEXT is None and self.slots[0].ctx is not None:
                _SHARED_FULL_CONTEXT = self.slots[0].ctx

    # ---- worker ------------------------------------------------------------
    def _worker_loop(self):
        while True:
            job = self.queue.get()
            slot = self.slots[job["slot"]]
            ctx = job.get("ctx")
            try:
                # R4/R5: never write a slot a consumer may still be reading.
                # free is set by _p4_release_slot at the end of the previous
                # consumer's full-GPU branch. The timeout keeps the worker
                # alive if a forward crashed mid-branch (job is abandoned;
                # the consumer falls back to a synchronous load).
                if not slot.free.wait(timeout=30.0):
                    raise RuntimeError(
                        "slot %d never freed after 30s — abandoning prefetch "
                        "of layer %s (nothing was written)"
                        % (job["slot"], job["layer_idx"])
                    )
                slot.free.clear()
                method = job["method"]
                torch.cuda.set_device(job["device"])
                # Flags consumed by SharedFullContext.load /
                # _prepare_weight_int4 (this ctx is exclusively ours until
                # done is set): skip device-wide syncs + the ws==1 barrier,
                # record the slot-ready event on post_stream instead.
                ctx._p4_async_load = True
                ctx._p4_slot_ready_event = job["ready_ev"]
                _t0 = time.perf_counter()
                ctx.load(
                    layer_idx=job["layer_idx"],
                    wrapper=method.wrapper,
                    original_layer=job["layer"],
                    gpu_experts_mask=method.gpu_experts_mask,
                    logical_to_gpu_index=method.logical_to_gpu_index,
                )
                job["stage_ms"] = (time.perf_counter() - _t0) * 1000.0
            except BaseException as exc:  # noqa: BLE001 — worker must survive anything
                job["error"] = exc
                logger.exception(
                    "[P4-OVERLAP] async staging failed for layer %s "
                    "(consumer will reload synchronously)", job.get("layer_idx")
                )
            finally:
                try:
                    if ctx is not None:
                        ctx._p4_async_load = False
                        ctx._p4_slot_ready_event = None
                except Exception:
                    pass
                job["done"].set()


def _p4_get_driver():
    global _KT_P4_DRIVER
    if _KT_P4_DRIVER is None:
        _KT_P4_DRIVER = _P4Driver()
    return _KT_P4_DRIVER


def _p4_ctx_is_int4(ctx):
    """Async staging is implemented for the INT4 Marlin path only (the live
    quant). Every other layout keeps the proven serial flow."""
    return not (
        getattr(ctx, "is_mxfp4_quant", False)
        or getattr(ctx, "is_mxfp8_quant", False)
        or ctx.is_fp8_quant
        or ctx.is_fp8_channel_quant
        or ctx.is_bf16_quant
    )


def _p4_build_full_context(method, layer):
    """[P4-OVERLAP] Armed replacement for the singleton _build_full_context.

    Returns a compute-ready SharedFullContext, or None => the caller MUST
    fall through to the legacy singleton path (P4 self-disabled)."""
    drv = _p4_get_driver()
    if drv.disabled:
        return None
    if get_tensor_model_parallel_world_size() != 1:
        # The async load skips the per-expert dist.barrier and issues no
        # collectives from the worker thread — only valid at ws==1 (live).
        drv.disable(
            "tensor-parallel world size != 1 (staging-thread barriers/"
            "collectives are not thread-safe under TP)"
        )
        return None

    lid = int(method.kt_config.layer_idx)
    s = drv.ordinal(lid) % 2  # slots alternate by MoE-layer ordinal
    slot = drv.slots[s]

    if slot.ctx is None:
        # R6: contexts are built on the MAIN thread only. With
        # KT_FULLCTX_PREBUILD=1 (live) this happens during boot warmup — the
        # first two prebuilt MoE layers build slots A and B.
        if os.environ.get("KT_FULLCTX_PREBUILD") != "1":
            _p4_log_once(
                "noprebuild", logging.WARNING,
                "[P4-OVERLAP] KT_FULLCTX_PREBUILD != 1: context slot %d will "
                "be built mid-serving on the first big prefill (MoE-pool-"
                "creation-race lesson). Strongly recommend PREBUILD=1.", s,
            )
        if s == 1:
            # R1: the second 256-expert weight set costs ~+5.4 GB VRAM.
            try:
                _free_b, _total_b = torch.cuda.mem_get_info()
            except Exception:
                _free_b = None
            if _free_b is not None and _free_b < _KT_P4_MIN_FREE_GB * (1024 ** 3):
                drv.disable(
                    "insufficient free VRAM for context slot B (%.1f GiB free"
                    " < %.1f GiB required; tune KT_P4_MIN_FREE_GB)"
                    % (_free_b / 1024 ** 3, _KT_P4_MIN_FREE_GB)
                )
                return None
        slot.ctx = SharedFullContext(
            layer=layer,
            init_args=method._full_init_args,
            global_num_experts=method.global_num_experts,
            moe_runner_config=method.moe_runner_config,
        )
        slot.ready_ev = torch.cuda.Event()  # preallocated, reused per round (R6)
        if not _p4_ctx_is_int4(slot.ctx):
            drv.disable(
                "non-INT4 quant layout (async staging is implemented for the "
                "INT4 Marlin path only)"
            )
            return None
        logger.info(
            "[P4-OVERLAP] built full-context slot %d (first consumer: layer "
            "%d); armed two-slot overlap active", s, lid,
        )

    with drv._lock:
        job = slot.job
        slot.job = None

    used_prefetch = False
    if job is not None:
        job["done"].wait()  # worker ALWAYS sets done (finally), bounded by its 30s gate
        if job.get("error") is None and job["layer_idx"] == lid:
            # Recon design: the main stream waits the slot-ready event that
            # the staging tail recorded after the post_stream drain. (The
            # worker also host-drained post_stream before setting done, so
            # this is belt-and-braces for GPU-side ordering.)
            torch.cuda.current_stream().wait_event(slot.ready_ev)
            used_prefetch = True
            _p4_log_once(
                "first-hit", logging.INFO,
                "[P4-OVERLAP] first prefetch hit: layer %d staged in the "
                "background (%.1f ms staging wall, hidden under the previous "
                "layer's compute)", lid, job.get("stage_ms", -1.0),
            )
        else:
            _p4_log_once(
                "first-miss", logging.INFO,
                "[P4-OVERLAP] prefetch miss for layer %d (staged=%s err=%s) "
                "— synchronous reload (correct, just unhidden)",
                lid, job.get("layer_idx"), job.get("error"),
            )

    slot.free.clear()  # consumer now owns the slot (worker left it cleared on the hit path)
    slot.current_layer = lid
    if not used_prefetch:
        # Legacy synchronous load. Its leading device-wide synchronize (kept
        # for sync loads) also drains any residue of a failed/stale async job
        # before we overwrite the slot.
        slot.ctx.load(
            layer_idx=lid,
            wrapper=method.wrapper,
            original_layer=layer,
            gpu_experts_mask=method.gpu_experts_mask,
            logical_to_gpu_index=method.logical_to_gpu_index,
        )
    return slot.ctx


def _p4_prefetch_next(method, num_tokens):
    """[P4-OVERLAP] Prefetch trigger: kick staging of the NEXT MoE layer into
    the other slot. Called right after layer N's full-GPU kernels are
    LAUNCHED (the caller's torch.cuda.synchronize is where the main thread
    then blocks ~90-260 ms — the staging worker runs under that window)."""
    drv = _KT_P4_DRIVER
    if drv is None or drv.disabled:
        return
    try:
        cur = int(method.kt_config.layer_idx)
        nxt = drv.successor(cur)
        if nxt is None:
            # Last MoE layer: the next pass's FIRST MoE layer stays unhidden
            # (~118 ms/pass) — accepted per recon; no wrap-around prefetch
            # (the next forward's branch/num_tokens is not predictable here).
            return
        n_method, n_layer, _n_cfg = _KT_P4_REGISTRY[nxt]
        thr = getattr(n_method, "gpu_prefill_token_threshold", 0) or 0
        # Prediction: the SAME batch flows through every layer, so layer N+1
        # takes the full-GPU branch iff num_tokens >= its threshold. (During
        # small prebuild/warmup calls this is False -> no prefetch.)
        if thr <= 0 or num_tokens < thr:
            return
        if n_method.wrapper is None:
            return  # non-rank0 / KT wrapper not initialized
        if not (
            hasattr(n_layer, "w13_weight_packed")
            or hasattr(n_layer, "w13_weight")
            or getattr(n_layer, "_v4_tk_path", False)
        ):
            return  # mirrors _full_gpu_fallback_supported in apply()
        s2 = drv.ordinal(nxt) % 2
        slot2 = drv.slots[s2]
        if slot2.ctx is None:
            return  # R6: NEVER build a context off the main thread
        if not _p4_ctx_is_int4(slot2.ctx):
            return
        with drv._lock:
            if slot2.job is not None:
                return  # one pending job per slot, max
            job = {
                "layer_idx": nxt,
                "slot": s2,
                "ctx": slot2.ctx,
                "method": n_method,
                "layer": n_layer,
                "device": n_method.gpu_experts_mask_cuda.device,
                "ready_ev": slot2.ready_ev,
                "done": _p4_threading.Event(),
                "error": None,
                "stage_ms": -1.0,
            }
            slot2.job = job
        drv.queue.put(job)
    except Exception:
        logger.exception("[P4-OVERLAP] prefetch kick failed (continuing serially)")


def _p4_release_slot(method):
    """[P4-OVERLAP] Free this layer's slot. Called at the END of the full-GPU
    branch — i.e. only after apply() AND _update_gpu_experts_from_batch()
    (which reads ctx.gpu_layer — recon risk R4); both are
    torch.cuda.synchronize-bracketed by then, so every device read of the
    slot's weights has completed before the worker may overwrite them."""
    drv = _KT_P4_DRIVER
    if drv is None or drv.disabled:
        return
    try:
        slot = drv.slots[drv.ordinal(int(method.kt_config.layer_idx)) % 2]
        slot.current_layer = None
        slot.free.set()
    except Exception:
        logger.exception("[P4-OVERLAP] slot release failed")
# ============================================================================
# [P4-OVERLAP] end of infrastructure
# ============================================================================


class SharedStagingBuffer:
    """Global shared staging buffer for CPU expert input across all MoE layers.

    This avoids allocating a separate staging buffer per layer, which would
    consume significant GPU memory (chunked_prefill_size * hidden_size * N_layers).
    Instead, all layers share a single buffer since MoE layers are processed
    sequentially, not in parallel.
    """

    def __init__(
        self,
        max_tokens: int,
        hidden_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        self.max_tokens = max_tokens
        self.hidden_size = hidden_size
        self.buffer = torch.empty(
            (max_tokens, hidden_size),
            dtype=dtype,
            device=device,
        )
        buffer_size_mb = self.buffer.numel() * self.buffer.element_size() / 1024**2
        logger.info(
            f"[KT] Created shared staging buffer: {buffer_size_mb:.1f} MiB "
            f"(shape={self.buffer.shape}, dtype={dtype})"
        )

    def get_slice(self, num_tokens: int) -> torch.Tensor:
        """Get a slice of the buffer for the given number of tokens."""
        assert num_tokens <= self.max_tokens, (
            f"Batch size {num_tokens} exceeds staging buffer max size {self.max_tokens}"
        )
        return self.buffer[:num_tokens]


def get_or_create_shared_staging_buffer(
    max_tokens: int,
    hidden_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> SharedStagingBuffer:
    """Get or create the global shared staging buffer."""
    global _SHARED_STAGING_BUFFER
    if _SHARED_STAGING_BUFFER is None:
        _SHARED_STAGING_BUFFER = SharedStagingBuffer(
            max_tokens=max_tokens,
            hidden_size=hidden_size,
            dtype=dtype,
            device=device,
        )
    return _SHARED_STAGING_BUFFER


class SharedFullContext:
    def __init__(
        self,
        layer: torch.nn.Module,
        init_args: tuple,
        global_num_experts: int,
        moe_runner_config: "MoeRunnerConfig",
    ):
        self._build_layers(layer, init_args, global_num_experts, moe_runner_config)

        # Capture original tensors to support restoration before loading
        self.original_params = {
            name: param for name, param in self.gpu_layer.named_parameters()
        }
        self.original_buffers = {
            name: buf for name, buf in self.gpu_layer.named_buffers()
        }

        # Create CPU buffers once for weight loading (shared across layers)
        self._create_cpu_buffers()

        # For M3 MXFP8 layerwise prefill, cache the canonical uint8 ue8m0
        # scale Parameter objects so `_prepare_weight_mxfp8` can rebind to
        # them before each byte-copy. Native MXFP8 path keeps the scale in
        # this layout throughout (no convert to block-fp8).
        if getattr(self, "_is_mxfp8_quant", False):
            self._init_mxfp8_aux()

    def _init_mxfp8_aux(self) -> None:
        """Cache the canonical uint8 ue8m0 [E, N, K//32] scale Parameters.

        Fp8MoEMethod.create_weights (use_mxfp8=True) allocated them; we just
        save references so the shadow gpu_layer can rebind back to the same
        objects across rounds of layerwise prefill.
        """
        layer = self.gpu_layer
        self._w13_scale_mxfp8_param = layer.w13_weight_scale_inv
        self._w2_scale_mxfp8_param = layer.w2_weight_scale_inv

    def _build_layers(self, layer, init_args, global_num_experts, moe_runner_config):
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            UnquantizedFusedMoEMethod,
        )

        hidden_size, intermediate_size_per_partition, params_dtype = init_args
        target_device = next(layer.parameters()).device

        # Create gpu_layer as a shallow copy, then override specific attributes
        self.gpu_layer = copy.copy(layer)
        # Clear module state that shouldn't be shared
        self.gpu_layer._parameters = {}
        self.gpu_layer._buffers = {}
        self.gpu_layer._modules = {}

        # Override expert counts for full GPU execution
        self.gpu_layer.num_experts = global_num_experts
        self.gpu_layer.num_local_experts = global_num_experts
        self.gpu_layer.num_gpu_experts = global_num_experts

        # Create quant_method for gpu_layer
        if self.gpu_layer.quant_config is not None:
            self.gpu_method = self.gpu_layer.quant_config.get_quant_method(
                self.gpu_layer, prefix=""
            )
        else:
            self.gpu_method = UnquantizedFusedMoEMethod(
                self.gpu_layer.use_triton_kernels
            )
        # V4-Flash routed experts are MXFP4-packed (FP4 e2m1 in int8 + ue8m0
        # scales) but quant_config.get_quant_method picks Fp8MoEMethod
        # (V4-Flash uses FP8 for attn / shared experts). The default
        # mxfp4_deepseek pipeline wraps Fp8MoEMethod with DeepSeekMxfp4MoEMethod
        # for V4 routed experts; replicate that wrap here so kt_ep_wrapper's
        # gpu_method correctly handles MXFP4 (shape K = hidden, not hidden/2
        # as the FP8 path assumes), and so the capability-driven dispatch in
        # mxfp4_deepseek.apply (trtllm vs triton_kernels) fires on the
        # wrapped path. Gate by `--kt-method MXFP4` (an explicit user choice
        # that means "this run uses MXFP4 routed experts on the kt path"),
        # NOT by SGLANG_V4_USE_TRITON_KERNELS (which is now a diagnostic
        # override only, see v4_triton_kernels_moe.use_v4_triton_kernels
        # docstring). Origin: kt-sglang 耦合 (V4-Flash routed experts MXFP4
        # detection in kt_ep_wrapper).
        try:
            import os as _os_v4
            from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
            from sglang.srt.layers.quantization.mxfp4_deepseek import (
                DeepSeekMxfp4MoEMethod,
            )
            from sglang.srt.server_args import get_global_server_args
            _v4_env = _os_v4.environ.get("SGLANG_V4_USE_TRITON_KERNELS")
            if _v4_env == "1":
                _do_v4_wrap = True
            elif _v4_env == "0":
                _do_v4_wrap = False
            else:
                _do_v4_wrap = (
                    (get_global_server_args().kt_method or "").upper() == "MXFP4"
                )
            if _do_v4_wrap and isinstance(self.gpu_method, Fp8MoEMethod):
                self.gpu_method = DeepSeekMxfp4MoEMethod(self.gpu_method, prefix="")
        except Exception as _v4_tk_wrap_exc:
            logger.warning(
                f"[kt-ep-wrapper] V4-Flash MXFP4 wrap skipped: {_v4_tk_wrap_exc}"
            )
        self.gpu_layer.quant_method = self.gpu_method

        self.gpu_method.create_weights(
            layer=self.gpu_layer,
            num_experts=global_num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
        )

        # Detect quantization type for weight loading based on actually created weights.
        # This is more robust than class-based detection when quant methods are wrapped
        # (e.g., KT wrapper -> compressed-tensors scheme), especially in layerwise prefill.
        # Run once at init.  Freeze the result into _is_* so downstream
        # always sees the original quant type even if a Marlin repack
        # later renames attributes (e.g. _inv → _weight_scale).
        self._detect_quant_type_from_created_weights()
        for _attr in ("is_mxfp4_quant", "is_mxfp8_quant", "is_fp8_quant",
                       "is_fp8_channel_quant", "is_bf16_quant"):
            if hasattr(self, _attr):
                setattr(self, f"_{_attr}", getattr(self, _attr))

        # Move all parameters to target device
        for param in self.gpu_layer.parameters():
            if param.device != target_device:
                param.data = param.data.to(target_device)

        # Save weight/scale shapes after device move so _restore_raw_attrs
        # can re-create tensors on the correct device later.
        self._raw_weight_shapes = {}
        for _sn in self.weight_names:
            if hasattr(self.gpu_layer, _sn):
                _t = getattr(self.gpu_layer, _sn)
                self._raw_weight_shapes[_sn] = (tuple(_t.shape), _t.dtype, _t.device)

        # Create runner config - update both num_experts and num_local_experts for full GPU fallback
        # Set routed_scaling_factor=None to avoid double scaling:
        # - moe_sum_reduce would apply routed_scaling_factor internally
        # - deepseek_v2.py forward_normal also applies routed_scaling_factor for KTEPWrapperMethod
        # By setting it to None here, we ensure it's only applied once in forward_normal
        runner_config = replace(
            moe_runner_config,
            num_experts=global_num_experts,
            num_local_experts=global_num_experts,
            routed_scaling_factor=None,
        )
        self.gpu_layer.moe_runner_config = runner_config
        self.gpu_method.create_moe_runner(self.gpu_layer, runner_config)

    def _get_base_quant_method(self):
        """Unwrap nested quant methods to get the underlying base method.

        Some paths may wrap the real quant method with KT wrappers/schemes.
        """
        method = self.gpu_method
        visited = set()

        while method is not None and id(method) not in visited:
            visited.add(id(method))

            # KT wrapper pattern: method.gpu_method
            nested = getattr(method, "gpu_method", None)
            if nested is not None and nested is not method:
                method = nested
                continue

            # Compressed-tensors scheme pattern: method.scheme
            nested = getattr(method, "scheme", None)
            if nested is not None and nested is not method:
                method = nested
                continue

            break

        return method

    def _detect_quant_type_from_created_weights(self) -> None:
        """Detect quant type from weight attributes created on gpu_layer."""
        layer = self.gpu_layer

        # V4-Flash MXFP4 (must come before FP8 block — both register
        # `w13_weight_scale_inv`, but MXFP4 is FP4 nibble-packed weights with
        # ue8m0 scales rather than FP8 e4m3 weights with FP8 scales). Use the
        # quant method's class name as discriminator to avoid a circular import
        # of DeepSeekMxfp4MoEMethod. Origin: sglang 本身 (V4-Flash full-GPU
        # prefill fallback compat).
        if self.gpu_method.__class__.__name__ == "DeepSeekMxfp4MoEMethod":
            self.is_mxfp4_quant = True
            self.is_mxfp8_quant = False
            self.is_fp8_quant = False
            self.is_fp8_channel_quant = False
            self.is_bf16_quant = False
            return

        # INT4 Marlin
        if hasattr(layer, "w13_weight_packed") and hasattr(layer, "w2_weight_packed"):
            self.is_mxfp4_quant = False
            self.is_mxfp8_quant = False
            self.is_fp8_quant = False
            self.is_fp8_channel_quant = False
            self.is_bf16_quant = False
            return

        # M3 MXFP8 block (must come before FP8 block — both register
        # `w13_weight_scale_inv`, but MXFP8 stores uint8 ue8m0 scales with
        # block_size=[1,32] while FP8 block uses fp32 scales with [128,128]).
        # The `format_ue8m0` attribute set by Fp8MoEMethod.create_weights
        # when use_mxfp8=True (fp8.py:914) is the canonical discriminator.
        # Origin: kt-sglang 耦合 (M3 MXFP8 layerwise prefill).
        if (
            hasattr(layer, "w13_weight_scale_inv")
            and hasattr(layer, "w2_weight_scale_inv")
            and getattr(layer.w13_weight_scale_inv, "format_ue8m0", False)
        ):
            self.is_mxfp4_quant = False
            self.is_mxfp8_quant = True
            self.is_fp8_quant = False
            self.is_fp8_channel_quant = False
            self.is_bf16_quant = False
            return

        # FP8 block
        if hasattr(layer, "w13_weight_scale_inv") and hasattr(layer, "w2_weight_scale_inv"):
            self.is_mxfp4_quant = False
            self.is_mxfp8_quant = False
            self.is_fp8_quant = True
            self.is_fp8_channel_quant = False
            self.is_bf16_quant = False
            return

        # FP8 per-channel
        if hasattr(layer, "w13_weight_scale") and hasattr(layer, "w2_weight_scale"):
            self.is_mxfp4_quant = False
            self.is_mxfp8_quant = False
            self.is_fp8_quant = False
            self.is_fp8_channel_quant = True
            self.is_bf16_quant = False
            return

        # BF16 / unquantized
        if hasattr(layer, "w13_weight") and hasattr(layer, "w2_weight"):
            self.is_mxfp4_quant = False
            self.is_mxfp8_quant = False
            self.is_fp8_quant = False
            self.is_fp8_channel_quant = False
            self.is_bf16_quant = True
            return

        # Fallback to class-based detection for unknown layouts.
        self.is_mxfp4_quant = False
        self.is_mxfp8_quant = False
        self.is_fp8_quant = self._detect_fp8_quant()
        self.is_fp8_channel_quant = self._detect_fp8_channel_quant()
        self.is_bf16_quant = self._detect_bf16_quant()

    def _detect_fp8_quant(self) -> bool:
        """Detect if the quantization method is FP8 block quant.

        Returns:
            True if FP8 block quant, False otherwise (INT4 Marlin, BF16, etc.)
        """
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

        method = self._get_base_quant_method()
        # Check for Fp8MoEMethod with block_quant
        if isinstance(method, Fp8MoEMethod) and getattr(method, "block_quant", False):
            return True

        # Check for CompressedTensorsW8A8Fp8MoEMethod with block_quant
        method_name = method.__class__.__name__
        if "W8A8Fp8" in method_name and getattr(method, "block_quant", False):
            return True

        return False

    def _detect_fp8_channel_quant(self) -> bool:
        """Detect if the quantization method is FP8 per-channel quant.

        Per-channel FP8 differs from block FP8:
        - Per-channel: scale shape is (num_experts, output_dim, 1), weight_scale name
        - Block FP8: scale shape is (num_experts, blocks_n, blocks_k), weight_scale_inv name

        Returns:
            True if FP8 per-channel quant, False otherwise
        """
        try:
            from compressed_tensors.quantization import QuantizationStrategy
        except ImportError:
            return False

        method = self._get_base_quant_method()
        method_name = method.__class__.__name__

        # Check for CompressedTensorsW8A8Fp8MoEMethod with channel strategy
        if "W8A8Fp8" in method_name:
            weight_quant = getattr(method, "weight_quant", None)
            if weight_quant is not None:
                if weight_quant.strategy == QuantizationStrategy.CHANNEL:
                    return True

        return False

    def _detect_bf16_quant(self) -> bool:
        """Detect if the quantization method is BF16/unquantized.

        Returns:
            True if BF16/unquantized, False otherwise (INT4 Marlin, FP8, etc.)
        """
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            UnquantizedFusedMoEMethod,
        )

        method = self._get_base_quant_method()
        # Check for UnquantizedFusedMoEMethod
        if isinstance(method, UnquantizedFusedMoEMethod):
            return True

        return False

    def _resolve_int4_quant_params(self):
        """Resolve INT4 quant params from potentially wrapped quant methods.

        Some quantization paths (e.g., compressed-tensors) expose INT4 metadata on
        the underlying scheme instead of the outer fused method wrapper.
        """
        candidates = []
        seen = set()

        def add_candidate(obj):
            if obj is None:
                return
            obj_id = id(obj)
            if obj_id in seen:
                return
            seen.add(obj_id)
            candidates.append(obj)

        base_method = self._get_base_quant_method()
        add_candidate(self.gpu_method)
        add_candidate(getattr(self.gpu_method, "gpu_method", None))
        add_candidate(getattr(self.gpu_method, "scheme", None))
        add_candidate(base_method)
        add_candidate(getattr(base_method, "scheme", None))
        add_candidate(getattr(self.gpu_layer, "scheme", None))

        required = ("num_bits", "packed_factor", "group_size")
        for candidate in candidates:
            if all(hasattr(candidate, attr) for attr in required):
                return (
                    getattr(candidate, "num_bits"),
                    getattr(candidate, "packed_factor"),
                    getattr(candidate, "group_size"),
                    getattr(candidate, "actorder", None),
                )

        raise AttributeError(
            "Unable to resolve INT4 quantization params: expected attributes "
            "num_bits/packed_factor/group_size on quant method or scheme"
        )

    @property
    def weight_names(self) -> list:
        """Get weight names based on quantization type."""
        if getattr(self, "_is_mxfp4_quant", False):
            # V4-Flash MXFP4 uses the same flat names as FP8 block (w13_weight,
            # w13_weight_scale_inv, w2_weight, w2_weight_scale_inv); the
            # underlying byte payload differs (FP4 nibble + ue8m0 scale) but
            # the staging buffers don't care about content.
            return self.WEIGHT_NAMES_FP8
        if getattr(self, "_is_mxfp8_quant", False):
            # M3 MXFP8 reuses the FP8 block flat names. Byte payload is
            # MXFP8 (fp8 + uint8 ue8m0 [1,32]) — staging buffer dtype/shape
            # follow gpu_layer.w13_weight_scale_inv (uint8) so byte-copy
            # transports the canonical layout. fused_experts_mxfp8 consumes
            # it directly; no convert step.
            return self.WEIGHT_NAMES_FP8
        if self._is_fp8_quant:
            return self.WEIGHT_NAMES_FP8
        elif self._is_fp8_channel_quant:
            return self.WEIGHT_NAMES_FP8_CHANNEL
        elif self._is_bf16_quant:
            return self.WEIGHT_NAMES_BF16
        else:
            return self.WEIGHT_NAMES_INT4

    # Weight names for shared memory buffers (INT4 Marlin format)
    WEIGHT_NAMES_INT4 = [
        "w13_weight_packed",
        "w13_weight_scale",
        "w2_weight_packed",
        "w2_weight_scale",
    ]

    # Weight names for FP8 block quant format
    WEIGHT_NAMES_FP8 = [
        "w13_weight",
        "w13_weight_scale_inv",
        "w2_weight",
        "w2_weight_scale_inv",
    ]

    # Weight names for FP8 per-channel quant format
    # Per-channel differs from block quant:
    # - Scale shape: (num_experts, output_dim, 1) vs (num_experts, blocks_n, blocks_k)
    # - Weight name: w13_weight_scale vs w13_weight_scale_inv
    WEIGHT_NAMES_FP8_CHANNEL = [
        "w13_weight",
        "w13_weight_scale",
        "w2_weight",
        "w2_weight_scale",
    ]

    # Weight names for BF16/unquantized format (no scales)
    WEIGHT_NAMES_BF16 = [
        "w13_weight",
        "w2_weight",
    ]

    def _create_cpu_buffers(self):
        """Create CPU buffers in POSIX shared memory and register as pinned memory.

        Uses double buffering (2 experts) to reduce memory usage while maintaining
        pipeline efficiency: write(e+1) || copy(e) only needs 2 buffers.
        """
        # Set NUMA local allocation policy to allocate on local NUMA node
        libnuma = ctypes.CDLL("libnuma.so.1")
        if libnuma.numa_available() < 0:
            raise RuntimeError("NUMA is not available on this system")
        libnuma.numa_set_localalloc()

        self.cpu_buffers = {}
        self.shm_handles: Dict[str, shared_memory.SharedMemory] = {}
        tp_rank = get_tensor_model_parallel_rank()
        num_experts = self.gpu_layer.num_experts

        # Generate unique ID on rank 0 and broadcast to all ranks
        if tp_rank == 0:
            self.shm_unique_id = uuid.uuid4().hex[:8]
        else:
            self.shm_unique_id = None
        if dist.is_initialized():
            unique_id_list = [self.shm_unique_id]
            dist.broadcast_object_list(
                unique_id_list, src=0, group=get_tp_group().cpu_group
            )
            self.shm_unique_id = unique_id_list[0]

        for name in self.weight_names:
            gpu_tensor = getattr(self.gpu_layer, name)
            # Only allocate 2 experts worth of buffer (double buffering)
            expert_shape = gpu_tensor.shape[1:]  # Shape per expert
            if (
                getattr(self, "_is_mxfp4_quant", False)
                and name in ("w13_weight_scale_inv", "w2_weight_scale_inv")
            ):
                buf_dtype = torch.bfloat16
            else:
                buf_dtype = gpu_tensor.dtype
            element_size = torch.empty((), dtype=buf_dtype).element_size()
            expert_nbytes = gpu_tensor.numel() // num_experts * element_size
            double_buf_nbytes = expert_nbytes * _KT_STAGE_SLOTS

            shm_name = f"kt_buf_{name}_r{tp_rank}_{self.shm_unique_id}"
            shm = shared_memory.SharedMemory(
                name=shm_name, create=True, size=double_buf_nbytes
            )
            self.shm_handles[name] = shm

            # Shape: [2, ...expert_shape...]
            cpu_buffer = torch.frombuffer(shm.buf, dtype=buf_dtype).reshape(
                (_KT_STAGE_SLOTS,) + expert_shape
            )

            # Register as pinned memory for fast DMA
            if torch.cuda.is_available():
                torch.cuda.cudart().cudaHostRegister(
                    cpu_buffer.data_ptr(), double_buf_nbytes, 0
                )

            self.cpu_buffers[name] = cpu_buffer

        if dist.is_initialized():
            dist.barrier(group=get_tp_group().device_group)

        self.all_rank_buffer_ptrs = self._collect_all_rank_buffer_pointers()

        # Unlink shared memory after all ranks have collected pointers.
        # The memory remains accessible as long as we hold references via mmap.
        if dist.is_initialized():
            dist.barrier(group=get_tp_group().device_group)
        for shm in self.shm_handles.values():
            shm.unlink()

    def _collect_all_rank_buffer_pointers(self) -> Dict[str, List[int]]:
        """Collect CPU buffer pointers from all ranks."""
        tp_rank = get_tensor_model_parallel_rank()
        tp_world_size = get_tensor_model_parallel_world_size()
        buffer_names = list(self.cpu_buffers.keys())
        all_rank_ptrs: Dict[str, List[int]] = {name: [] for name in buffer_names}
        self._opened_shm_refs: Dict[str, shared_memory.SharedMemory] = {}

        for rank in range(tp_world_size):
            for name in buffer_names:
                if rank == tp_rank:
                    ptr = self.cpu_buffers[name].data_ptr()
                elif tp_rank == 0:
                    shm_name = f"kt_buf_{name}_r{rank}_{self.shm_unique_id}"
                    try:
                        shm = shared_memory.SharedMemory(name=shm_name)
                        self._opened_shm_refs[f"{name}_r{rank}"] = shm
                        ptr = ctypes.addressof(ctypes.c_char.from_buffer(shm.buf))
                    except FileNotFoundError:
                        logger.error(
                            "Rank %d: Failed to open shared memory '%s'",
                            tp_rank,
                            shm_name,
                        )
                        ptr = 0
                else:
                    ptr = 0
                all_rank_ptrs[name].append(ptr)

        return all_rank_ptrs

    def _prepare_weight_int4(self, wrapper, original_layer=None,
                             gpu_experts_mask=None, logical_to_gpu_index=None):  # [SKIPRES]
        import os as _os_kb
        _KT_BATCHED = _os_kb.environ.get("KT_BATCHED_REPACK", "0") == "1"
        # [P4-OVERLAP] async staging loads always take the event-pipelined
        # per-expert path: the batched tail manipulates the AMBIENT current
        # stream and reuses the module-global _KT_TRANSPOSE_SCRATCH, neither
        # of which is safe from the staging thread while the main thread
        # computes (recon risk R2 note). KT_BATCHED_REPACK stays honored,
        # unchanged, for synchronous loads.
        if _KT_BATCHED and getattr(self, "_p4_async_load", False):
            _KT_BATCHED = False
        # [SKIPRES] resident-expert skip: GPU-resident experts already hold
        # marlin-final bytes identical to the kt write stage's output under
        # KT_P4_REPACK (bitwise-gated live via KT_SKIP_RESIDENT_CHECK before
        # arming). Copy them device-to-device; pipe only the CPU experts.
        # Any precondition failure or exception -> legacy full staging.
        if (_KT_SKIP_RESIDENT and _KT_P4_REPACK  # [SKIPRES-AUDIT2] CHECK now audits the armed path
                and not _KT_BATCHED
                and getattr(self, "_subsplit_range", None) is None
                and original_layer is not None
                and gpu_experts_mask is not None
                and logical_to_gpu_index is not None):
            try:
                if self._prepare_weight_int4_skipres(
                        wrapper, original_layer, gpu_experts_mask,
                        logical_to_gpu_index):
                    return
            except Exception:
                logging.getLogger(__name__).exception(
                    "[SKIPRES] skip path failed — falling back to legacy full staging")
        """Prepare INT4 Marlin weights by writing from KT, copying to GPU, and postprocessing.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        Postprocessing extracted from CompressedTensorsWNA16MoEMethod.process_weights_after_loading
        in python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        # sched_setaffinity(0, ...) pins the CALLING thread -- on the
        # legacy/synchronous path that is the MAIN scheduler thread, re-
        # pinned to the last core on EVERY full-GPU layer. The prior mask is
        # restored on return (KT_P4_AFFINITY_RESTORE, module docstring).
        # 2026-07-17 MEASURED COLLISION FIX: under async staging BOTH the
        # main thread (pinned by earlier sync loads at boot) and the staging
        # thread land on the SAME last core -> they timeshare one core and
        # async staging ran 258-281ms vs 113ms sync (2.4x). The staging
        # thread now pins ONE CORE LOWER (num_cpus-2-tp_rank), keeping the
        # legacy path byte-identical while separating the two threads.
        if getattr(self, "_p4_async_load", False):
            target_cpu = max(0, num_cpus - 2 - tp_rank)
        _p4_log_once(
            "affinity-bug", logging.INFO,
            "[P4-OVERLAP] _prepare_weight_int4 pins the CALLING thread to "
            "core %s for this write (restored on return; async staging "
            "uses the adjacent core to avoid the measured main-thread "
            "collision)", target_cpu,
        )
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_bits, packed_factor, group_size, actorder = (
            self._resolve_int4_quant_params()
        )
        num_experts = layer.num_experts
        device = layer.w13_weight_packed.device

        # Create empty g_idx tensors for non-grouped actorder
        if actorder != "group":
            for name in [
                "w13_weight_g_idx",
                "w2_weight_g_idx",
                "w13_g_idx_sort_indices",
                "w2_g_idx_sort_indices",
            ]:
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(
                        torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                        requires_grad=False,
                    ),
                )

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_INT4:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            # Reshape gpu_t to match expert shape for per-expert copy
            expert_shape = cpu_buf.shape[1:]
            gpu_t.set_(gpu_t.view((num_experts,) + expert_shape))
            weight_infos.append((cpu_buf, gpu_t))

        w13_p, w13_s = layer.w13_weight_packed, layer.w13_weight_scale
        w2_p, w2_s = layer.w2_weight_packed, layer.w2_weight_scale
        w13_k, w13_n = w13_p.shape[1] * packed_factor, w13_p.shape[2]
        w2_k, w2_n = w2_p.shape[1] * packed_factor, w2_p.shape[2]
        w2_sk = w2_s.shape[1] * (group_size if group_size != -1 else packed_factor)
        perm = torch.empty(0, dtype=torch.int32, device=device)

        # Tmp buffers for transpose
        if not _KT_P4_REPACK:
            tmp_bufs = [
                torch.empty(t.size(1), t.size(2), dtype=t.dtype, device=device)
                for _, t in weight_infos
            ]
        else:
            tmp_bufs = [None] * len(weight_infos)  # [P4-PY] no GPU transpose scratch

        def postprocess_expert(e):
            if _KT_P4_REPACK:
                return  # [P4-PY] slot bytes are marlin-final (kt C++ write stage repacked)
            # Transpose
            for (_, gpu_t), tmp in zip(weight_infos, tmp_bufs):
                d1, d2 = gpu_t.size(1), gpu_t.size(2)
                tmp.copy_(gpu_t[e].reshape(d2, d1).T, non_blocking=True)
                gpu_t[e].copy_(tmp, non_blocking=True)
            # Repack weights
            w13_p[e].copy_(
                gptq_marlin_repack(w13_p[e], perm, w13_k, w13_n, num_bits).view(
                    w13_p[e].shape
                )
            )
            w2_p[e].copy_(
                gptq_marlin_repack(w2_p[e], perm, w2_k, w2_n, num_bits).view(
                    w2_p[e].shape
                )
            )
            # Permute scales
            w13_s[e].copy_(
                marlin_permute_scales(w13_s[e], w13_n, w13_s.shape[2], group_size).view(
                    w13_s[e].shape
                )
            )
            w2_s[e].copy_(
                marlin_permute_scales(w2_s[e], w2_sk, w2_s.shape[2], group_size).view(
                    w2_s[e].shape
                )
            )

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        events = [torch.cuda.Event() for _ in range(num_experts)]

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_packed_buf = self.cpu_buffers["w13_weight_packed"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale"]
            w2_packed_buf = self.cpu_buffers["w2_weight_packed"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_packed_expert_nbytes = (
                w13_packed_buf.numel() // _KT_STAGE_SLOTS * w13_packed_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // _KT_STAGE_SLOTS * w13_scale_buf.element_size()
            )
            w2_packed_expert_nbytes = (
                w2_packed_buf.numel() // _KT_STAGE_SLOTS * w2_packed_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // _KT_STAGE_SLOTS * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id):
                # Use expert_id % 2 for double buffering slot selection
                slot = expert_id % _KT_STAGE_SLOTS
                w13_packed_ptrs = [
                    ptr + slot * w13_packed_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_packed"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale"]
                ]
                w2_packed_ptrs = [
                    ptr + slot * w2_packed_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_packed"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_packed_ptrs,
                    w13_scale_ptrs,
                    w2_packed_ptrs,
                    w2_scale_ptrs,
                )

            # Submit expert 0 ahead of time ([P4-SUBSPLIT]: the range's first expert)
            submit_write_expert((getattr(self, "_subsplit_range", None) or (0, 0))[0])

        _t_write_wait = 0.0
        _t_copy_wait = 0.0
        _loop_start = time.perf_counter()
        # [P4-SUBSPLIT] optional expert sub-range; (0, num_experts) == legacy behavior.
        _ss_lo, _ss_hi = getattr(self, "_subsplit_range", None) or (0, num_experts)
        for e in range(_ss_lo, _ss_hi):
            # Sync write for expert e, submit write for expert e+1
            if do_write:
                _ts = time.perf_counter()
                wrapper.sync_write_weight_scale_to_buffer()
                _t_write_wait += time.perf_counter() - _ts
                if e + 1 < _ss_hi:  # [P4-SUBSPLIT] stay within the staged range
                    # Before writing to slot (e+1)%2, make sure the previous
                    # copy from that slot has completed to avoid overwriting
                    # pinned host memory while DMA is in-flight.
                    if e + 1 - _KT_STAGE_SLOTS >= 0:
                        _ts = time.perf_counter()
                        events[e + 1 - _KT_STAGE_SLOTS].synchronize()
                        _t_copy_wait += time.perf_counter() - _ts
                    submit_write_expert(e + 1)

            # Barrier to ensure all ranks see the written data
            # [P4-OVERLAP] async staging loads run only at TP world size 1
            # (enforced at arm time), where this barrier is a semantic no-op
            # — and issuing collectives from a non-main thread is not safe
            # (recon risk R3). Synchronous loads keep it unchanged.
            if dist.is_initialized() and not getattr(self, "_p4_async_load", False):
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                slot = e % _KT_STAGE_SLOTS  # Double buffering
                for cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[e].record(copy_stream)

            if e > 0 and not _KT_BATCHED and not _KT_P4_REPACK:  # [P4-PY]
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[e - 1])
                    postprocess_expert(e - 1)

        _t_loop = time.perf_counter() - _loop_start
        if not _KT_BATCHED:
            with torch.cuda.stream(post_stream):
                # [P4-SUBSPLIT] wait the RANGE's last copy event (== events[-1] when
                # unranged; an unrecorded events[-1] wait would be a no-op and let a
                # partial range signal ready before its copies landed).
                post_stream.wait_event(events[_ss_hi - 1])
                if not _KT_P4_REPACK:  # [P4-PY] keep events[-1] ordering (P4-OVERLAP ready event)
                    postprocess_expert(_ss_hi - 1)
            _tail_start = time.perf_counter()
            # [P4-OVERLAP] async staging: record the slot-ready event on
            # post_stream (every expert's postprocess waits its own H2D copy
            # event, so ready == ALL copies + repacks done) and HOST-drain
            # post_stream ONLY. Touching the ambient current stream or doing
            # a device-wide sync from the staging thread would (a) chain the
            # default stream after staging work and (b) stall staging behind
            # the main-stream compute it is hiding under. The host drain also
            # keeps this slot's own SHM ring safe for its next staging round
            # and keeps tail_drain/total_time truthful (recon risk R5).
            _p4_ev = getattr(self, "_p4_slot_ready_event", None)
            if getattr(self, "_p4_async_load", False) and _p4_ev is not None:
                _p4_ev.record(post_stream)
                post_stream.synchronize()
            else:
                torch.cuda.current_stream(device).wait_stream(post_stream)
                torch.cuda.synchronize(device)
            _t_tail = time.perf_counter() - _tail_start
            logging.getLogger(__name__).info(
                "KTPROF INT4 staging: experts=%d loop=%.1fms write_wait=%.1fms copy_wait=%.1fms tail_drain=%.1fms"
                % (num_experts, _t_loop * 1000, _t_write_wait * 1000, _t_copy_wait * 1000, _t_tail * 1000)
            )
            # [SKIPRES-CHECK] bitwise audit (audit-only, never changes behavior):
            # resident experts' staged bytes vs the inference layer's marlin
            # tensors — the skip's whole equivalence premise. Sync loads only
            # (main thread, after the device-wide drain above).
            if (_KT_SKIP_RESIDENT_CHECK and _KT_P4_REPACK
                    and not getattr(self, "_p4_async_load", False)
                    and original_layer is not None
                    and gpu_experts_mask is not None
                    and logical_to_gpu_index is not None):
                try:
                    _bad_e, _bad_bytes, _size_mm = 0, 0, []
                    _res_ids = [_e for _e in range(num_experts)
                                if bool(gpu_experts_mask[_e].item())]
                    for _e in _res_ids:
                        _g = int(logical_to_gpu_index[_e].item())
                        _ebad = 0
                        for _nm in self.WEIGHT_NAMES_INT4:
                            _sr = getattr(original_layer, _nm)[_g].contiguous()
                            _ds = getattr(layer, _nm)[_e].contiguous()
                            _a = _ds.view(torch.uint8).view(-1)
                            _b = _sr.view(torch.uint8).view(-1)
                            if _a.numel() != _b.numel():
                                _size_mm.append((_nm, int(_a.numel()), int(_b.numel())))
                                _ebad += 1
                                continue
                            _n = int((_a != _b).sum().item())
                            if _n:
                                _ebad += 1
                                _bad_bytes += _n
                        if _ebad:
                            _bad_e += 1
                    logging.getLogger(__name__).info(
                        "[SKIPRES-CHECK] layer=%s residents=%d mismatch_experts=%d "
                        "bad_bytes=%d size_mismatch=%s",
                        getattr(original_layer, "layer_id", "?"), len(_res_ids),
                        _bad_e, _bad_bytes, _size_mm[:4] if _size_mm else "none")
                except Exception:
                    logging.getLogger(__name__).exception(
                        "[SKIPRES-CHECK] audit failed (counts as a gate FAILURE)")
        else:
            # batched postprocess: all experts in one set of ops (collapse GIL dispatch)
            _tail_start = time.perf_counter()
            torch.cuda.current_stream(device).wait_stream(copy_stream)
            if not _KT_P4_REPACK:  # [P4-PY] batched postprocess is a no-op when armed
                for (_cb, gpu_t) in weight_infos:
                    Eb, d1b, d2b = gpu_t.shape
                    _sk = (tuple(gpu_t.shape), gpu_t.dtype)
                    _scr = _KT_TRANSPOSE_SCRATCH.get(_sk)
                    if _scr is None:
                        _scr = torch.empty_like(gpu_t)
                        _KT_TRANSPOSE_SCRATCH[_sk] = _scr
                    _scr.copy_(gpu_t.reshape(Eb, d2b, d1b).transpose(1, 2))
                    gpu_t.copy_(_scr)
                w13_p.copy_(gptq_marlin_repack(
                    w13_p.reshape(num_experts * w13_p.shape[1], w13_p.shape[2]),
                    perm, num_experts * w13_k, w13_n, num_bits).view(w13_p.shape))
                w2_p.copy_(gptq_marlin_repack(
                    w2_p.reshape(num_experts * w2_p.shape[1], w2_p.shape[2]),
                    perm, num_experts * w2_k, w2_n, num_bits).view(w2_p.shape))
                w13_s.copy_(marlin_permute_scales(
                    w13_s, w13_n, w13_s.shape[2], group_size).view(w13_s.shape))
                w2_s.copy_(marlin_permute_scales(
                    w2_s, w2_sk, w2_s.shape[2], group_size).view(w2_s.shape))
            torch.cuda.current_stream(device).synchronize()
            _t_tail = time.perf_counter() - _tail_start
            logging.getLogger(__name__).info(
                "KTPROF INT4 staging[BATCHED]: experts=%d loop=%.1fms write_wait=%.1fms copy_wait=%.1fms tail_drain=%.1fms"
                % (num_experts, _t_loop * 1000, _t_write_wait * 1000, _t_copy_wait * 1000, _t_tail * 1000)
            )

        # Reshape to final shape
        w13_p.set_(w13_p.view(num_experts, w13_k // 16, w13_n * (num_bits // 2)))
        w2_p.set_(w2_p.view(num_experts, w2_k // 16, w2_n * (num_bits // 2)))

    def _prepare_weight_int4_skipres(self, wrapper, original_layer,
                                     gpu_experts_mask, logical_to_gpu_index):
        """[SKIPRES] INT4 staging with GPU-resident experts copied device-to-device.

        Requires _KT_P4_REPACK (slot bytes marlin-final == the inference layer's
        layout). Non-resident experts go through the kt write pipeline with the
        fp8 path's SEQUENCE-indexed double buffering (slot = idx % 2, explicit
        slot pointers), so submit/sync pairing and the slot-reuse copy guard stay
        exact with arbitrary experts skipped. Postprocess is a structural no-op
        under repack (marlin-final bytes), so it is omitted entirely.
        Returns True on success; the caller falls back to legacy on False/raise.
        """
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        if getattr(self, "_p4_async_load", False):
            target_cpu = max(0, num_cpus - 2 - tp_rank)
        # Same known pin side-effect as legacy; the [KT-AFFRESTORE] wrapper on
        # _prepare_weight_int4 (our caller) restores the mask on return.
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_bits, packed_factor, group_size, actorder = (
            self._resolve_int4_quant_params()
        )
        num_experts = layer.num_experts
        device = layer.w13_weight_packed.device

        if actorder != "group":
            for name in [
                "w13_weight_g_idx",
                "w2_weight_g_idx",
                "w13_g_idx_sort_indices",
                "w2_g_idx_sort_indices",
            ]:
                setattr(
                    layer,
                    name,
                    torch.nn.Parameter(
                        torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                        requires_grad=False,
                    ),
                )

        weight_infos = []
        for name in self.WEIGHT_NAMES_INT4:
            cpu_buf = self.cpu_buffers[name]
            gpu_t = getattr(layer, name)
            expert_shape = cpu_buf.shape[1:]
            gpu_t.set_(gpu_t.view((num_experts,) + expert_shape))
            weight_infos.append((name, cpu_buf, gpu_t))

        w13_p = layer.w13_weight_packed
        w2_p = layer.w2_weight_packed
        w13_k, w13_n = w13_p.shape[1] * packed_factor, w13_p.shape[2]
        w2_k, w2_n = w2_p.shape[1] * packed_factor, w2_p.shape[2]

        gpu_expert_ids, cpu_expert_ids = [], []
        for e in range(num_experts):
            (gpu_expert_ids if bool(gpu_experts_mask[e].item())
             else cpu_expert_ids).append(e)

        # Byte-size sanity vs the inference layer (once per call, first resident):
        # a mismatch means the marlin-final premise is broken -> fall back.
        if gpu_expert_ids:
            _g0 = int(logical_to_gpu_index[gpu_expert_ids[0]].item())
            for name, _cb, gpu_t in weight_infos:
                _sr = getattr(original_layer, name)
                if (_sr[_g0].numel() * _sr.element_size()
                        != gpu_t[0].numel() * gpu_t.element_size()):
                    logging.getLogger(__name__).warning(
                        "[SKIPRES] byte-size mismatch on %s (%d vs %d) — "
                        "falling back to legacy", name,
                        _sr[_g0].numel() * _sr.element_size(),
                        gpu_t[0].numel() * gpu_t.element_size())
                    return False

        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        _loop_start = time.perf_counter()

        # --- Phase 1: residents, device-to-device byte copy (marlin-final both
        # sides), BATCHED to 8 launches total ([SKIPRES v2]: the v1 per-expert
        # loop's ~104 launches from the staging thread cost ~70-110ms/layer in
        # driver contention). uint8 views keep it a pure byte move regardless of
        # dtype. On post_stream so the existing tail drain covers them for both
        # the sync and async (slot-ready event) completion paths.
        if gpu_expert_ids:
            # [SKIPRES v3] zero-allocation form: the resident selector maps the
            # SORTED logical ids to gpu rows 0..n-1 (A29), so the source rows
            # are contiguous and no gather temp is needed. v2's index_select
            # temps (~650 MB/layer on a fresh stream each call) exhausted VRAM
            # via per-stream allocator caching under a full pool — falsified by
            # the canonical llm_bench matrix (c2-32k OOM crash, 2026-08-16).
            _srcs = [int(logical_to_gpu_index[e].item()) for e in gpu_expert_ids]
            if _srcs != list(range(len(_srcs))):
                logging.getLogger(__name__).warning(
                    "[SKIPRES] non-contiguous gpu rows %s... — falling back to "
                    "legacy", _srcs[:6])
                return False
            for name, _cb, gpu_t in weight_infos:
                if not getattr(original_layer, name).is_contiguous():
                    logging.getLogger(__name__).warning(
                        "[SKIPRES] non-contiguous source %s — falling back to "
                        "legacy", name)
                    return False
            _res_cpu = torch.tensor(gpu_expert_ids, dtype=torch.long)
            with torch.cuda.stream(post_stream):
                _res_rows = _res_cpu.to(device, non_blocking=True)
                for name, _cb, gpu_t in weight_infos:
                    _sfull = getattr(original_layer, name)
                    _dst8 = gpu_t.view(torch.uint8).view(num_experts, -1)
                    _src8 = _sfull.view(torch.uint8).view(_sfull.shape[0], -1)
                    _dst8.index_copy_(0, _res_rows,
                                      _src8[:len(gpu_expert_ids)])

        # --- Phase 2: CPU experts through the kt write pipeline, sequence slots.
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None
        _t_write_wait = 0.0
        _t_copy_wait = 0.0

        if do_write and cpu_expert_ids:
            w13_packed_buf = self.cpu_buffers["w13_weight_packed"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale"]
            w2_packed_buf = self.cpu_buffers["w2_weight_packed"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale"]
            w13_packed_expert_nbytes = (
                w13_packed_buf.numel() // _KT_STAGE_SLOTS * w13_packed_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // _KT_STAGE_SLOTS * w13_scale_buf.element_size()
            )
            w2_packed_expert_nbytes = (
                w2_packed_buf.numel() // _KT_STAGE_SLOTS * w2_packed_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // _KT_STAGE_SLOTS * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                w13_packed_ptrs = [
                    ptr + slot * w13_packed_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_packed"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale"]
                ]
                w2_packed_ptrs = [
                    ptr + slot * w2_packed_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_packed"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_packed_ptrs,
                    w13_scale_ptrs,
                    w2_packed_ptrs,
                    w2_scale_ptrs,
                )

            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % _KT_STAGE_SLOTS
            if do_write:
                _ts = time.perf_counter()
                wrapper.sync_write_weight_scale_to_buffer()
                _t_write_wait += time.perf_counter() - _ts
                if idx + 1 < len(cpu_expert_ids):
                    # Before writing to slot (idx+1)%2, ensure the previous copy
                    # FROM that slot (recorded at idx-1) has completed.
                    if idx + 1 - _KT_STAGE_SLOTS >= 0:
                        _ts = time.perf_counter()
                        events[idx + 1 - _KT_STAGE_SLOTS].synchronize()
                        _t_copy_wait += time.perf_counter() - _ts
                    submit_write_expert(cpu_expert_ids[idx + 1],
                                        (idx + 1) % _KT_STAGE_SLOTS)

            if dist.is_initialized() and not getattr(self, "_p4_async_load", False):
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _name, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

        _t_loop = time.perf_counter() - _loop_start
        with torch.cuda.stream(post_stream):
            if events:
                post_stream.wait_event(events[-1])
        _tail_start = time.perf_counter()
        _p4_ev = getattr(self, "_p4_slot_ready_event", None)
        if getattr(self, "_p4_async_load", False) and _p4_ev is not None:
            _p4_ev.record(post_stream)
            post_stream.synchronize()
        else:
            torch.cuda.current_stream(device).wait_stream(post_stream)
            torch.cuda.synchronize(device)
        _t_tail = time.perf_counter() - _tail_start
        logging.getLogger(__name__).info(
            "[SKIPRES] INT4 staging: residents=%d d2d cpu=%d piped loop=%.1fms "
            "write_wait=%.1fms copy_wait=%.1fms tail_drain=%.1fms"
            % (len(gpu_expert_ids), len(cpu_expert_ids), _t_loop * 1000,
               _t_write_wait * 1000, _t_copy_wait * 1000, _t_tail * 1000)
        )

        # [SKIPRES-AUDIT2] under CHECK: bitwise-verify the BATCHED resident
        # copies against the inference layer (validates the copy mechanism, not
        # just the source equivalence H5 proved). Runs after the tail drain.
        if _KT_SKIP_RESIDENT_CHECK and gpu_expert_ids:
            try:
                _bad = 0
                for _e in gpu_expert_ids:
                    _g = int(logical_to_gpu_index[_e].item())
                    for _nm, _cb, _gt in weight_infos:
                        _a = _gt[_e].contiguous().view(torch.uint8).view(-1)
                        _b = getattr(original_layer, _nm)[_g].contiguous().view(torch.uint8).view(-1)
                        if _a.numel() != _b.numel() or int((_a != _b).sum().item()) != 0:
                            _bad += 1
                logging.getLogger(__name__).info(
                    "[SKIPRES-AUDIT2] residents=%d bad_tensors=%d",
                    len(gpu_expert_ids), _bad)
            except Exception:
                logging.getLogger(__name__).exception(
                    "[SKIPRES-AUDIT2] audit failed (counts as a gate FAILURE)")
        w13_p.set_(w13_p.view(num_experts, w13_k // 16, w13_n * (num_bits // 2)))
        w2_p.set_(w2_p.view(num_experts, w2_k // 16, w2_n * (num_bits // 2)))
        return True

    def _prepare_weight_fp8(self, wrapper, original_layer=None, gpu_experts_mask=None,
                            logical_to_gpu_index=None):
        """Prepare FP8 block quant weights by writing from KT and copying to GPU.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        FP8 block quant is simpler than INT4 Marlin:
        - No transpose needed (weight layout is already correct)
        - No marlin_repack needed (only INT4 Marlin needs this)
        - No permute_scales needed (only Marlin format needs this)

        The postprocess stage is a no-op for FP8 but provides pipeline synchronization
        to ensure copy(e-2) completes before write(e) overwrites the same slot.

        Optional DeepGemm ue8m0 conversion is handled after all experts are loaded.

        Optimization: If original_layer and gpu_experts_mask are provided, experts
        already on GPU are copied directly (fast GPU-to-GPU), while CPU experts
        use the KT wrapper pipeline.
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_experts = layer.num_experts
        device = layer.w13_weight.device

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_FP8:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            weight_infos.append((name, cpu_buf, gpu_t))

        # Separate GPU experts (direct copy) from CPU experts (KT transfer)
        gpu_expert_ids = []
        cpu_expert_ids = []
        if gpu_experts_mask is not None and original_layer is not None and logical_to_gpu_index is not None:
            for e in range(num_experts):
                if gpu_experts_mask[e].item():
                    gpu_expert_ids.append(e)
                else:
                    cpu_expert_ids.append(e)
        else:
            # Fallback: all experts from CPU
            cpu_expert_ids = list(range(num_experts))

        # --- Phase 1: Copy GPU experts directly (fast GPU-to-GPU) ---
        if gpu_expert_ids:
            for e in gpu_expert_ids:
                gpu_idx = logical_to_gpu_index[e].item()
                for name, _, dst in weight_infos:
                    src = getattr(original_layer, name)  # [num_gpu_experts, ...]
                    dst[e].copy_(src[gpu_idx], non_blocking=True)

        # --- Phase 2: Transfer CPU experts via KT pipeline ---
        if not cpu_expert_ids:
            # All experts are on GPU, nothing more to do
            return

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        # Events indexed by position in cpu_expert_ids
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]

        def postprocess_expert(idx):
            # FP8 doesn't need actual postprocessing (no repack/permute).
            # This function provides a pipeline synchronization point and
            # can be extended for future FP8-specific processing if needed.
            pass

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_weight_buf = self.cpu_buffers["w13_weight"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale_inv"]
            w2_weight_buf = self.cpu_buffers["w2_weight"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale_inv"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_weight_expert_nbytes = (
                w13_weight_buf.numel() // _KT_STAGE_SLOTS * w13_weight_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // _KT_STAGE_SLOTS * w13_scale_buf.element_size()
            )
            w2_weight_expert_nbytes = (
                w2_weight_buf.numel() // _KT_STAGE_SLOTS * w2_weight_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // _KT_STAGE_SLOTS * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                # Use provided slot for double buffering
                w13_weight_ptrs = [
                    ptr + slot * w13_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale_inv"]
                ]
                w2_weight_ptrs = [
                    ptr + slot * w2_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale_inv"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_weight_ptrs,
                    w13_scale_ptrs,
                    w2_weight_ptrs,
                    w2_scale_ptrs,
                )

            # Submit first CPU expert ahead of time
            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % 2  # Double buffering based on iteration index

            # Sync write for expert e, submit write for next CPU expert
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if idx + 1 < len(cpu_expert_ids):
                    next_slot = (idx + 1) % 2
                    # Before writing to next_slot, ensure copy from that slot is complete.
                    if idx > 0:
                        events[idx - 1].synchronize()
                    submit_write_expert(cpu_expert_ids[idx + 1], next_slot)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

            # Postprocess expert idx-1: provides pipeline structure for future extensions
            if idx > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[idx - 1])
                    postprocess_expert(idx - 1)

        # Process last CPU expert
        if cpu_expert_ids:
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(events[-1])
                postprocess_expert(len(cpu_expert_ids) - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

    # NOTE: DeepGemm ue8m0 conversion is not used in KT fallback path.
    # The conversion is handled separately in the normal weight loading path.

    def _prepare_weight_mxfp8(self, wrapper, original_layer=None, gpu_experts_mask=None,
                              logical_to_gpu_index=None):
        """Byte-copy M3 MXFP8 weights from CPU staging buffer to GPU for the
        full-GPU layerwise prefill fallback.

        Shadow ``gpu_method`` stays in the MXFP8 view (``use_mxfp8=True``,
        ``weight_block_size=[1, 32]``). ``Fp8MoEMethod.apply`` then routes
        through ``get_triton_quant_info`` -> ``fused_experts_mxfp8``, which
        consumes the uint8 ue8m0 scale directly via ``tl.dot_scaled`` — no
        block-FP8 conversion, no precision loss.

        Origin: kt-sglang 耦合 (M3 MXFP8 layerwise prefill, native MXFP8).
        """
        # Reset shadow to MXFP8 view (idempotent; ensures the Parameter slot
        # points at the canonical uint8 ue8m0 tensor before byte-copy).
        self.gpu_method.use_mxfp8 = True
        self.gpu_method.weight_block_size = [1, 32]
        self.gpu_layer.w13_weight_scale_inv = self._w13_scale_mxfp8_param
        self.gpu_layer.w2_weight_scale_inv = self._w2_scale_mxfp8_param

        # Byte-copy via the FP8 pipeline (uint8 ue8m0 scale + fp8 weight
        # both copied bytewise from kt-kernel CPU staging buffer).
        # original_layer=None disables the GPU shortcut: the real layer's
        # scale slot may have been mutated by Fp8MoEMethod's post-load step
        # on other paths; force the CPU staging route for canonical bytes.
        self._prepare_weight_fp8(
            wrapper,
            original_layer=None,
            gpu_experts_mask=None,
            logical_to_gpu_index=None,
        )

    def _prepare_weight_mxfp4(self, wrapper, original_layer=None, gpu_experts_mask=None,
                              logical_to_gpu_index=None):
        """Prepare V4-Flash MXFP4 weights for the full-GPU prefill fallback.

        V4-Flash MXFP4 routed-experts share flat attribute names with FP8 block
        (`w13_weight` / `w13_weight_scale_inv` / `w2_weight` / `w2_weight_scale_inv`)
        but with different payload semantics: FP4 e2m1 nibble-packed weights +
        ue8m0 per-kgroup scales instead of FP8 e4m3 weights + FP8 scales. The
        staging-buffer byte-copy machinery in `_prepare_weight_fp8` does not
        care about content semantics, so we reuse it as-is for the 144 GPU +
        112 CPU expert load.

        After all 256 experts are filled into `gpu_layer.w13_weight` etc., we
        re-run `gpu_method.process_weights_after_loading(gpu_layer)`, which
        invokes `convert_v4_weights_to_triton_kernels` and stores the swizzled
        result in `gpu_layer._v4_tk_w13` / `_v4_tk_w13_pcg` / `_v4_tk_w2` /
        `_v4_tk_w2_pcg` — exactly what the downstream `gpu_method.apply` →
        `apply_v4_triton_kernels_moe` path expects to read. This requires the
        outer model loader to have skipped the post-swizzle deletes (gated on
        `kt_gpu_prefill_token_threshold > 0` in `mxfp4_deepseek.py`).

        **No caching**: SharedFullContext is a global singleton whose single
        `gpu_layer` holds one layer's swizzled weights at a time. After layer N
        loads, layer N-1's data is overwritten. A boolean or per-layer-set
        cache would be stale when a different layer has since loaded into the
        same gpu_layer. Every load() call must therefore run the full pipeline.

        Origin: sglang 本身 (V4-Flash full-GPU prefill fallback compat).
        """
        # Phase 1+2: byte-copy via the FP8 path (works for FP4-packed bytes).
        self._prepare_weight_fp8(
            wrapper,
            original_layer=original_layer,
            gpu_experts_mask=gpu_experts_mask,
            logical_to_gpu_index=logical_to_gpu_index,
        )

        # Phase 3: re-swizzle the now-256-expert flat tensors into the
        # triton_kernels form `gpu_method.apply` will consume. Ensure all
        # in-flight CPU→GPU copies from Phase 2 are visible first.
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.gpu_method.process_weights_after_loading(self.gpu_layer)

    def _prepare_weight_fp8_channel(self, wrapper, original_layer=None, gpu_experts_mask=None,
                                     logical_to_gpu_index=None):
        """Prepare FP8 per-channel quant weights by writing from KT and copying to GPU.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        FP8 per-channel quant differs from FP8 block quant:
        - Per-channel scale shape: (num_experts, output_dim, 1) vs (num_experts, blocks_n, blocks_k)
        - Weight name: w13_weight_scale vs w13_weight_scale_inv
        - Both use float8_e4m3fn weights

        Similar to block FP8:
        - No transpose needed (weight layout is already correct)
        - No marlin_repack needed (only INT4 Marlin needs this)
        - No permute_scales needed (only Marlin format needs this)

        The postprocess stage is a no-op for FP8 but provides pipeline synchronization
        to ensure copy(e-2) completes before write(e) overwrites the same slot.

        Optimization: If original_layer and gpu_experts_mask are provided, experts
        already on GPU are copied directly (fast GPU-to-GPU), while CPU experts
        use the KT wrapper pipeline.
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_experts = layer.num_experts
        device = layer.w13_weight.device

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_FP8_CHANNEL:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            weight_infos.append((name, cpu_buf, gpu_t))

        # Separate GPU experts (direct copy) from CPU experts (KT transfer)
        gpu_expert_ids = []
        cpu_expert_ids = []
        if gpu_experts_mask is not None and original_layer is not None and logical_to_gpu_index is not None:
            for e in range(num_experts):
                if gpu_experts_mask[e].item():
                    gpu_expert_ids.append(e)
                else:
                    cpu_expert_ids.append(e)
        else:
            # Fallback: all experts from CPU
            cpu_expert_ids = list(range(num_experts))

        # --- Phase 1: Copy GPU experts directly (fast GPU-to-GPU) ---
        if gpu_expert_ids:
            for e in gpu_expert_ids:
                gpu_idx = logical_to_gpu_index[e].item()
                for name, _, dst in weight_infos:
                    src = getattr(original_layer, name)  # [num_gpu_experts, ...]
                    dst[e].copy_(src[gpu_idx], non_blocking=True)

        # --- Phase 2: Transfer CPU experts via KT pipeline ---
        if not cpu_expert_ids:
            # All experts are on GPU, nothing more to do
            return

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        # Events indexed by position in cpu_expert_ids
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]

        def postprocess_expert(idx):
            # FP8 per-channel doesn't need actual postprocessing (no repack/permute).
            # This function provides a pipeline synchronization point and
            # can be extended for future FP8-specific processing if needed.
            pass

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_weight_buf = self.cpu_buffers["w13_weight"]
            w13_scale_buf = self.cpu_buffers["w13_weight_scale"]
            w2_weight_buf = self.cpu_buffers["w2_weight"]
            w2_scale_buf = self.cpu_buffers["w2_weight_scale"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_weight_expert_nbytes = (
                w13_weight_buf.numel() // _KT_STAGE_SLOTS * w13_weight_buf.element_size()
            )
            w13_scale_expert_nbytes = (
                w13_scale_buf.numel() // _KT_STAGE_SLOTS * w13_scale_buf.element_size()
            )
            w2_weight_expert_nbytes = (
                w2_weight_buf.numel() // _KT_STAGE_SLOTS * w2_weight_buf.element_size()
            )
            w2_scale_expert_nbytes = (
                w2_scale_buf.numel() // _KT_STAGE_SLOTS * w2_scale_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                # Use provided slot for double buffering
                w13_weight_ptrs = [
                    ptr + slot * w13_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight"]
                ]
                w13_scale_ptrs = [
                    ptr + slot * w13_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight_scale"]
                ]
                w2_weight_ptrs = [
                    ptr + slot * w2_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight"]
                ]
                w2_scale_ptrs = [
                    ptr + slot * w2_scale_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight_scale"]
                ]
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_weight_ptrs,
                    w13_scale_ptrs,
                    w2_weight_ptrs,
                    w2_scale_ptrs,
                )

            # Submit first CPU expert ahead of time
            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % 2  # Double buffering based on iteration index

            # Sync write for expert e, submit write for next CPU expert
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if idx + 1 < len(cpu_expert_ids):
                    next_slot = (idx + 1) % 2
                    # Before writing to next_slot, ensure copy from that slot is complete.
                    if idx > 0:
                        events[idx - 1].synchronize()
                    submit_write_expert(cpu_expert_ids[idx + 1], next_slot)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

            # Postprocess expert idx-1: provides pipeline structure for future extensions
            if idx > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[idx - 1])
                    postprocess_expert(idx - 1)

        # Process last CPU expert
        if cpu_expert_ids:
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(events[-1])
                postprocess_expert(len(cpu_expert_ids) - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

    def _prepare_weight_bf16(self, wrapper, original_layer=None, gpu_experts_mask=None,
                             logical_to_gpu_index=None):
        """Prepare BF16/unquantized weights by writing from KT and copying to GPU.

        Pipeline: write(e+1) || copy(e) || postprocess(e-1)

        BF16/unquantized is similar to FP8 block quant:
        - No transpose needed (weight layout is already correct)
        - No marlin_repack needed (only INT4 Marlin needs this)
        - No permute_scales needed (only Marlin format needs this)
        - No scales at all (unlike FP8 which has scale_inv)

        The postprocess stage is a no-op for BF16 but provides pipeline synchronization
        to ensure copy(e-2) completes before write(e) overwrites the same slot.

        Optimization: If original_layer and gpu_experts_mask are provided, experts
        already on GPU are copied directly (fast GPU-to-GPU), while CPU experts
        use the KT wrapper pipeline.
        """
        # Bind Python thread to specific CPU core (last cores for each rank)
        tp_rank = get_tensor_model_parallel_rank()
        num_cpus = os.cpu_count()
        target_cpu = num_cpus - 1 - tp_rank
        os.sched_setaffinity(0, {target_cpu})

        layer = self.gpu_layer
        num_experts = layer.num_experts
        device = layer.w13_weight.device

        # Prepare weight tensors (cpu_buf is double-buffered with shape [2, ...])
        weight_infos = []
        for name in self.WEIGHT_NAMES_BF16:
            cpu_buf = self.cpu_buffers[name]  # Shape: [2, ...expert_shape...]
            gpu_t = getattr(layer, name)  # Shape: [num_experts, ...expert_shape...]
            weight_infos.append((name, cpu_buf, gpu_t))

        # Separate GPU experts (direct copy) from CPU experts (KT transfer)
        gpu_expert_ids = []
        cpu_expert_ids = []
        if gpu_experts_mask is not None and original_layer is not None and logical_to_gpu_index is not None:
            for e in range(num_experts):
                if gpu_experts_mask[e].item():
                    gpu_expert_ids.append(e)
                else:
                    cpu_expert_ids.append(e)
        else:
            # Fallback: all experts from CPU
            cpu_expert_ids = list(range(num_experts))

        # --- Phase 1: Copy GPU experts directly (fast GPU-to-GPU) ---
        if gpu_expert_ids:
            for e in gpu_expert_ids:
                gpu_idx = logical_to_gpu_index[e].item()
                for name, _, dst in weight_infos:
                    src = getattr(original_layer, name)  # [num_gpu_experts, ...]
                    dst[e].copy_(src[gpu_idx], non_blocking=True)

        # --- Phase 2: Transfer CPU experts via KT pipeline ---
        if not cpu_expert_ids:
            # All experts are on GPU, nothing more to do
            return

        # Pipeline: write(e+1) || copy(e) || postprocess(e-1)
        copy_stream = torch.cuda.Stream(device=device)
        post_stream = torch.cuda.Stream(device=device)
        # Events indexed by position in cpu_expert_ids
        events = [torch.cuda.Event() for _ in range(len(cpu_expert_ids))]

        def postprocess_expert(idx):
            # BF16 doesn't need actual postprocessing (no repack/permute/transpose).
            # This function provides a pipeline synchronization point and
            # can be extended for future BF16-specific processing if needed.
            pass

        # Prepare write pipeline (rank 0 only)
        tp_world_size = get_tensor_model_parallel_world_size()
        do_write = tp_rank == 0 and wrapper is not None

        if do_write:
            # Calculate per-expert byte sizes (buffer is double-buffered: [2, ...])
            w13_weight_buf = self.cpu_buffers["w13_weight"]
            w2_weight_buf = self.cpu_buffers["w2_weight"]

            # Buffer shape is [2, ...], so numel() // 2 gives per-expert size
            w13_weight_expert_nbytes = (
                w13_weight_buf.numel() // _KT_STAGE_SLOTS * w13_weight_buf.element_size()
            )
            w2_weight_expert_nbytes = (
                w2_weight_buf.numel() // _KT_STAGE_SLOTS * w2_weight_buf.element_size()
            )

            def submit_write_expert(expert_id, slot):
                # Use provided slot for double buffering
                w13_weight_ptrs = [
                    ptr + slot * w13_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w13_weight"]
                ]
                w2_weight_ptrs = [
                    ptr + slot * w2_weight_expert_nbytes
                    for ptr in self.all_rank_buffer_ptrs["w2_weight"]
                ]
                # For BF16, we pass empty scale pointer lists (no scales)
                w13_scale_ptrs = [0] * tp_world_size
                w2_scale_ptrs = [0] * tp_world_size
                wrapper.submit_write_weight_scale_to_buffer(
                    tp_world_size,
                    expert_id,
                    w13_weight_ptrs,
                    w13_scale_ptrs,
                    w2_weight_ptrs,
                    w2_scale_ptrs,
                )

            # Submit first CPU expert ahead of time
            submit_write_expert(cpu_expert_ids[0], 0)

        for idx, e in enumerate(cpu_expert_ids):
            slot = idx % 2  # Double buffering based on iteration index

            # Sync write for expert e, submit write for next CPU expert
            if do_write:
                wrapper.sync_write_weight_scale_to_buffer()
                if idx + 1 < len(cpu_expert_ids):
                    next_slot = (idx + 1) % 2
                    # Before writing to next_slot, ensure copy from that slot is complete.
                    if idx > 0:
                        events[idx - 1].synchronize()
                    submit_write_expert(cpu_expert_ids[idx + 1], next_slot)

            # Barrier to ensure all ranks see the written data
            if dist.is_initialized():
                dist.barrier(group=get_tp_group().device_group)

            with torch.cuda.stream(copy_stream):
                for _, cpu_buf, gpu_t in weight_infos:
                    gpu_t[e].copy_(cpu_buf[slot], non_blocking=True)
                events[idx].record(copy_stream)

            # Postprocess expert idx-1: provides pipeline structure for future extensions
            if idx > 0:
                with torch.cuda.stream(post_stream):
                    post_stream.wait_event(events[idx - 1])
                    postprocess_expert(idx - 1)

        # Process last CPU expert
        if cpu_expert_ids:
            with torch.cuda.stream(post_stream):
                post_stream.wait_event(events[-1])
                postprocess_expert(len(cpu_expert_ids) - 1)

        torch.cuda.current_stream(device).wait_stream(post_stream)

    def _restore_raw_attrs(self):
        """Restore ctx.gpu_layer weight/scale attributes to raw (pre-repack) format.

        After Marlin repack, attribute shapes and dtypes change (fp8→int32)
        and _weight_scale_inv is renamed to _weight_scale.  This helper
        reverts those changes so downstream code always sees raw format.
        """
        for _stale in ("w13_weight_scale", "w2_weight_scale"):
            if hasattr(self.gpu_layer, _stale):
                delattr(self.gpu_layer, _stale)
        for _sn, (_shape, _dtype, _device) in self._raw_weight_shapes.items():
            _cur = getattr(self.gpu_layer, _sn, None)
            if _cur is None or _cur.shape != _shape or _cur.dtype != _dtype:
                # [FORK-FIX param-requires-grad] torch.nn.Parameter defaults to
                # requires_grad=True, which torch rejects for non-float/complex dtypes.
                # Our compressed-tensors int4 experts are packed into int32, so the
                # upstream (#62) form raises "Only Tensors of floating point and complex
                # dtype can require gradients" at cuda-graph capture. Inference weights
                # never need grad, so this is correct for the fp8 path too.
                setattr(self.gpu_layer, _sn,
                        torch.nn.Parameter(
                            torch.empty(_shape, dtype=_dtype, device=_device),
                            requires_grad=False))
    def load(self, layer_idx, wrapper, original_layer=None, gpu_experts_mask=None,
             logical_to_gpu_index=None):
        """Load weights from disk to GPU via shared memory.

        Args:
            layer_idx: Layer index in the model
            wrapper: KT wrapper for CPU expert weight loading
            original_layer: Original MoE layer with GPU experts (optional)
            gpu_experts_mask: bool tensor [num_experts], True = on GPU (optional)
            logical_to_gpu_index: int tensor [num_experts], maps logical ID to GPU index (optional)
        """
        # [P3-STAGERETAIN] retention primitive for layer-major staging: if this
        # slot already holds layer_idx's fully-staged experts, the gpu_layer is
        # exactly as the previous load left it (apply() never mutates it) - skip
        # the entire reload. INERT under today's chunk-major ordering (a slot
        # never sees the same layer twice consecutively); the enabling piece for
        # the stage-once-per-request arc. Env-gated, default OFF.
        if (
            os.environ.get("KT_STAGE_RETAIN", "0") == "1"
            and getattr(self, "_staged_layer_idx", None) == layer_idx
        ):
            if get_tensor_model_parallel_rank() == 0:
                logger.info(
                    "[P3-STAGERETAIN] layer %d already staged in this slot - skip",
                    layer_idx,
                )
            return
        self._staged_layer_idx = None  # invalidate until this load completes
        for name, param in self.original_params.items():
            setattr(self.gpu_layer, name, param)
        for name, buf in self.original_buffers.items():
            self.gpu_layer.register_buffer(name, buf)

        # [P4-OVERLAP] async staging loads skip the device-wide sync: safety
        # vs the slot's previous consumer is provided by the slot free/ready
        # gates (a device-wide sync HERE would stall the staging thread
        # behind the very compute it is hiding under). Synchronous/legacy
        # loads keep the original bracket unchanged.
        if torch.cuda.is_available() and not getattr(self, "_p4_async_load", False):
            torch.cuda.synchronize()

        tp_rank = get_tensor_model_parallel_rank()
        t0 = time.perf_counter()

        # [P0-FIX restore-raw-attrs scope] #62 added this call for the fp8-Marlin path, where a
        # repack renames _weight_scale_inv -> _weight_scale and changes dtypes. On CT-int4 it is
        # actively harmful: it re-creates the weight/scale Parameters as torch.empty(...) —
        # UNINITIALISED memory — while self.original_params (rebound just above) keeps the previous
        # tensors alive. That (a) leaks a full 256-expert set per staging slot (10.125 GiB across two
        # slots, matching capture 21.10 vs 10.98 GiB pre-merge) and (b) risks experts computing with
        # garbage on every full-GPU prefill, which is deterministic once written and cured only by a
        # restart. int4 needs none of it: the raw shape is already restored allocation-free at the
        # gpu_t.set_(gpu_t.view(...)) below, and w13/w2_weight_scale are int4's PRIMARY names, not
        # repack-derived ones. Gated exactly like the sibling _needs_repack hunks from the same merge.
        if getattr(self, "_is_fp8_quant", False) or getattr(self, "_is_fp8_channel_quant", False):
            self._restore_raw_attrs()

        # Select appropriate prepare_weight method based on quantization type
        # FP8/BF16 methods support GPU expert optimization; INT4 uses full CPU pipeline
        if getattr(self, "_is_mxfp4_quant", False):
            # V4-Flash MXFP4: byte-copy via FP8 path + re-swizzle into
            # triton_kernels form. Origin: sglang 本身.
            self._prepare_weight_mxfp4(wrapper, original_layer, gpu_experts_mask,
                                       logical_to_gpu_index)
        elif getattr(self, "_is_mxfp8_quant", False):
            # M3 MXFP8: byte-copy via FP8 path with original_layer=None
            # (Phase 1 shortcut disabled) + Triton MXFP8->block-FP8 convert
            # on shadow gpu_layer so apply() runs the standard block-FP8
            # deep_gemm path. Origin: kt-sglang 耦合 (v2 bridge).
            self._prepare_weight_mxfp8(wrapper, original_layer, gpu_experts_mask,
                                       logical_to_gpu_index)
        elif self._is_fp8_quant:
            # When the inference layer is Marlin-repacked (int32), the
            # raw fp8 context layer can't share GPU→GPU copies.
            # Disable Phase 1 shortcut by passing original_layer=None.
            self._prepare_weight_fp8(wrapper, None, gpu_experts_mask,
                                     logical_to_gpu_index)
        elif self._is_fp8_channel_quant:
            self._prepare_weight_fp8_channel(wrapper, None, gpu_experts_mask,
                                             logical_to_gpu_index)
        elif self._is_bf16_quant:
            self._prepare_weight_bf16(wrapper, original_layer, gpu_experts_mask,
                                      logical_to_gpu_index)
        else:
            # INT4 Marlin format: write(e+1) || copy(e) || postprocess(e-1)
            # [SKIPRES] forward residency info (used only when KT_SKIP_RESIDENT[_CHECK] armed)
            self._prepare_weight_int4(wrapper, original_layer, gpu_experts_mask,
                                      logical_to_gpu_index)

        # [P4-OVERLAP] async staging: completion is signaled by the slot-ready
        # event recorded after the post_stream drain inside
        # _prepare_weight_int4, which also HOST-drains post_stream before
        # returning — so total_time below remains a true staging wall time
        # and the "prepare weight" log line stays meaningful (recon risk R5).
        if torch.cuda.is_available() and not getattr(self, "_p4_async_load", False):
            torch.cuda.synchronize()

        total_time = (time.perf_counter() - t0) * 1000.0

        if tp_rank == 0:
            logger.info(
                "KT layerwise prefill: layer %d prepare weight = %.2f ms",
                layer_idx,
                total_time,
            )
        # [P3-STAGERETAIN] mark the slot's staged layer (retention key)
        self._staged_layer_idx = layer_idx


def generate_front_loading_masks(
    num_layers: int,
    num_experts: int,
    num_gpu_experts: int,
    first_k_dense_replace: int,
    moe_layer_freq: int,
) -> torch.Tensor:
    """Generate masks by filling layers from first MoE layer onwards.

    Args:
        num_layers: Total number of layers in the model
        num_experts: Number of experts per layer
        num_gpu_experts: Total number of GPU experts to allocate
        first_k_dense_replace: Layer index where MoE layers start
        moe_layer_freq: Frequency of MoE layers (e.g., 1 = every layer, 2 = every other layer)

    Returns:
        Boolean mask tensor of shape [num_layers, num_experts]
    """
    masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")
    remaining = num_gpu_experts

    for layer_idx in range(num_layers):
        is_moe = layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0
        if not is_moe:
            # Dense layer - set all True (bypass KT wrapper)
            masks[layer_idx, :] = True
        elif remaining > 0:
            # MoE layer - allocate GPU experts
            num_for_this_layer = min(remaining, num_experts)
            masks[layer_idx, :num_for_this_layer] = True
            remaining -= num_for_this_layer

    return masks


def generate_uniform_masks(
    num_layers: int,
    num_experts: int,
    num_gpu_experts: int,
    first_k_dense_replace: int,
    moe_layer_freq: int,
) -> torch.Tensor:
    """Generate masks with equal GPU experts per MoE layer.

    Args:
        num_layers: Total number of layers in the model
        num_experts: Number of experts per layer
        num_gpu_experts: Total number of GPU experts to allocate
        first_k_dense_replace: Layer index where MoE layers start
        moe_layer_freq: Frequency of MoE layers

    Returns:
        Boolean mask tensor of shape [num_layers, num_experts]
    """
    masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    # Identify MoE layers
    moe_layers = [
        i for i in range(num_layers)
        if i >= first_k_dense_replace and i % moe_layer_freq == 0
    ]
    num_moe_layers = len(moe_layers)

    if num_moe_layers == 0:
        return masks

    # Distribute GPU experts evenly
    experts_per_layer = num_gpu_experts // num_moe_layers
    remainder = num_gpu_experts % num_moe_layers

    for idx, layer_idx in enumerate(moe_layers):
        # First 'remainder' layers get one extra expert
        num_for_this_layer = experts_per_layer + (1 if idx < remainder else 0)
        num_for_this_layer = min(num_for_this_layer, num_experts)
        masks[layer_idx, :num_for_this_layer] = True

    # Set non-MoE layers to all True
    for layer_idx in range(num_layers):
        if layer_idx < first_k_dense_replace or layer_idx % moe_layer_freq != 0:
            masks[layer_idx, :] = True

    return masks


def generate_random_masks(
    num_layers: int,
    num_experts: int,
    num_gpu_experts: int,
    first_k_dense_replace: int,
    moe_layer_freq: int,
    seed: int = 42,
) -> torch.Tensor:
    """Generate masks by randomly selecting GPU experts (fixed seed).

    Args:
        num_layers: Total number of layers in the model
        num_experts: Number of experts per layer
        num_gpu_experts: Total number of GPU experts to allocate
        first_k_dense_replace: Layer index where MoE layers start
        moe_layer_freq: Frequency of MoE layers
        seed: Random seed for reproducibility

    Returns:
        Boolean mask tensor of shape [num_layers, num_experts]
    """
    masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    # Collect all MoE (layer, expert) positions
    moe_positions = []
    for layer_idx in range(num_layers):
        is_moe = layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0
        if is_moe:
            for expert_idx in range(num_experts):
                moe_positions.append((layer_idx, expert_idx))

    # Randomly select positions
    if len(moe_positions) > 0:
        rng = torch.Generator(device='cpu')
        rng.manual_seed(seed)
        num_to_select = min(num_gpu_experts, len(moe_positions))
        selected_indices = torch.randperm(len(moe_positions), generator=rng, device='cpu')[:num_to_select]

        for idx in selected_indices:
            layer_idx, expert_idx = moe_positions[idx]
            masks[layer_idx, expert_idx] = True

    # Set non-MoE layers to all True
    for layer_idx in range(num_layers):
        if layer_idx < first_k_dense_replace or layer_idx % moe_layer_freq != 0:
            masks[layer_idx, :] = True

    return masks


def _init_kt_gpu_experts_masks(server_args: "ServerArgs") -> Optional[torch.Tensor]:
    """Initialize GPU experts masks from activation frequency data.

    Args:
        server_args: Global server arguments

    Returns:
        Masks tensor of shape [num_layers, num_experts], or None if KT not configured
    """
    global _KT_GPU_EXPERTS_MASKS

    if _KT_GPU_EXPERTS_MASKS is not None:
        return _KT_GPU_EXPERTS_MASKS

    # Get model config (unwrap VL configs that nest the text model config)
    hf_config = server_args.get_hf_config()

    # fix for kimi-k2.5 models where text_config holds the actual config
    if getattr(hf_config, "text_config", None) is not None:
        hf_config = hf_config.text_config

    num_layers = getattr(hf_config, "num_hidden_layers", None)
    # Try different attribute names for num_experts
    num_experts = getattr(hf_config, "num_local_experts", None)
    if num_experts is None:
        num_experts = getattr(hf_config, "num_experts", None)
    if num_experts is None:
        num_experts = getattr(hf_config, "n_routed_experts", None)

    if num_layers is None or num_experts is None:
        logger.warning(
            "Could not determine num_layers or num_experts from model config."
        )
        return None

    # Get first_k_dense_replace to identify which layers are MoE layers
    first_k_dense_replace = getattr(hf_config, "first_k_dense_replace", 0) or 0
    moe_layer_freq = getattr(hf_config, "moe_layer_freq", 1)

    # NEW (2026-04-29): V4-Flash has hash-MoE layers at the front (num_hash_layers,
    # typically 3) which the HF DeepseekV3Config treats as first_k_dense_replace=3
    # by default. But hash layers DO have routed experts (n_routed_experts=256)
    # — they are NOT dense. Letting generate_uniform_masks set masks[0..2,:] = True
    # for hash layers makes the kt_ep_wrapper send all 256 experts to a GPU MoE
    # that only loaded num_gpu_experts_per_layer worth of weights, triggering
    # the fused_moe Hidden size mismatch assert. Subtract num_hash_layers so
    # hash layers are correctly classified as MoE for mask purposes.
    # Origin: kt-sglang 耦合 (V4-Flash hash-MoE handling in kt_ep_wrapper).
    num_hash_layers = getattr(hf_config, "num_hash_layers", 0) or 0
    if num_hash_layers > 0:
        first_k_dense_replace = max(0, first_k_dense_replace - num_hash_layers)

    # Normalize list-form moe_layer_freq (e.g., MiMo-V2-Flash: [0, 1, 1, ...])
    # to standard (first_k_dense_replace, moe_layer_freq=1) form
    if isinstance(moe_layer_freq, list):
        # Find first MoE layer index from the mask
        first_moe = next((i for i, v in enumerate(moe_layer_freq) if v), 0)
        first_k_dense_replace = max(first_k_dense_replace or 0, first_moe)
        moe_layer_freq = 1

    # Count actual MoE layers
    num_moe_layers = sum(
        1 for i in range(num_layers)
        if i >= first_k_dense_replace and i % moe_layer_freq == 0
    )
    total_experts = num_moe_layers * num_experts
    logger.debug(
        "[kt-mask] num_layers=%d num_experts=%d first_k_dense_replace=%s (type=%s) "
        "moe_layer_freq=%s (type=%s) computed_num_moe_layers=%d "
        "hf_config_class=%s.%s num_hash_layers=%s n_hash_layers=%s",
        num_layers, num_experts,
        first_k_dense_replace, type(first_k_dense_replace).__name__,
        moe_layer_freq, type(moe_layer_freq).__name__,
        num_moe_layers,
        type(hf_config).__module__, type(hf_config).__name__,
        getattr(hf_config, 'num_hash_layers', '<missing>'),
        getattr(hf_config, 'n_hash_layers', '<missing>'),
    )

    # Determine num_gpu_experts (total across all layers)
    if server_args.kt_gpu_experts_ratio is not None:
        # Use ratio to calculate total GPU experts
        num_gpu_experts = int(total_experts * server_args.kt_gpu_experts_ratio)
        if server_args.kt_num_gpu_experts is not None:
            logger.warning(
                f"--kt-gpu-experts-ratio={server_args.kt_gpu_experts_ratio} is set, "
                f"ignoring --kt-num-gpu-experts={server_args.kt_num_gpu_experts}. "
                f"Actual total GPU experts: {num_gpu_experts} "
                f"(= {total_experts} total experts × {server_args.kt_gpu_experts_ratio})"
            )
        else:
            logger.info(
                f"Using kt_gpu_experts_ratio={server_args.kt_gpu_experts_ratio}, "
                f"total GPU experts: {num_gpu_experts} "
                f"(= {total_experts} total experts × {server_args.kt_gpu_experts_ratio})"
            )
    elif server_args.kt_num_gpu_experts is not None:
        # kt_num_gpu_experts is per-layer, multiply by num_moe_layers
        num_gpu_experts = server_args.kt_num_gpu_experts * num_moe_layers
        logger.info(
            f"Using kt_num_gpu_experts={server_args.kt_num_gpu_experts} per layer, "
            f"total GPU experts: {num_gpu_experts} "
            f"(= {server_args.kt_num_gpu_experts} × {num_moe_layers} MoE layers)"
        )
    else:
        logger.warning("Either kt_num_gpu_experts or kt_gpu_experts_ratio is required but not set.")
        return None

    # Get GPU expert placement strategy
    strategy = server_args.kt_expert_placement_strategy

    # Generate masks based on strategy
    tp_rank = get_tensor_model_parallel_rank()

    if strategy == "frequency":
        # Load activation frequency from init_expert_location if it's a .pt file
        init_loc = server_args.init_expert_location
        has_activation_freq = init_loc and init_loc.endswith(".pt")

        if has_activation_freq:
            logger.info("Loading activation frequency from %s", init_loc)
            loaded_data = torch.load(init_loc, map_location="cpu", weights_only=True)
            # Handle both dict format (from ExpertDistributionRecorder) and raw tensor
            if isinstance(loaded_data, dict):
                if "logical_count" in loaded_data:
                    activation_counts = loaded_data["logical_count"]
                else:
                    raise ValueError(
                        f"Loaded dict does not contain 'logical_count' key. "
                        f"Available keys: {list(loaded_data.keys())}"
                    )
            else:
                activation_counts = loaded_data
            # Expected shape: [buffer_size, num_layers, num_experts]
            if activation_counts.dim() != 3:
                raise ValueError(
                    f"Expected activation counts tensor with 3 dims [buffer_size, num_layers, num_experts], "
                    f"got {activation_counts.dim()} dims with shape {activation_counts.shape}"
                )
            _, file_num_layers, file_num_experts = activation_counts.shape
            if file_num_layers != num_layers:
                raise ValueError(
                    f"Activation counts num_layers ({file_num_layers}) doesn't match "
                    f"model num_layers ({num_layers})"
                )
            if file_num_experts != num_experts:
                raise ValueError(
                    f"Activation counts num_experts ({file_num_experts}) doesn't match "
                    f"model num_experts ({num_experts})"
                )
            # Sum across buffer_size (dim0) to get total activation counts per expert
            activation_freq = activation_counts.sum(dim=0).float()  # [num_layers, num_experts]
            logger.info("Using frequency-based strategy with activation frequency data")
        else:
            # No activation frequency file, use zeros (uniform distribution)
            logger.warning(
                "Using frequency-based strategy WITHOUT activation frequency data "
                "(uniform distribution fallback)"
            )
            activation_freq = torch.zeros(num_layers, num_experts, dtype=torch.float32)
            # For layers that are actually MoE layers, set uniform distribution
            for layer_idx in range(num_layers):
                if layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0:
                    activation_freq[layer_idx, :] = 1.0

        # Generate masks on rank 0
        if tp_rank == 0:
            masks = generate_gpu_experts_masks(activation_freq, num_gpu_experts)
            # For non-MoE layers, set all experts to GPU
            for layer_idx in range(num_layers):
                if layer_idx < first_k_dense_replace or layer_idx % moe_layer_freq != 0:
                    masks[layer_idx, :] = True
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    elif strategy == "front-loading":
        if tp_rank == 0:
            logger.info("Using front-loading strategy for GPU expert placement")
            masks = generate_front_loading_masks(
                num_layers, num_experts, num_gpu_experts,
                first_k_dense_replace, moe_layer_freq
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    elif strategy == "uniform":
        if tp_rank == 0:
            logger.info("Using uniform strategy for GPU expert placement")
            masks = generate_uniform_masks(
                num_layers, num_experts, num_gpu_experts,
                first_k_dense_replace, moe_layer_freq
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    elif strategy == "random":
        if tp_rank == 0:
            logger.info("Using random strategy for GPU expert placement (seed=42)")
            masks = generate_random_masks(
                num_layers, num_experts, num_gpu_experts,
                first_k_dense_replace, moe_layer_freq, seed=42
            )
        else:
            masks = torch.zeros(num_layers, num_experts, dtype=torch.bool, device="cpu")

    else:
        raise ValueError(f"Unknown kt_expert_placement_strategy: {strategy}")

    if dist.is_initialized():
        dist.broadcast(masks, src=0, group=get_tp_group().cpu_group)

    _KT_GPU_EXPERTS_MASKS = masks

    # Log per-layer GPU expert counts (rank 0 only, MoE layers only)
    if tp_rank == 0:
        per_layer_gpu_experts = masks.sum(dim=1).cpu().tolist()
        for layer_idx, num_gpu in enumerate(per_layer_gpu_experts):
            is_moe_layer = (
                layer_idx >= first_k_dense_replace
                and layer_idx % moe_layer_freq == 0
            )
            # Only log for actual MoE layers
            if is_moe_layer:
                logger.info(
                    "KT GPU experts: layer %d (MoE) has %d GPU experts",
                    layer_idx,
                    int(num_gpu),
                )

        # Count total GPU experts only for actual MoE layers
        total_moe_gpu_experts = sum(
            masks[i].sum().item()
            for i in range(num_layers)
            if i >= first_k_dense_replace and i % moe_layer_freq == 0
        )
        num_moe_layers = sum(
            1 for i in range(num_layers)
            if i >= first_k_dense_replace and i % moe_layer_freq == 0
        )
        logger.info(
            "Generated KT GPU experts masks using '%s' strategy: %d MoE layers (out of %d total layers) x %d experts, "
            "total GPU experts in MoE layers = %d",
            strategy, num_moe_layers, num_layers, num_experts, total_moe_gpu_experts
        )

    return _KT_GPU_EXPERTS_MASKS


def create_kt_config_from_server_args(
    server_args: "ServerArgs", layer_idx: int
) -> Optional[KTConfig]:
    """Create KTConfig from ServerArgs if KT is configured.

    Args:
        server_args: Global server arguments
        layer_idx: Layer index in the model

    Returns:
        KTConfig if KT is configured and not disabled, None otherwise
    """
    # Check if KT EP wrapper is disabled (e.g., for draft models in speculative decoding)
    from sglang.srt.layers.moe.utils import is_kt_ep_wrapper_disabled

    if is_kt_ep_wrapper_disabled():
        return None

    if server_args.kt_weight_path is None:
        return None

    # Get GPU experts masks (initializes if needed)
    masks = _init_kt_gpu_experts_masks(server_args)
    if masks is None:
        return None

    # Get num_layers from model config (unwrap VL configs)
    hf_config = server_args.get_hf_config()
    if hasattr(hf_config, "text_config"):
        hf_config = hf_config.text_config
    num_layers = getattr(hf_config, "num_hidden_layers", None)

    # NOTE: hash-layer skip experiment was tried here (return None when
    # layer_idx < num_hash_layers); it didn't help because the underlying
    # fused_moe shape-mismatch in V4 hash MoE happens with or without KT wrap.
    # Reverted; root cause is in V4 MoE weight layout vs sglang fused_moe.

    # Get mask for this specific layer
    gpu_experts_mask = masks[layer_idx]

    return KTConfig(
        layer_idx=layer_idx,
        gpu_experts_mask=gpu_experts_mask,
        cpuinfer_threads=server_args.kt_cpuinfer,
        threadpool_count=server_args.kt_threadpool_count,
        numa_nodes=server_args.kt_numa_nodes,
        weight_path=server_args.kt_weight_path,
        chunked_prefill_size=server_args.chunked_prefill_size,
        method=server_args.kt_method,
        max_deferred_experts_per_token=server_args.kt_max_deferred_experts_per_token,
        num_layers=num_layers,
        gpu_prefill_token_threshold=server_args.kt_gpu_prefill_token_threshold,
        kt_enable_dynamic_expert_update=server_args.kt_enable_dynamic_expert_update,
        expert_lora_path=getattr(server_args, "kt_expert_lora_path", None),
    )


@torch.compile(dynamic=True, backend=get_compiler_backend())
def mask_and_remap_expert_ids(
    topk_ids: torch.Tensor,
    gpu_experts_mask: torch.Tensor,
    logical_to_gpu_index: torch.Tensor,
) -> torch.Tensor:
    """Mask CPU expert IDs and remap GPU expert IDs to weight indices.

    This function:
    1. Sets CPU expert IDs (gpu_experts_mask=False) to -1 so GPU kernel skips them
    2. Remaps GPU expert IDs to GPU weight indices (0 to num_gpu_experts-1)

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing logical expert IDs
        gpu_experts_mask: Boolean tensor of shape [num_experts] where True indicates GPU expert
        logical_to_gpu_index: Int tensor of shape [num_experts] mapping logical ID to GPU index

    Returns:
        Remapped topk_ids tensor with GPU indices for GPU experts, -1 for CPU experts
    """
    is_gpu_expert = gpu_experts_mask[topk_ids]
    # For GPU experts: remap to GPU weight index; for CPU experts: set to -1
    remapped_ids = torch.where(is_gpu_expert, logical_to_gpu_index[topk_ids], -1)
    return remapped_ids


def select_top_experts_from_batch(
    topk_ids: torch.Tensor,
    num_experts: int,
    num_gpu_experts: int,
) -> torch.Tensor:
    """Select top N most frequently activated experts from batch routing results.

    Args:
        topk_ids: Tensor of shape [num_tokens, top_k] containing logical expert IDs
        num_experts: Total number of experts in the layer
        num_gpu_experts: Number of experts to select for GPU

    Returns:
        Tensor of shape [num_gpu_experts] containing selected expert IDs (sorted)

    Edge cases:
        - If batch has fewer unique experts than num_gpu_experts, fills remaining
          slots with least-activated experts (maintaining determinism)
        - Handles ties by preferring lower expert IDs (deterministic)
    """
    # Count activation frequency for each expert in this batch
    expert_counts = torch.zeros(num_experts, dtype=torch.int64, device=topk_ids.device)

    # Flatten topk_ids and count occurrences
    flat_ids = topk_ids.flatten()
    # Filter out invalid IDs (< 0 or >= num_experts)
    valid_mask = (flat_ids >= 0) & (flat_ids < num_experts)
    valid_ids = flat_ids[valid_mask]

    if valid_ids.numel() > 0:
        expert_counts.index_add_(0, valid_ids, torch.ones_like(valid_ids, dtype=torch.int64))

    # Select top num_gpu_experts by frequency
    # For ties, torch.topk with sorted=True will prefer earlier indices (deterministic)
    _, selected_indices = torch.topk(
        expert_counts,
        k=min(num_gpu_experts, num_experts),
        largest=True,
        sorted=True  # Ensures deterministic tie-breaking
    )

    # Sort selected indices for easier debugging and consistent ordering
    selected_experts = selected_indices.sort()[0]

    return selected_experts


def copy_experts_weights_int4(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy INT4 Marlin expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight_packed: Packed INT4 weights for gate+up projection
        - w13_weight_scale: FP16 scales for w13
        - w2_weight_packed: Packed INT4 weights for down projection
        - w2_weight_scale: FP16 scales for w2
    """
    weight_names = ["w13_weight_packed", "w13_weight_scale", "w2_weight_packed", "w2_weight_scale"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            # In src_layer, expert at logical_id is at index logical_id
            # In dst_layer, we write to gpu_index dst_idx
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def copy_experts_weights_fp8(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy FP8 block quant expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight: FP8 weights for gate+up projection
        - w13_weight_scale_inv: FP32 inverse scales for w13
        - w2_weight: FP8 weights for down projection
        - w2_weight_scale_inv: FP32 inverse scales for w2
    """
    weight_names = ["w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def copy_experts_weights_fp8_channel(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy FP8 per-channel quant expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight: FP8 weights for gate+up projection
        - w13_weight_scale: FP32 per-channel scales for w13
        - w2_weight: FP8 weights for down projection
        - w2_weight_scale: FP32 per-channel scales for w2
    """
    weight_names = ["w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def copy_experts_weights_bf16(
    src_layer: torch.nn.Module,
    dst_layer: torch.nn.Module,
    selected_experts: torch.Tensor,
) -> None:
    """Copy BF16/unquantized expert weights from source to destination layer.

    Args:
        src_layer: Source layer (temporary full GPU layer) with all experts
        dst_layer: Destination layer (original layer) with subset of experts
        selected_experts: Tensor of logical expert IDs to copy (shape: [num_gpu_experts])

    This copies:
        - w13_weight: BF16 weights for gate+up projection
        - w2_weight: BF16 weights for down projection
    """
    weight_names = ["w13_weight", "w2_weight"]

    # Build mapping: selected logical ID -> dst GPU index
    logical_to_dst_index = {
        int(selected_experts[i].item()): i
        for i in range(len(selected_experts))
    }

    for weight_name in weight_names:
        src_weight = getattr(src_layer, weight_name)  # [global_num_experts, ...]
        dst_weight = getattr(dst_layer, weight_name)  # [num_gpu_experts, ...]

        # Copy each selected expert
        for logical_id, dst_idx in logical_to_dst_index.items():
            dst_weight[dst_idx].copy_(src_weight[logical_id], non_blocking=False)


def update_gpu_expert_mappings(
    selected_experts: torch.Tensor,
    num_experts: int,
    device: torch.device,
):
    """Update GPU expert mapping tables based on newly selected experts.

    Args:
        selected_experts: Tensor of logical expert IDs now on GPU (shape: [num_gpu_experts])
        num_experts: Total number of experts in layer
        device: Target CUDA device for mapping tensors

    Returns:
        Tuple of (gpu_experts_mask, logical_to_gpu_index, gpu_index_to_logical):
            - gpu_experts_mask: CPU bool tensor [num_experts], True = on GPU
            - logical_to_gpu_index: CUDA int32 tensor [num_experts], maps logical -> GPU index
            - gpu_index_to_logical: CPU int32 tensor [num_gpu_experts], reverse mapping
    """
    num_gpu_experts = len(selected_experts)

    # Create new mask (CPU tensor)
    gpu_experts_mask_cpu = torch.zeros(num_experts, dtype=torch.bool, device='cpu')
    gpu_experts_mask_cpu[selected_experts.cpu()] = True

    # Create logical_to_gpu_index (CUDA tensor)
    logical_to_gpu_index = torch.full(
        (num_experts,), -1, dtype=torch.int32, device=device
    )
    for gpu_idx, logical_id in enumerate(selected_experts):
        logical_to_gpu_index[logical_id] = gpu_idx

    # Create gpu_index_to_logical (CPU tensor for weight loading)
    gpu_index_to_logical_cpu = selected_experts.cpu().to(torch.int32)

    return gpu_experts_mask_cpu, logical_to_gpu_index, gpu_index_to_logical_cpu


def update_kt_wrapper_masks(
    wrapper: Optional["KTMoEWrapper"],
    gpu_experts_mask_cpu: torch.Tensor,
) -> None:
    """Update KT wrapper's internal GPU experts mask (rank 0 only).

    Args:
        wrapper: KTMoEWrapper instance (None if not rank 0)
        gpu_experts_mask_cpu: New GPU experts mask to apply

    The wrapper needs updated masks to correctly route tokens to CPU vs GPU experts.
    This is called on rank 0 only since only rank 0 has the wrapper instance.

    CRITICAL: wrapper.gpu_experts_mask is a pinned memory tensor whose pointer is shared
    with C++ code. We MUST use .copy_() to update in-place, not replace the reference.
    """
    if wrapper is None:
        return

    # Update wrapper's internal mask IN-PLACE
    # CRITICAL: The C++ code holds a pointer to this tensor's memory.
    # Replacing the reference would leave C++ pointing to old/freed memory.
    wrapper.gpu_experts_mask.copy_(gpu_experts_mask_cpu)


class KTEPWrapperMethod(FusedMoEMethodBase):
    """Wrapper for any MoE quantization method to enable CPU-GPU expert parallelism.

    This wrapper coordinates parallel execution of:
    - GPU experts (identified by gpu_experts_mask=True) using any quantization method
    - CPU experts (identified by gpu_experts_mask=False) using AMX/AVX instructions

    The wrapper implements the submit-compute-sync pattern:
    1. Submit CPU expert computation (non-blocking)
    2. Execute GPU expert computation in parallel
    3. Synchronize and merge CPU+GPU results

    Example:
        # Wrap any GPU method with AMX/AVX CPU expert support
        gpu_method = CompressedTensorsWNA16MoEMethod(quant_config, prefix)
        kt_config = KTConfig(layer_idx=0, gpu_experts_mask=mask, ...)
        method = KTEPWrapperMethod(gpu_method, kt_config)
    """

    # Tag for quant_method_registry.is_wrapped_method() — set as a class
    # attribute so isinstance-style checks in deepseek_v2 / glm4_moe work
    # without importing this module.
    _quant_wrapper_id = "kt_ep"

    def __init__(
        self,
        gpu_method: FusedMoEMethodBase,
        kt_config: KTConfig,
    ):
        """Initialize the KT EP wrapper.

        Args:
            gpu_method: The quantization method to use for GPU experts
            kt_config: Configuration for KT CPU expert computation
        """
        if not KTRANSFORMERS_AVAILABLE:
            raise ImportError(
                "kt_kernel is not installed. To use KTransformers EP wrapper, please install kt_kernel."
            )

        self.gpu_method = gpu_method
        self.kt_config = kt_config
        self.gpu_experts_mask = kt_config.gpu_experts_mask  # bool tensor [num_experts], on CPU
        self.num_gpu_experts = int(self.gpu_experts_mask.sum().item())
        self.kt_expert_lora_path = kt_config.expert_lora_path
        self.kt_expert_lora_enabled = bool(self.kt_expert_lora_path)
        self.kt_expert_lora_weights: Optional[KTExpertLoraWeights] = None
        self.override_num_local_experts = True
        self.gpu_method.num_gpu_experts = self.num_gpu_experts
        self.tp_rank = get_tensor_model_parallel_rank()
        if self.kt_expert_lora_enabled:
            if self.num_gpu_experts != 0:
                raise ValueError(
                    "--kt-expert-lora-path first supports CPU experts only. "
                    "Set --kt-num-gpu-experts 0 and do not enable "
                    "--kt-gpu-experts-ratio."
                )
            if kt_config.gpu_prefill_token_threshold:
                raise ValueError(
                    "--kt-expert-lora-path is not compatible with "
                    "--kt-gpu-prefill-token-threshold in the first single-adapter "
                    "implementation."
                )
            if kt_config.kt_enable_dynamic_expert_update:
                raise ValueError(
                    "--kt-expert-lora-path is not compatible with "
                    "--kt-enable-dynamic-expert-update in the first single-adapter "
                    "implementation."
                )
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[kt-wrap-init] tp_rank=%d layer_idx=%s num_gpu_experts=%d "
                "mask_sum=%d mask_shape=%s gpu_method=%s",
                self.tp_rank,
                kt_config.layer_idx,
                self.num_gpu_experts,
                int(self.gpu_experts_mask.sum().item()),
                tuple(self.gpu_experts_mask.shape),
                type(gpu_method).__name__,
            )

        # Mapping tables for non-contiguous GPU expert allocation (CPU tensors)
        # Used by weight_loader to remap expert_id when loading weights
        gpu_expert_indices = torch.where(self.gpu_experts_mask)[0]
        self.logical_to_gpu_index = torch.full(
            (len(self.gpu_experts_mask),), -1, dtype=torch.int32
        )
        self.logical_to_gpu_index[gpu_expert_indices] = torch.arange(
            len(gpu_expert_indices), dtype=torch.int32
        )
        self.gpu_index_to_logical = gpu_expert_indices.to(torch.int32)

        # CUDA tensors for inference (will be set in create_weights)
        self.gpu_experts_mask_cuda = None
        self.logical_to_gpu_index_cuda = None

        self.gpu_prefill_token_threshold = kt_config.gpu_prefill_token_threshold or 0
        self._full_init_args = None
        self.wrapper: Optional[KTMoEWrapper] = None

        # Dual-stream parallelism: cpu_stream for CPU expert operations,
        # main stream for GPU computation (initialized in create_weights)
        self._cpu_stream: Optional[torch.cuda.Stream] = None
        self._sync_done_event: Optional[torch.cuda.Event] = None  # CPU computation done

        # Shared staging buffer reference (initialized in create_weights, shared across all layers)
        self._shared_staging_buffer: Optional[SharedStagingBuffer] = None
        self._staging_buffer_max_size: int = kt_config.chunked_prefill_size or 8192

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Create weights for both GPU and CPU experts.

        Args:
            layer: The MoE layer module
            num_experts: Total number of experts (GPU + CPU)
            hidden_size: Hidden dimension size
            intermediate_size_per_partition: Intermediate size per TP partition
            params_dtype: Data type for parameters
            **extra_weight_attrs: Additional weight attributes
        """
        self.global_num_experts = num_experts
        self._full_init_args = (
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
        )
        # [P4-OVERLAP] registry layer_idx -> (wrapper, layer, kt_config) at
        # wrapper creation, so a full-GPU pass can prefetch the NEXT MoE
        # layer's staging. Pure dict insert — inert unless KT_P4_OVERLAP=1.
        _p4_register_layer(self.kt_config.layer_idx, self, layer, self.kt_config)

        # Get required parameters from layer object
        # top_k: number of experts selected per token
        num_experts_per_tok = layer.top_k

        # intermediate_size_full: full intermediate size before TP partitioning
        intermediate_size_full = (
            layer.intermediate_size_per_partition * layer.moe_tp_size
        )

        layer_max_deferred = self.kt_config.max_deferred_experts_per_token or 0
        # [KT-DEFDIST] W6c: the last max(1,k) layers run full-immediate so no deferred bundle
        # dangles past the token (k=0 reproduces the original last-layer-only rule exactly)
        try:
            _kt_defdist_lastk = max(1, int(__import__("os").environ.get("KT_DEFER_DISTANCE", "0") or "0"))
        except ValueError:
            _kt_defdist_lastk = 1
        if (
            self.kt_config.max_deferred_experts_per_token is not None
            and self.kt_config.num_layers is not None
            and self.kt_config.layer_idx >= self.kt_config.num_layers - _kt_defdist_lastk
        ):
            layer_max_deferred = 0

        # 1. Create weights for GPU experts using the wrapped method
        # GPU weights are indexed by gpu_index (0 to num_gpu_experts-1), not logical expert ID
        # The mapping logical_to_gpu_index is used to remap IDs during weight loading and inference
        self.gpu_method.create_weights(
            layer=layer,
            num_experts=self.num_gpu_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=params_dtype,
            **extra_weight_attrs,
        )

        # Move mask and mapping tables to GPU for inference
        target_device = next(layer.parameters()).device
        self.gpu_experts_mask_cuda = self.gpu_experts_mask.to(device=target_device)
        self.logical_to_gpu_index_cuda = self.logical_to_gpu_index.to(device=target_device)

        # Initialize dual-stream for CPU-GPU parallelism (rank 0 only)
        if self.tp_rank == 0:
            self._cpu_stream = torch.cuda.Stream(device=target_device)
            self._sync_done_event = torch.cuda.Event()

            # Get or create shared staging buffer (shared across all MoE layers to save GPU memory)
            self._shared_staging_buffer = get_or_create_shared_staging_buffer(
                max_tokens=self._staging_buffer_max_size,
                hidden_size=hidden_size,
                dtype=params_dtype,
                device=target_device,
            )

        # 2. Initialize KT wrapper for CPU experts
        # CPU experts are identified by gpu_experts_mask=False
        if self.tp_rank == 0:
            # SwiGLU activation params for CPU experts. Source of truth is
            # MoeRunnerConfig, populated by the model file from HF config:
            #   - minimax_m3.py forwards config.swiglu_alpha / swiglu_limit
            #     as gemm1_alpha / gemm1_clamp_limit (swiglu_oai path)
            #   - deepseek_v2.py forwards config.swiglu_limit into the
            #     legacy swiglu_limit slot (DSV4 plain-silu clamp path)
            # kt-kernel C++ accepts a single (alpha, limit) pair and
            # disambiguates by alpha != 0 (swiglu_oai vs plain silu).
            _mrc = getattr(layer, "moe_runner_config", None)
            _cfg_alpha = getattr(_mrc, "gemm1_alpha", None) if _mrc is not None else None
            _cfg_clamp = getattr(_mrc, "gemm1_clamp_limit", None) if _mrc is not None else None
            _cfg_swglim = getattr(_mrc, "swiglu_limit", None) if _mrc is not None else None
            _kt_swiglu_alpha = float(_cfg_alpha) if _cfg_alpha is not None else 0.0
            _kt_swiglu_limit = float(
                _cfg_clamp if _cfg_clamp is not None else (_cfg_swglim or 0.0)
            )
            # kt-kernel guards swiglu_limit to MXFP4/MXFP8 only.
            # Zero it out for other methods (AMXINT4, BF16, etc.)
            # so V4-Flash + non-MXFP runs don't crash at init.
            if (self.kt_config.method or "").upper() not in ("MXFP4", "MXFP8"):
                _kt_swiglu_limit = 0.0
                _kt_swiglu_alpha = 0.0
            common_wrapper_kwargs = dict(
                layer_idx=self.kt_config.layer_idx,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                hidden_size=hidden_size,
                moe_intermediate_size=intermediate_size_full,
                gpu_experts_mask=self.gpu_experts_mask,
                cpuinfer_threads=self.kt_config.cpuinfer_threads,
                threadpool_count=self.kt_config.threadpool_count,
                numa_nodes=self.kt_config.numa_nodes,
                weight_path=self.kt_config.weight_path,
                chunked_prefill_size=self.kt_config.chunked_prefill_size,
            )
            if self.kt_expert_lora_enabled:
                if _kt_swiglu_limit != 0.0:
                    raise ValueError(
                        "--kt-expert-lora-path uses KT SFT wrappers, which do not "
                        "support the V4-2604B swiglu_limit path."
                    )
                self.kt_expert_lora_weights = _load_kt_expert_lora_weights(
                    adapter_path=self.kt_expert_lora_path,
                    layer_idx=self.kt_config.layer_idx,
                    num_experts=num_experts,
                    hidden_size=hidden_size,
                    moe_intermediate_size=intermediate_size_full,
                )
                self.wrapper = KTMoEWrapper(
                    **common_wrapper_kwargs,
                    method=_map_kt_method_to_sft_method(self.kt_config.method),
                    mode="sft",
                    num_gpu_experts=0,
                    lora_rank=self.kt_expert_lora_weights.rank,
                    lora_alpha=self.kt_expert_lora_weights.alpha,
                    max_cache_depth=1,
                )
            else:
                self.wrapper = KTMoEWrapper(
                    **common_wrapper_kwargs,
                    swiglu_limit=_kt_swiglu_limit,
                    swiglu_alpha=_kt_swiglu_alpha,
                    method=self.kt_config.method,
                    max_deferred_experts_per_token=layer_max_deferred,
                )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Process weights after loading from checkpoint.

        Args:
            layer: The MoE layer module
        """
        # 1. Process GPU weights
        if hasattr(self.gpu_method, "process_weights_after_loading"):
            self.gpu_method.process_weights_after_loading(layer)

        # 2. Load CPU weights using KT wrapper
        if self.tp_rank == 0 and self.wrapper is not None:
            torch.cuda.synchronize()

            # Get expert location metadata for CPU expert mapping
            from sglang.srt.eplb.expert_location_dispatch import (
                get_global_expert_location_metadata,
            )

            metadata = get_global_expert_location_metadata()
            if (
                metadata is not None
                and getattr(metadata, "physical_to_logical_map_cpu", None) is not None
            ):
                physical_to_logical_map_cpu = (
                    metadata.physical_to_logical_map_cpu[self.kt_config.layer_idx]
                    .contiguous()
                )
            else:
                # Fallback for setups without EPLB metadata: identity mapping.
                physical_to_logical_map_cpu = torch.arange(
                    layer.num_experts, dtype=torch.int64, device="cpu"
                )
            self.wrapper.load_weights(physical_to_logical_map_cpu)
            if self.kt_expert_lora_enabled:
                if self.kt_expert_lora_weights is None:
                    raise RuntimeError(
                        "KT expert LoRA is enabled but adapter weights were not loaded."
                    )
                lora = self.kt_expert_lora_weights
                if os.environ.get("SGLANG_KT_EXPERT_LORA_DEBUG") == "1":
                    print(
                        "[KT expert LoRA debug] "
                        f"layer={self.kt_config.layer_idx} "
                        f"rank={lora.rank} alpha={lora.alpha} "
                        f"gate_a={tuple(lora.gate_lora_a.shape)}/{lora.gate_lora_a.dtype}/"
                        f"{lora.gate_lora_a.device}/ptr={lora.gate_lora_a.data_ptr()} "
                        f"gate_b={tuple(lora.gate_lora_b.shape)}/{lora.gate_lora_b.dtype}/"
                        f"{lora.gate_lora_b.device}/ptr={lora.gate_lora_b.data_ptr()} "
                        f"up_a={tuple(lora.up_lora_a.shape)}/{lora.up_lora_a.dtype}/"
                        f"{lora.up_lora_a.device}/ptr={lora.up_lora_a.data_ptr()} "
                        f"up_b={tuple(lora.up_lora_b.shape)}/{lora.up_lora_b.dtype}/"
                        f"{lora.up_lora_b.device}/ptr={lora.up_lora_b.data_ptr()} "
                        f"down_a={tuple(lora.down_lora_a.shape)}/{lora.down_lora_a.dtype}/"
                        f"{lora.down_lora_a.device}/ptr={lora.down_lora_a.data_ptr()} "
                        f"down_b={tuple(lora.down_lora_b.shape)}/{lora.down_lora_b.dtype}/"
                        f"{lora.down_lora_b.device}/ptr={lora.down_lora_b.data_ptr()}",
                        flush=True,
                    )
                self.wrapper.init_lora_weights(
                    lora.gate_lora_a,
                    lora.gate_lora_b,
                    lora.up_lora_a,
                    lora.up_lora_b,
                    lora.down_lora_a,
                    lora.down_lora_b,
                    torch.zeros_like(lora.gate_lora_a),
                    torch.zeros_like(lora.gate_lora_b),
                    torch.zeros_like(lora.up_lora_a),
                    torch.zeros_like(lora.up_lora_b),
                    torch.zeros_like(lora.down_lora_a),
                    torch.zeros_like(lora.down_lora_b),
                )
                logger.info(
                    "Loaded KT expert LoRA for layer %d from %s (rank=%d, alpha=%.3f)",
                    self.kt_config.layer_idx,
                    self.kt_expert_lora_path,
                    lora.rank,
                    lora.alpha,
                )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: "MoeRunnerConfig"
    ):
        """Create MoE runner for computation.

        Args:
            layer: The MoE layer module
            moe_runner_config: Configuration for MoE runner
        """
        self.moe_runner_config = moe_runner_config

        # Create a separate config for GPU method without routed_scaling_factor.
        # This is because:
        # 1. GPU method's moe_sum_reduce would apply routed_scaling_factor internally
        # 2. KT CPU kernel does NOT apply routed_scaling_factor
        # 3. The combined output (GPU + CPU) would have inconsistent scaling
        # 4. routed_scaling_factor is applied uniformly in deepseek_v2.py forward_normal
        # So we disable it in GPU method to avoid double scaling on GPU part.
        gpu_runner_config = replace(moe_runner_config, routed_scaling_factor=None)
        if self.override_num_local_experts:
            gpu_runner_config = replace(
                gpu_runner_config, num_local_experts=self.num_gpu_experts
            )

        # Delegate to GPU method to create its runner
        self.gpu_method.create_moe_runner(layer, gpu_runner_config)

    def _submit_cpu_forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        if self.kt_expert_lora_enabled:
            self.wrapper.submit_forward_inference(
                hidden_states,
                topk_ids,
                topk_weights,
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )
        else:
            self.wrapper.submit_forward(
                hidden_states,
                topk_ids,
                topk_weights,
                torch.cuda.current_stream(hidden_states.device).cuda_stream,
            )

    def _sync_cpu_forward(self, ref_tensor: torch.Tensor) -> torch.Tensor:
        if self.kt_expert_lora_enabled:
            return self.wrapper.sync_forward_inference(
                torch.cuda.current_stream(ref_tensor.device).cuda_stream,
            )
        return self.wrapper.sync_forward(
            ref_tensor,
            torch.cuda.current_stream(ref_tensor.device).cuda_stream,
        )

    def submit(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Submit CPU expert computation asynchronously (non-blocking).

        This method submits the CPU expert computation to AMX/AVX without waiting
        for completion, allowing GPU computation to proceed in parallel.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # Submit forward task to CPU (non-blocking)
        self._submit_cpu_forward(x, topk_ids, topk_weights)

    def sync(self, x: torch.Tensor) -> torch.Tensor:
        """Synchronize and retrieve CPU expert computation results.

        This method waits for the CPU computation to complete and returns the results.

        Args:
            x: Reference tensor for shape and device information

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(x)

        # Wait for CPU computation and retrieve results
        return self._sync_cpu_forward(x)

    def _submit_with_staged_input(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
        staged_hidden_states: torch.Tensor,
    ) -> None:
        """Submit CPU expert computation using staged hidden states.

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information
            staged_hidden_states: Pre-copied hidden states in staging buffer
        """
        assert (
            self.moe_runner_config.activation == "silu"
        ), "Only SiLU activation is supported."

        if self.tp_rank != 0 or self.wrapper is None:
            return

        topk_output = dispatch_output.topk_output
        topk_weights, topk_ids, _ = topk_output

        # Submit forward task using staged buffer
        self._submit_cpu_forward(staged_hidden_states, topk_ids, topk_weights)

    def _sync_with_staged_input(
        self, staged_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        """Synchronize CPU computation using staged hidden states reference.

        Args:
            staged_hidden_states: Staged buffer used in submit

        Returns:
            CPU expert computation results
        """
        if self.tp_rank != 0 or self.wrapper is None:
            return torch.zeros_like(staged_hidden_states)

        return self._sync_cpu_forward(staged_hidden_states)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: "StandardDispatchOutput",
    ) -> "CombineInput":
        """Execute hybrid CPU+GPU MoE forward pass with parallelism.

        This is the main computation method that coordinates:
        1. Submit CPU expert computation (non-blocking)
        2. Execute GPU expert computation in parallel
        3. Synchronize CPU results and merge with GPU results

        Args:
            layer: The MoE layer module
            dispatch_output: Dispatched tokens and routing information

        Returns:
            Combined computation results from CPU and GPU experts
        """
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        # Record GPU expert mask for distribution tracking (rank 0 only)
        # Use gpu_experts_mask_cuda which is already on GPU for CUDA graph compatibility
        if self.tp_rank == 0:
            recorder = get_global_expert_distribution_recorder()
            recorder.on_gpu_expert_mask(
                self.kt_config.layer_idx, self.gpu_experts_mask_cuda
            )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        num_tokens = int(x.shape[0]) if x.dim() > 0 else 0
        _kt_timing = (
            os.environ.get("SGLANG_KT_HYBRID_TIMING") == "1"
            and self.tp_rank == 0
            and getattr(self.kt_config, "layer_idx", None) in (0, 5, 20, 35)
        )
        _kt_t_apply_start = time.perf_counter() if _kt_timing else None
        _kt_t_after_submit = None
        _kt_t_after_mask = None
        _kt_t_after_gpu = None
        _kt_t_after_sync = None
        _kt_t_after_merge = None
        _kt_t_cpu_wait_ms = 0.0

        # Check for full GPU fallback. The full-GPU path's _build_full_context →
        # _prepare_weight_{mxfp4,fp8,fp8_channel,bf16,int4} helpers read flat
        # `w13_weight` / `w13_weight_packed` attributes off `layer`. V4-Flash
        # MXFP4 (triton_kernels path) optionally preserves these when
        # `kt_gpu_prefill_token_threshold > 0` is set (see
        # `mxfp4_deepseek.process_weights_after_loading`); accept either the
        # flat attr or the v4 triton-kernels marker as a hint that the loader
        # can populate the layer. Layouts without either are still skipped to
        # avoid crashing the scheduler. Origin: sglang 本身 (V4-Flash
        # full-GPU prefill fallback compat).
        _full_gpu_fallback_supported = (
            hasattr(layer, "w13_weight")
            or hasattr(layer, "w13_weight_packed")
            or getattr(layer, "_v4_tk_path", False)
        )
        _kt_prebuild = (
            __import__("os").environ.get("KT_FULLCTX_PREBUILD") == "1"
            and self.kt_config.layer_idx not in _KT_FULLCTX_PREBUILT
        )
        if (
            self.gpu_prefill_token_threshold > 0
            and (num_tokens >= self.gpu_prefill_token_threshold or _kt_prebuild)
            and _full_gpu_fallback_supported
        ):
            if _kt_prebuild:
                _KT_FULLCTX_PREBUILT.add(self.kt_config.layer_idx)  # [KT-FULLCTX-PREBUILD]
            # [P4-SUBSPLIT] sub-layer staged/compute overlap on the singleton
            # (zero extra VRAM): chunk-stage + masked additive applies, hiding
            # chunk k+1's staging under chunk k's grouped-GEMM. Any guard or
            # exception falls back to the legacy full load + unmasked apply.
            _ss = None
            _needs_repack = False  # [MERGE #62] set inside the else-branch below
            if (_KT_P4_SUBSPLIT > 1 and not _KT_P4_OVERLAP and not _kt_prebuild
                    and num_tokens >= self.gpu_prefill_token_threshold):
                _ss = _p4_subsplit_full_gpu(self, layer, dispatch_output)
            if _ss is not None:
                ctx, result, t_compute = _ss
            else:
                ctx = self._build_full_context(layer)

                # [MERGE #62, SCOPED] upstream re-runs quant post-processing on the
                # full-expert gpu_layer before apply() because its fp8 path writes RAW
                # fp8 weights that apply() expects repacked. Restricted to fp8 contexts:
                # for CT-int4 (our production experts) this postprocessing was already
                # extracted into the prepare/P4 path (see _postprocess_expert_int4), so an
                # unguarded call would re-repack already-repacked weights on the full-GPU
                # prefill path. Widen the guard when fp8 GPU experts are adopted.
                _needs_repack = (
                    (
                        getattr(ctx, "_is_fp8_quant", False)
                        or getattr(ctx, "_is_fp8_channel_quant", False)
                    )
                    and hasattr(ctx.gpu_method, "process_weights_after_loading")
                )
                if _needs_repack:
                    ctx.gpu_method.process_weights_after_loading(ctx.gpu_layer)

                t_compute = time.perf_counter()
                result = ctx.gpu_method.apply(ctx.gpu_layer, dispatch_output)
            # [P4-OVERLAP] prefetch trigger: layer N's kernels are LAUNCHED
            # at this point and the synchronize below is where the main
            # thread blocks ~90-260 ms — kick staging of the next MoE layer
            # into the other slot NOW so it runs under that window.
            if _KT_P4_OVERLAP:
                _p4_prefetch_next(self, num_tokens)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            compute_time = (time.perf_counter() - t_compute) * 1000.0

            # Dynamic expert update: analyze batch and update GPU experts.
            # MUST run BEFORE _restore_raw_attrs() because on Ampere FP8 the
            # Marlin repack changes weight shapes/dtypes, and
            # _restore_raw_attrs() creates empty tensors (torch.empty) to
            # restore the raw fp8 format, destroying the weight data.
            # Skip for V4-Flash MXFP4 — `_update_gpu_experts_from_batch` →
            # `copy_experts_weights_int4` hardcodes int4 weight names
            # (`w13_weight_packed` etc.) and crashes on MXFP4 layouts. The
            # full-GPU fallback re-loads all 256 experts on every fire anyway,
            # so the dynamic-promote optimization is a no-op for MXFP4. Origin:
            # sglang 本身 (V4-Flash full-GPU prefill fallback compat).
            _mxfp4_skip_dyn_update = getattr(ctx, "_is_mxfp4_quant", False)
            if (self.kt_config.kt_enable_dynamic_expert_update
                    and not _mxfp4_skip_dyn_update):
                t_update = time.perf_counter()
                self._update_gpu_experts_from_batch(
                    layer=layer,
                    ctx=ctx,
                    dispatch_output=dispatch_output,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                update_time = (time.perf_counter() - t_update) * 1000.0

                if self.tp_rank == 0:
                    logger.info(
                        "KT layerwise prefill: layer %d compute = %.2f ms, expert update = %.2f ms",
                        self.kt_config.layer_idx,
                        compute_time,
                        update_time,
                    )
            else:
                if self.tp_rank == 0:
                    logger.info(
                        "KT layerwise prefill: layer %d compute = %.2f ms",
                        self.kt_config.layer_idx,
                        compute_time,
                    )

            # [MERGE #62] restore raw format AFTER the dynamic update so the context is
            # clean for the next layer's load() call. (load() also calls this on entry, so
            # this is idempotent belt-and-braces; kept to stay close to upstream.)
            if _needs_repack:
                ctx._restore_raw_attrs()

            # [P4-OVERLAP] release the slot only after apply() AND the
            # dynamic expert update above (it reads ctx.gpu_layer — recon
            # risk R4); both are torch.cuda.synchronize-bracketed by here, so
            # the staging worker may now safely overwrite this slot.
            if _KT_P4_OVERLAP:
                _p4_release_slot(self)
            return result

        # Step 1: Copy hidden_states to staging buffer and submit CPU computation
        # Staging buffer allows GPU computation to proceed without waiting for D2H copy
        staging_buffer = None
        if self.tp_rank == 0 and self._cpu_stream is not None:
            # Use shared staging buffer (shared across all MoE layers to save GPU memory)
            assert self._shared_staging_buffer is not None, "Shared staging buffer not initialized"
            staging_buffer = self._shared_staging_buffer.get_slice(x.shape[0])

            # Copy to staging buffer on main stream
            staging_buffer.copy_(x, non_blocking=True)

            # SGLANG_KT_HYBRID_NO_CPU_STREAM=1 collapses cpu_stream onto main stream.
            _no_cpu_stream = os.environ.get("SGLANG_KT_HYBRID_NO_CPU_STREAM") == "1"
            if not _no_cpu_stream:
                # Fork to cpu_stream (waits for staging copy to complete)
                self._cpu_stream.wait_stream(torch.cuda.current_stream(x.device))
            from contextlib import nullcontext as _ctx_null
            _stream_ctx = _ctx_null() if _no_cpu_stream else torch.cuda.stream(self._cpu_stream)
            with _stream_ctx:
                # Submit uses staging_buffer, so GPU can modify original x freely
                self._submit_with_staged_input(
                    layer, dispatch_output, staging_buffer
                )
        if _kt_timing:
            if os.environ.get("SGLANG_KT_HYBRID_TIMING_DEEP") == "1":
                torch.cuda.synchronize(x.device)
            _kt_t_after_submit = time.perf_counter()

        # Step 2: Prepare GPU computation by masking and remapping expert IDs
        # CPU expert IDs are set to -1; GPU expert IDs are remapped to GPU weight indices
        topk_ids = topk_output.topk_ids
        masked_topk_ids = mask_and_remap_expert_ids(
            topk_ids, self.gpu_experts_mask_cuda, self.logical_to_gpu_index_cuda
        )

        # Create modified dispatch output for GPU computation
        masked_topk_output = topk_output._replace(topk_ids=masked_topk_ids)
        masked_dispatch_output = dispatch_output._replace(
            topk_output=masked_topk_output
        )
        if _kt_timing:
            if os.environ.get("SGLANG_KT_HYBRID_TIMING_DEEP") == "1":
                torch.cuda.synchronize(x.device)
            _kt_t_after_mask = time.perf_counter()

        # Step 3: Execute GPU expert computation on main stream
        # No wait needed - staging buffer decouples CPU and GPU data access
        # When num_gpu_experts == 0 the gpu_method's weights have shapes that
        # are incompatible with its own apply() (e.g. on SM_120 with V4 Flash
        # where the only routed-expert quant method available, the FP8 fused
        # MoE Triton path, asserts hidden_states.shape[1] == w1.shape[2] -
        # padded_size, which fails because w1 is the empty 0-expert slice).
        # Skip the GPU GEMM entirely and start from zeros; the CPU path then
        # provides 100% of the routed-expert contribution.
        # Origin: kt-sglang 耦合 (sglang/kt_ep_wrapper.py).
        if not getattr(self, "_diag_logged", False) and logger.isEnabledFor(logging.DEBUG):
            self._diag_logged = True
            try:
                _mask_sum = int(self.gpu_experts_mask.sum().item())
            except Exception as e:  # pragma: no cover
                _mask_sum = f"err:{e}"
            logger.debug(
                "[kt-ep-diag] layer=%s num_gpu_experts=%d mask_sum=%s "
                "mask_shape=%s gpu_method=%s",
                getattr(self.kt_config, 'layer_idx', '?'),
                self.num_gpu_experts,
                _mask_sum,
                tuple(self.gpu_experts_mask.shape),
                type(self.gpu_method).__name__,
            )
        # SGLANG_KT_BYPASS_GPU_MOE=1 also short-circuits to zeros, because
        # the kt mask generator returns an all-True (num_gpu_experts ==
        # num_total_experts) per-layer mask in some configurations (e.g. V4
        # Flash + --kt-num-gpu-experts=0), which defeats the
        # num_gpu_experts==0 short-circuit. The env var lets the operator
        # force the bypass without untangling the mask generator.
        if self.num_gpu_experts == 0 or os.environ.get("SGLANG_KT_BYPASS_GPU_MOE") == "1":
            gpu_combine_input = None
            output = torch.zeros_like(x)
            # 2604B sub-mode adds a runtime path-checker assertion in the
            # model (deepseek_v4.py:1169 expects observed == 1 after every
            # MoE forward). The trtllm path bumps it inside its body; the
            # bypass path mirrors that here so the assertion still passes
            # when GPU MoE is short-circuited in favour of CPU experts.
            from sglang.srt.environ import envs as _envs
            if _envs.SGLANG_DSV4_2604_SUBMODE.get() == "2604B":
                from sglang.srt.debug_utils.deepseek_v4_debug_utils import (
                    deepseek_v4_moe_code_path_checker,
                )
                deepseek_v4_moe_code_path_checker.observed += 1
        else:
            gpu_combine_input = self.gpu_method.apply(layer, masked_dispatch_output)
            output = gpu_combine_input.hidden_states
        if _kt_timing:
            if os.environ.get("SGLANG_KT_HYBRID_TIMING_DEEP") == "1":
                torch.cuda.synchronize(x.device)
            _kt_t_after_gpu = time.perf_counter()

        # Step 4: Sync CPU results on cpu_stream, then synchronize streams
        if self.tp_rank == 0 and self._cpu_stream is not None:
            _no_cpu_stream = os.environ.get("SGLANG_KT_HYBRID_NO_CPU_STREAM") == "1"
            from contextlib import nullcontext as _ctx_null
            _stream_ctx = _ctx_null() if _no_cpu_stream else torch.cuda.stream(self._cpu_stream)
            with _stream_ctx:
                # Use staging_buffer for sync to get correct buffer reference
                _kt_t_sync_pre = time.perf_counter() if _kt_t_apply_start is not None else None
                cpu_output = self._sync_with_staged_input(staging_buffer)
                if _kt_t_sync_pre is not None:
                    _kt_t_cpu_wait_ms = (time.perf_counter() - _kt_t_sync_pre) * 1000.0
                if not _no_cpu_stream:
                    self._sync_done_event.record(self._cpu_stream)
            if _kt_timing:
                _kt_t_after_sync = time.perf_counter()

            # Main stream waits for cpu_stream to complete before merging results
            if not _no_cpu_stream:
                torch.cuda.current_stream(x.device).wait_event(self._sync_done_event)
            output = output + cpu_output
        if _kt_timing:
            _kt_t_after_merge = time.perf_counter()
            # Optional: synchronize GPU at end of apply() to capture true GPU
            # work latency (otherwise gpu_apply Python time only captures
            # kernel-launch CPU overhead, not actual GPU compute). DEEP mode
            # serialises streams so per-stage numbers reflect GPU work, not
            # async launch return.
            if os.environ.get("SGLANG_KT_HYBRID_TIMING_DEEP") == "1":
                torch.cuda.synchronize(x.device)
                _kt_t_after_merge = time.perf_counter()

        if _kt_t_apply_start is not None:
            _kt_total_ms = (_kt_t_after_merge - _kt_t_apply_start) * 1000.0
            _stage_submit_ms = (_kt_t_after_submit - _kt_t_apply_start) * 1000.0
            _stage_mask_ms = (_kt_t_after_mask - _kt_t_after_submit) * 1000.0
            _stage_gpu_ms = (_kt_t_after_gpu - _kt_t_after_mask) * 1000.0
            _stage_sync_ms = (
                (_kt_t_after_sync - _kt_t_after_gpu) * 1000.0
                if _kt_t_after_sync is not None else 0.0
            )
            _stage_merge_ms = (
                (_kt_t_after_merge - _kt_t_after_sync) * 1000.0
                if _kt_t_after_sync is not None
                else (_kt_t_after_merge - _kt_t_after_gpu) * 1000.0
            )
            _cls = type(self)
            if not hasattr(_cls, '_kt_layer_step'):
                _cls._kt_layer_step = {}
            _li = getattr(self.kt_config, 'layer_idx', -1)
            _cls._kt_layer_step[_li] = _cls._kt_layer_step.get(_li, 0) + 1
            _step = _cls._kt_layer_step[_li]
            if _step <= 16 or _step % 16 == 0:
                logger.debug(
                    "[kt-time] layer=%s step=%d total=%.2fms submit=%.2f "
                    "mask=%.2f gpu=%.2f sync=%.2f merge=%.2f "
                    "cpu_wait=%.2fms num_tokens=%d",
                    _li, _step, _kt_total_ms, _stage_submit_ms,
                    _stage_mask_ms, _stage_gpu_ms, _stage_sync_ms,
                    _stage_merge_ms, _kt_t_cpu_wait_ms, num_tokens,
                )
        return StandardCombineInput(hidden_states=output)

    def _update_gpu_experts_from_batch(
        self,
        layer: torch.nn.Module,
        ctx: "SharedFullContext",
        dispatch_output: "StandardDispatchOutput",
    ) -> None:
        """Update original layer's GPU experts based on current batch statistics.

        This method:
        1. Analyzes topk_ids to find most frequently activated experts
        2. Copies selected expert weights from ctx.gpu_layer to layer
        3. Updates all mapping tables (gpu_experts_mask, logical_to_gpu_index, etc.)
        4. Broadcasts changes across TP ranks for consistency

        Args:
            layer: Original MoE layer with subset of GPU experts
            ctx: SharedFullContext containing temporary full GPU layer
            dispatch_output: Current batch dispatch output with routing information
        """
        # Step 1: Select top experts (rank 0 computes, broadcasts to all ranks)
        topk_ids = dispatch_output.topk_output.topk_ids
        device = topk_ids.device

        if self.tp_rank == 0:
            selected_experts = select_top_experts_from_batch(
                topk_ids=topk_ids,
                num_experts=self.global_num_experts,
                num_gpu_experts=self.num_gpu_experts,
            )
        else:
            # Create placeholder on other ranks
            selected_experts = torch.zeros(
                self.num_gpu_experts, dtype=torch.int64, device=device
            )

        # Broadcast selected experts to all ranks for consistent weight updates
        if dist.is_initialized():
            dist.broadcast(selected_experts, src=0, group=get_tp_group().device_group)

        # Step 2: Copy selected expert weights from ctx.gpu_layer to layer.
        # Both are already in inference format: apply() already called
        # process_weights_after_loading() which handles Marlin repack.
        if ctx._is_fp8_quant:
            # Ampere Marlin vs native FP8 block quant: Marlin repack renames
            # w13_weight_scale_inv → w13_weight_scale and changes w13_weight
            # dtype fp8→int32.  Use gpu_method class name (invariant) to pick
            # the right attribute-name list.
            if ctx.gpu_method.__class__.__name__.endswith("MarlinMoEMethod"):
                copy_experts_weights_fp8_channel(
                    src_layer=ctx.gpu_layer, dst_layer=layer,
                    selected_experts=selected_experts,
                )
            else:
                copy_experts_weights_fp8(
                    src_layer=ctx.gpu_layer, dst_layer=layer,
                    selected_experts=selected_experts,
                )
        elif ctx._is_fp8_channel_quant:
            copy_experts_weights_fp8_channel(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )
        elif ctx._is_bf16_quant:
            copy_experts_weights_bf16(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )
        else:
            copy_experts_weights_int4(
                src_layer=ctx.gpu_layer,
                dst_layer=layer,
                selected_experts=selected_experts,
            )

        # Step 3: Update mapping tables
        gpu_experts_mask_cpu, logical_to_gpu_index_cuda, gpu_index_to_logical_cpu = (
            update_gpu_expert_mappings(
                selected_experts=selected_experts,
                num_experts=self.global_num_experts,
                device=device,
            )
        )

        # Update instance variables (both CPU and CUDA versions)
        # CRITICAL: Use .copy_() for CUDA tensors to maintain same buffer for CUDA graph compatibility
        # CUDA graph captures tensor memory addresses during decode phase, so we must update
        # in-place rather than replacing the tensor reference
        self.gpu_experts_mask = gpu_experts_mask_cpu  # CPU tensor, safe to replace
        self.gpu_experts_mask_cuda.copy_(gpu_experts_mask_cpu)  # In-place update for CUDA graph
        self.logical_to_gpu_index = logical_to_gpu_index_cuda.cpu()  # CPU version for weight loading
        self.logical_to_gpu_index_cuda.copy_(logical_to_gpu_index_cuda)  # In-place update for CUDA graph
        self.gpu_index_to_logical = gpu_index_to_logical_cpu  # CPU tensor, safe to replace

        # Step 4: Update KT wrapper (rank 0 only)
        if self.tp_rank == 0:
            update_kt_wrapper_masks(self.wrapper, gpu_experts_mask_cpu)

        # Log expert changes (rank 0 only)
        if self.tp_rank == 0:
            logger.debug(
                "KT dynamic update: layer %d updated GPU experts to: %s",
                self.kt_config.layer_idx,
                selected_experts.cpu().tolist(),
            )

    def __getattr__(self, name: str):
        """Delegate attribute access to the wrapped GPU method.

        This allows the wrapper to transparently expose attributes and methods
        from the wrapped GPU quantization method.

        Args:
            name: Attribute name

        Returns:
            Attribute value from gpu_method
        """
        # Avoid infinite recursion for internal attributes
        if name in ("gpu_method", "wrapper", "kt_config"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        return getattr(self.gpu_method, name)

    def _build_full_context(self, layer: torch.nn.Module) -> "SharedFullContext":
        global _SHARED_FULL_CONTEXT

        if _KT_P4_OVERLAP:
            # [P4-OVERLAP] two-slot overlapped path (env-gated). Returns None
            # iff P4 self-disabled (VRAM guard / TP>1 / non-INT4 layout) — in
            # that case fall through to the legacy singleton path below,
            # which adopts slot A when it exists (see _P4Driver.disable).
            _p4_ctx = _p4_build_full_context(self, layer)
            if _p4_ctx is not None:
                return _p4_ctx

        if _SHARED_FULL_CONTEXT is None:
            _SHARED_FULL_CONTEXT = SharedFullContext(
                layer=layer,
                init_args=self._full_init_args,
                global_num_experts=self.global_num_experts,
                moe_runner_config=self.moe_runner_config,
            )

        _SHARED_FULL_CONTEXT.load(
            layer_idx=self.kt_config.layer_idx,
            wrapper=self.wrapper,
            original_layer=layer,
            gpu_experts_mask=self.gpu_experts_mask,
            logical_to_gpu_index=self.logical_to_gpu_index,
        )
        return _SHARED_FULL_CONTEXT


# ---------------------------------------------------------------------------
# Plugin registration: makes KTEPWrapperMethod available to FusedMoE without
# any base-file import. Activated by importing this module, which happens via
# sglang.srt.models.deepseek_v4 -> auto-discovered by ModelRegistry.
# ---------------------------------------------------------------------------

def _kt_ep_predicate(layer, server_args):
    return create_kt_config_from_server_args(server_args, layer.layer_id)


def _kt_ep_factory(layer, gpu_method, kt_config):
    return KTEPWrapperMethod(gpu_method, kt_config)


from sglang.srt.layers.moe.quant_method_registry import register_moe_quant_wrapper

# priority=20 → wraps after mxfp4 (matches PR #38 Phase 3 → outer wrapper)
register_moe_quant_wrapper(
    "kt_ep", _kt_ep_predicate, _kt_ep_factory, priority=20
)


# ===== [KT-AFFRESTORE] ==========================================================================
# SharedFullContext._prepare_weight_{int4,fp8,fp8_channel} each call
# os.sched_setaffinity(0, {target_cpu}) with a ONE-ELEMENT set and never restore the mask. With
# KT_FULLCTX_PREBUILD=1 those run on the MAIN SCHEDULER THREAD during boot warmup, leaving the thread
# that issues every CUDA launch and every kt expert submission pinned to 1 of 192 cores forever.
# That is overlap's 6-8% decode tax (present on BOTH dtypes, invisible to GPU-side profiling).
# The pin is wanted DURING prep (NUMA locality); it must be released after. try/finally does that.
import functools as _aff_ft
import os as _aff_os

_KT_AFF_ON = _aff_os.environ.get("KT_P4_AFFINITY_RESTORE", "1") not in ("0", "false", "False")
try:
    _KT_AFF_FULL = set(_aff_os.sched_getaffinity(0))
except Exception:
    _KT_AFF_FULL = None
# If this module is imported on an already-pinned thread, the captured mask would itself be wrong.
# Fall back to every CPU the machine has.
if _KT_AFF_FULL is not None and len(_KT_AFF_FULL) <= 2:
    try:
        _KT_AFF_FULL = set(range(_aff_os.cpu_count() or 1))
    except Exception:
        pass
_KT_AFF_LOGGED = [False]


def _kt_restore_affinity(where=""):
    """Put the calling thread back on every CPU. No-op when the mask is already full."""
    if not (_KT_AFF_ON and _KT_AFF_FULL):
        return
    try:
        cur = set(_aff_os.sched_getaffinity(0))
        if cur == _KT_AFF_FULL:
            return
        _aff_os.sched_setaffinity(0, _KT_AFF_FULL)
        if not _KT_AFF_LOGGED[0]:
            _KT_AFF_LOGGED[0] = True
            print("[KT-AFFRESTORE] restored main-thread affinity %d -> %d cpus after %s"
                  % (len(cur), len(_KT_AFF_FULL), where or "staging"), flush=True)
    except Exception:
        pass


def _kt_aff_wrap_prepare_methods():
    """Wrap the three pinning methods so the mask is restored on return, by any path."""
    wrapped = []
    for _name in ("_prepare_weight_int4", "_prepare_weight_fp8", "_prepare_weight_fp8_channel"):
        _fn = getattr(SharedFullContext, _name, None)
        if _fn is None or getattr(_fn, "_kt_aff_wrapped", False):
            continue

        def _make(fn):
            @_aff_ft.wraps(fn)
            def _wrapped(*args, **kwargs):
                try:
                    return fn(*args, **kwargs)
                finally:
                    _kt_restore_affinity(fn.__name__)
            _wrapped._kt_aff_wrapped = True
            return _wrapped

        setattr(SharedFullContext, _name, _make(_fn))
        wrapped.append(_name)
    if wrapped:
        print("[KT-AFFRESTORE] wrapped %d staging methods: %s"
              % (len(wrapped), ", ".join(wrapped)), flush=True)


_kt_aff_wrap_prepare_methods()
# ===== [end KT-AFFRESTORE] ======================================================================
