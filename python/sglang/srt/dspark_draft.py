#!/usr/bin/env python3
"""DSpark draft model (DFlash-family) -- sglang packaging for the GLM-5.2 kt fork.

DESTINATION (deploy step, not done by this file): sglang/srt/models/dspark_draft.py
STATUS: DSPARK Phase 2 deliverable -- loadable + unit-provable beside the engine. The
serving forward (ForwardBatch / RadixAttention / draft-KV-pool wiring) is deliberately
NOT implemented yet (plan DSPARK_DFLASH_PLAN.md section 3.2/3.6, Phases 3/5). This module
is the checkpoint-faithful parameter container plus the PROVEN drafting math, exposed
through a ForwardBatch-FREE standalone API so the Phase-2 differential test
(p2_standalone_test.py) can drive it directly against the Phase-1 golden harness
(/root/f2/dspark/gate.py, md5 455c83055aeb1253ef09b58b15c054f0 == the local
dspark_offline_gate.py golden reference).

GOLDEN REFERENCE / provenance
-----------------------------
The math is a 1:1 port of the Phase-1b offline gate harness (itself upstream-verbatim-
verified against sgl-project/sglang@main dspark.py / dflash.py / dflash_worker_v2.py /
dspark_planner.py, and gate-proven on real INT4-MSE hiddens -- JOURNAL 2026-07-16 F19,
tau_TF=3.475 on the INFILL/gamma-8 arm):

  ctx features : ctx = hidden_norm(fc(concat of the 5 aux hiddens))   (fc FIRST, then RMS)
  ctx KV       : per layer k,v = kv_proj_only(ctx); k -> per-head k_norm -> neox rope at
                 the committed token's ABSOLUTE position; v raw; NO input_layernorm on ctx
                 (DSpark/DFlashDraftModel write_target_hidden_kv variant).
  block fwd    : 5x Qwen3 pre-norm decoder (per-head q/k RMSNorm BEFORE rope, rope on q+k
                 at block positions prefix+[0..G-1], SwiGLU MLP), ENCODER_ONLY full
                 bidirectional attention over [ctx || block] (no mask), final RMSNorm.
  base logits  : final_hidden @ lm_head.T  (fp32 output).
  markov head  : vanilla rank-256; step_logits = base_logits[row] + W2(W1[prev]); greedy
                 argmax chain seeded with the anchor token (run_markov_block); fp32 math.
  confidence   : sigmoid(Linear(cat(h_row, W1[prev])) / sts_temperature); fp32 math.

  ALIGNMENT    : the checkpoint is INFILL-aligned -- block ids [anchor, mask x (G-1)],
                 G = block_size = 8, mask row k proposes token t+k (Phase-1 adjudication:
                 infill/g8 tau 3.475 vs nexttoken/g7 tau 1.50 collapse). Proposal-row
                 selection SEMANTICS LIVE IN THE CALLER (worker / test); this module is
                 semantics-agnostic: it computes all G rows.

FORK CONVENTIONS mirrored (read live on lxc112 2026-07-17, venv site-packages sglang):
  - models/qwen3.py         ctor (config, quant_config=None, prefix=""); load_weights over
                            Iterable[Tuple[str, Tensor]] with stacked_params_mapping
                            qkv_proj / gate_up_proj; EntryClass at module bottom.
  - models/registry.py      import_model_classes() imports every sglang.srt.models module
                            and reads module.EntryClass (list supported); arch key = class
                            __name__ == "DSparkDraftModel" == config.json architectures[0].
  - model_loader/loader.py  _initialize_model -> model_class(config=hf_config,
                            quant_config=..., [draft_model_idx=...]) -- so the ctor accepts
                            draft_model_idx defensively.
  - models/qwen3_5_mtp.py   get_embed_and_head()/set_embed_and_head() draft-share hooks.

DELIBERATE PHASE-2 DESIGN DECISIONS
-----------------------------------
1. ZERO top-level sglang imports. The registry imports every models/*.py at engine boot
   (import errors are tolerated but leave the arch unregistered), and the Phase-2 test
   must file-load this module standalone WITHOUT initializing sglang's distributed state
   (QKVParallelLinear & friends require live TP process groups). Parameters therefore use
   plain nn.Linear / nn.Embedding but keep sglang's MERGED parameter names (qkv_proj,
   gate_up_proj) and the exact fork loader mapping, so the Phase-5 swap to the parallel
   classes (we are TP=1) is a rename-free change and load_weights already matches the
   fork loader contract. Forward math computes q/k/v (gate/up) via CONTIGUOUS ROW SLICES
   of the merged weights == bitwise the separate-tensor GEMMs the harness does.
2. Checkpoint layout (safetensors header dumped live 2026-07-17; 64 tensors, NO prefix):
     embed_tokens.weight                    [154880, 6144] bf16   (checkpoint copy)
     lm_head.weight                         [154880, 6144] bf16   (checkpoint copy)
     fc.weight                              [6144, 30720]         (Linear layout, no T)
     hidden_norm.weight / norm.weight       [6144]
     layers.{0..4}.self_attn.{q,k,v}_proj   [4096, 6144]          (stacked into qkv_proj)
     layers.{0..4}.self_attn.o_proj         [6144, 4096]
     layers.{0..4}.self_attn.{q,k}_norm     [64]
     layers.{0..4}.mlp.{gate,up}_proj       [12288, 6144]         (stacked into gate_up)
     layers.{0..4}.mlp.down_proj            [6144, 12288]
     layers.{0..4}.{input,post_attention}_layernorm [6144]
     markov_head.markov_w1.weight           [154880, 256]         (Embedding)
     markov_head.markov_w2.weight           [154880, 256]         (nn.Linear(rank->V))
     confidence_head.proj.weight/.bias      [1, 6400] / [1]       (6400 = hidden+rank)
   The loader still auto-fixes a transposed fc/markov_w2 (harness behavior) and strips
   the speculators-style prefixes ("model.", "speculator.", ...) defensively.
3. fp32 internal math exactly where the harness uses it (norms / rope / softmax / logits /
   markov / confidence). Markov + confidence weights are stored in checkpoint dtype and
   get lazily-cached fp32 copies (cache keyed on device/data_ptr/_version so load or
   .to() invalidates it).
4. NO trust_remote_code, NO speculators library: parse_dspark_draft_config() reads the
   config.json keys directly (schema pinned by speculators_version 0.5.0.dev38).

Phase-3+ open wiring (NOT here; see the Phase-2 report): draft ModelRunner/KV pool,
target aux capture consumption (deepseek_v2.py set_eagle3_layers_to_capture machinery),
DSparkVerifyInput, spec_info.py enum, server_args plumbing.
"""

import json
import logging
import math
import os
from dataclasses import dataclass, fields
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

# Prefixes seen across speculators-format checkpoints (harness STRIP_PREFIXES).
DSPARK_STRIP_PREFIXES = (
    "speculator.model.",
    "speculator.",
    "draft_model.",
    "transformer.",
    "model.",
)

_STACKED_PARAMS_MAPPING = [
    # (merged param name, checkpoint shard name, shard id)  -- fork qwen3.py convention
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
]


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DSparkDraftConfig:
    """Parsed directly from the checkpoint's config.json (values below == the fetched
    RedHatAI/GLM-5.2-speculator.dspark config, re-verified on-box 2026-07-17)."""

    hidden_size: int = 6144
    intermediate_size: int = 12288
    num_hidden_layers: int = 5
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    head_dim: int = 64
    rms_norm_eps: float = 1e-5
    rope_theta: float = 8000000.0
    vocab_size: int = 154880
    draft_vocab_size: int = 154880
    block_size: int = 8                    # anchor + 7 mask rows (training block)
    mask_token_id: int = 154856
    aux_hidden_state_layer_ids: Tuple[int, ...] = (8, 23, 39, 55, 70)
    markov_head_type: str = "vanilla"
    markov_rank: int = 256
    enable_confidence_head: bool = True
    confidence_head_with_markov: bool = True
    max_anchors: int = 1024                # draft ctx window default (plan section 3.6)
    max_rope_positions: int = 1 << 17      # rope cos/sin cache size (harness value)

    @property
    def num_context_features(self) -> int:
        return len(self.aux_hidden_state_layer_ids)

    @property
    def aux_concat_size(self) -> int:
        return self.num_context_features * self.hidden_size

    @classmethod
    def from_source(cls, source) -> "DSparkDraftConfig":
        """Accepts: None (defaults) | DSparkDraftConfig | dict (raw config.json) |
        str/PathLike (config.json file or checkpoint dir) | attribute-style object
        (e.g. a transformers PretrainedConfig-like shim -- uses .to_dict() if present)."""
        if source is None:
            return cls()
        if isinstance(source, cls):
            return source
        if isinstance(source, (str, os.PathLike)):
            path = os.fspath(source)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path) as f:
                return cls._from_raw(json.load(f))
        if isinstance(source, dict):
            return cls._from_raw(source)
        if hasattr(source, "to_dict"):
            try:
                return cls._from_raw(source.to_dict())
            except Exception:  # noqa: BLE001 -- fall through to attribute scrape
                pass
        raw = {}
        for k in ("block_size", "mask_token_id", "markov_rank", "markov_head_type",
                  "max_anchors", "draft_vocab_size", "enable_confidence_head",
                  "confidence_head_with_markov", "aux_hidden_state_layer_ids",
                  "transformer_layer_config"):
            v = getattr(source, k, None)
            if v is not None:
                raw[k] = v
        for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                  "num_attention_heads", "num_key_value_heads", "head_dim",
                  "rms_norm_eps", "rope_theta", "vocab_size"):
            v = getattr(source, k, None)
            if v is not None:
                raw[k] = v
        return cls._from_raw(raw)

    @classmethod
    def _from_raw(cls, raw: dict) -> "DSparkDraftConfig":
        tl = raw.get("transformer_layer_config") or raw
        if not isinstance(tl, dict):  # attribute-style nested config
            tl = {k: getattr(tl, k) for k in
                  ("hidden_size", "intermediate_size", "num_hidden_layers",
                   "num_attention_heads", "num_key_value_heads", "head_dim",
                   "rms_norm_eps", "vocab_size", "rope_parameters", "rope_theta")
                  if getattr(tl, k, None) is not None}
        kw = {}
        for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                  "num_attention_heads", "num_key_value_heads", "head_dim",
                  "rms_norm_eps", "vocab_size"):
            if k in tl and tl[k] is not None:
                kw[k] = tl[k]
        rope = tl.get("rope_parameters") or {}
        theta = rope.get("rope_theta") if isinstance(rope, dict) else None
        if theta is None:
            theta = tl.get("rope_theta")
        if theta is not None:
            kw["rope_theta"] = float(theta)
        for k in ("block_size", "mask_token_id", "markov_rank", "markov_head_type",
                  "max_anchors", "draft_vocab_size", "enable_confidence_head",
                  "confidence_head_with_markov"):
            if raw.get(k) is not None:
                kw[k] = raw[k]
        aux = raw.get("aux_hidden_state_layer_ids")
        if aux is not None:
            kw["aux_hidden_state_layer_ids"] = tuple(int(x) for x in aux)
        cfg = cls(**kw)
        if cfg.draft_vocab_size != cfg.vocab_size:
            logger.warning("[dspark_draft] draft_vocab_size %d != vocab_size %d -- "
                           "token-map checkpoints are NOT supported by this module",
                           cfg.draft_vocab_size, cfg.vocab_size)
        return cfg


def parse_dspark_draft_config(source) -> DSparkDraftConfig:
    """Plan section 3.2 entry point (will be re-exported from speculative/dspark_utils.py
    in Phase 3+). No trust_remote_code, no speculators library."""
    return DSparkDraftConfig.from_source(source)


class _CfgNamespace:
    """Attribute view of DSparkDraftConfig for fork code that expects model.config.<attr>
    (e.g. hidden_size). architectures is included for ModelConfig-style consumers."""

    def __init__(self, cfg: DSparkDraftConfig):
        for f in fields(cfg):
            setattr(self, f.name, getattr(cfg, f.name))
        self.architectures = ["DSparkDraftModel"]
        self.model_type = "dspark"
        self.tie_word_embeddings = False
        self.dtype = "bfloat16"


# ---------------------------------------------------------------------------------------
# Functional blocks -- VERBATIM harness math (dspark_offline_gate.py)
# ---------------------------------------------------------------------------------------
def _rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    dt = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * w.float()).to(dt)


def build_rope_cache(max_pos: int, head_dim: int, theta: float,
                     device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32,
                                        device=device) / head_dim))
    t = torch.arange(max_pos, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv)                     # [P, head_dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)         # [P, head_dim] (neox rotate-half)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, pos: torch.Tensor, cos: torch.Tensor,
               sin: torch.Tensor) -> torch.Tensor:
    """x: [T, H, D]; pos: [T] absolute positions. Neox rotate-half (sglang get_rope
    default)."""
    dt = x.dtype
    x = x.float()
    c = cos[pos].unsqueeze(1)  # [T,1,D]
    s = sin[pos].unsqueeze(1)
    d2 = x.shape[-1] // 2
    rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    return (x * c + rot * s).to(dt)


# ---------------------------------------------------------------------------------------
# Modules (parameter containers; names == sglang merged conventions == loader targets)
# ---------------------------------------------------------------------------------------
class DSparkRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float, dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.variance_epsilon)


class DSparkMLP(nn.Module):
    def __init__(self, cfg: DSparkDraftConfig, dtype: Optional[torch.dtype]):
        super().__init__()
        self.intermediate_size = cfg.intermediate_size
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size,
                                      bias=False, dtype=dtype)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size,
                                   bias=False, dtype=dtype)

    def gate_weight(self) -> torch.Tensor:
        return self.gate_up_proj.weight[: self.intermediate_size]

    def up_weight(self) -> torch.Tensor:
        return self.gate_up_proj.weight[self.intermediate_size:]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # harness: F.linear(F.silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)
        return F.linear(F.silu(F.linear(x, self.gate_weight()))
                        * F.linear(x, self.up_weight()),
                        self.down_proj.weight)


class DSparkAttention(nn.Module):
    def __init__(self, cfg: DSparkDraftConfig, dtype: Optional[torch.dtype]):
        super().__init__()
        assert cfg.num_key_value_heads == cfg.num_attention_heads, (
            "DSpark draft math (harness parity) assumes MHA (kv heads == heads); "
            f"got {cfg.num_key_value_heads} != {cfg.num_attention_heads}")
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size,
                                  bias=False, dtype=dtype)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size,
                                bias=False, dtype=dtype)
        self.q_norm = DSparkRMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype)
        self.k_norm = DSparkRMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype)

    # Contiguous row slices of the merged weight == the checkpoint's separate tensors.
    def q_weight(self) -> torch.Tensor:
        return self.qkv_proj.weight[: self.q_size]

    def k_weight(self) -> torch.Tensor:
        return self.qkv_proj.weight[self.q_size: self.q_size + self.kv_size]

    def v_weight(self) -> torch.Tensor:
        return self.qkv_proj.weight[self.q_size + self.kv_size:]

    def kv_proj_only(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Upstream dflash.py naming: K/V projections only (ctx feature injection)."""
        return F.linear(x, self.k_weight()), F.linear(x, self.v_weight())


class DSparkDecoderLayer(nn.Module):
    def __init__(self, cfg: DSparkDraftConfig, dtype: Optional[torch.dtype]):
        super().__init__()
        self.eps = cfg.rms_norm_eps
        self.input_layernorm = DSparkRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype)
        self.post_attention_layernorm = DSparkRMSNorm(cfg.hidden_size, cfg.rms_norm_eps,
                                                      dtype)
        self.self_attn = DSparkAttention(cfg, dtype)
        self.mlp = DSparkMLP(cfg, dtype)

    def ctx_kv(self, ctx_hidden: torch.Tensor, positions: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """write_target_hidden_kv: kv_proj_only -> per-head k_norm -> rope at absolute
        positions; NO input_layernorm on ctx. Mirrors harness build_ctx_kv per layer."""
        a = self.self_attn
        k, v = a.kv_proj_only(ctx_hidden)
        k = k.view(-1, a.num_kv_heads, a.head_dim)
        v = v.view(-1, a.num_kv_heads, a.head_dim)
        k = _rms_norm(k, a.k_norm.weight, self.eps)
        k = apply_rope(k, positions, cos, sin)
        return k, v

    def block_step(self, h: torch.Tensor, block_pos: torch.Tensor,
                   ctx_k: torch.Tensor, ctx_v: torch.Tensor, ctx_len: int, ctx_lo: int,
                   cos: torch.Tensor, sin: torch.Tensor,
                   dtype: torch.dtype) -> torch.Tensor:
        """One pre-norm decoder layer over the block, ENCODER_ONLY attention over
        [ctx[ctx_lo:ctx_len] || block]. Mirrors harness block_forward's layer body."""
        a = self.self_attn
        x = _rms_norm(h, self.input_layernorm.weight, self.eps)
        q = F.linear(x, a.q_weight()).view(-1, a.num_heads, a.head_dim)
        k = F.linear(x, a.k_weight()).view(-1, a.num_kv_heads, a.head_dim)
        v = F.linear(x, a.v_weight()).view(-1, a.num_kv_heads, a.head_dim)
        q = _rms_norm(q, a.q_norm.weight, self.eps)      # per-head q/k norm BEFORE rope
        k = _rms_norm(k, a.k_norm.weight, self.eps)
        q = apply_rope(q, block_pos, cos, sin)
        k = apply_rope(k, block_pos, cos, sin)
        K = torch.cat([ctx_k[ctx_lo:ctx_len], k], dim=0)  # [ctx+B, H, D]
        V = torch.cat([ctx_v[ctx_lo:ctx_len], v], dim=0)
        scale = 1.0 / math.sqrt(a.head_dim)
        # full bidirectional attention (ENCODER_ONLY): no mask at all
        att = torch.einsum("qhd,khd->hqk", q.float(), K.float()) * scale
        att = att.softmax(dim=-1)
        o = torch.einsum("hqk,khd->qhd", att, V.float()).to(dtype)
        o = F.linear(o.reshape(-1, a.num_heads * a.head_dim), a.o_proj.weight)
        h = h + o
        x = _rms_norm(h, self.post_attention_layernorm.weight, self.eps)
        h = h + self.mlp(x)
        return h


class DSparkMarkovHead(nn.Module):
    """Vanilla markov head: W1 Embedding(V, rank); W2 Linear(rank -> V) (weight [V, rank]).
    Math runs in fp32 (harness cast=False semantics) via lazily cached fp32 copies."""

    def __init__(self, vocab: int, rank: int, dtype: Optional[torch.dtype]):
        super().__init__()
        self.rank = rank
        self.markov_w1 = nn.Embedding(vocab, rank, dtype=dtype)
        self.markov_w2 = nn.Linear(rank, vocab, bias=False, dtype=dtype)
        self._f32 = None

    def f32_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w1, w2 = self.markov_w1.weight, self.markov_w2.weight
        key = (w1.device, w1.data_ptr(), w1._version, w2.data_ptr(), w2._version)
        if self._f32 is None or self._f32[0] != key:
            self._f32 = (key, w1.detach().float(), w2.detach().float())
        return self._f32[1], self._f32[2]


class DSparkConfidenceHead(nn.Module):
    """AcceptRatePredictor: Linear(hidden [+ rank] -> 1) + sigmoid (fp32 math)."""

    def __init__(self, in_features: int, dtype: Optional[torch.dtype]):
        super().__init__()
        self.proj = nn.Linear(in_features, 1, bias=True, dtype=dtype)
        self._f32 = None

    def f32_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        w, b = self.proj.weight, self.proj.bias
        key = (w.device, w.data_ptr(), w._version, b.data_ptr(), b._version)
        if self._f32 is None or self._f32[0] != key:
            self._f32 = (key, w.detach().float(), b.detach().float())
        return self._f32[1], self._f32[2]


# ---------------------------------------------------------------------------------------
# The draft model
# ---------------------------------------------------------------------------------------
class DSparkDraftModel(nn.Module):
    """DSpark draft (5-layer Qwen3-style backbone + fc/hidden_norm projector + vanilla
    markov head + confidence head). See the module docstring for the design contract.

    Standalone API (harness DSparkOffline-compatible; the golden gate.py evaluate() can
    drive this object directly):
        project_target_hidden(aux_cat)                  -> ctx features [N, H]
        build_ctx_kv(ctx_hidden, positions)             -> [(k, v)] * num_layers
        block_forward(block_ids, block_pos, ctx_kv, ctx_len, ctx_lo=0) -> [G, H]
        base_logits(hidden) / compute_base_logits       -> fp32 [G, V]
        markov_bias(prev_tokens)                        -> fp32 [n, V]
        run_markov_block(base_logits, anchor_token)     -> List[int] (all G rows)
        confidence(hidden_rows, prev_tokens)            -> sigmoid probs or None
      plus harness-compat attributes: H, mask_id, device, dtype, m_w1, conf_w,
      conf_with_markov, cfg.
    """

    def __init__(self, config=None, quant_config=None, prefix: str = "",
                 draft_model_idx: Optional[int] = None,
                 torch_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.cfg = DSparkDraftConfig.from_source(config)
        # model.config must be attribute-style for generic fork consumers.
        if config is not None and not isinstance(config, (dict, str, os.PathLike,
                                                          DSparkDraftConfig)):
            self.config = config
        else:
            self.config = _CfgNamespace(self.cfg)
        if quant_config is not None:
            logger.warning("[dspark_draft] quant_config %r ignored -- the DSpark draft "
                           "is bf16-only", type(quant_config).__name__)
        self.quant_config = None
        self.draft_model_idx = draft_model_idx
        cfg, dt = self.cfg, torch_dtype

        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, dtype=dt)
        self.layers = nn.ModuleList(
            [DSparkDecoderLayer(cfg, dt) for _ in range(cfg.num_hidden_layers)])
        self.norm = DSparkRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dt)
        # projector: ctx = hidden_norm(fc(concat aux))  [fc FIRST, then RMSNorm]
        self.fc = nn.Linear(cfg.aux_concat_size, cfg.hidden_size, bias=False, dtype=dt)
        self.hidden_norm = DSparkRMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dt)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False, dtype=dt)
        if cfg.markov_head_type == "vanilla" and cfg.markov_rank > 0:
            self.markov_head = DSparkMarkovHead(cfg.vocab_size, cfg.markov_rank, dt)
        else:
            self.markov_head = None
        if cfg.enable_confidence_head:
            in_f = cfg.hidden_size + (cfg.markov_rank
                                      if cfg.confidence_head_with_markov else 0)
            self.confidence_head = DSparkConfidenceHead(in_f, dt)
        else:
            self.confidence_head = None

        # Serving shared-embedding mode (plan section 3.6): default = load the checkpoint
        # copies (Phase-2 standalone needs them); KT_DSPARK_OWN_EMBED=0 or a Phase-5
        # worker setting this False switches to skip-and-share (set_embed_and_head).
        env = os.environ.get("KT_DSPARK_OWN_EMBED")
        self.load_embed_and_head = True if env is None else env not in ("0", "false")
        self.sts_temperature: Optional[torch.Tensor] = None   # not in this checkpoint
        self._rope_cached = None   # (device, cos, sin)

    # --- harness-compat attribute surface (gate.py evaluate() duck-typing) -------------
    @property
    def H(self) -> int:
        return self.cfg.hidden_size

    @property
    def mask_id(self) -> int:
        return self.cfg.mask_token_id

    @property
    def vocab(self) -> int:
        return self.cfg.vocab_size

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    @property
    def has_markov(self) -> bool:
        return self.markov_head is not None

    @property
    def m_w1(self) -> Optional[torch.Tensor]:
        return None if self.markov_head is None else self.markov_head.f32_weights()[0]

    @property
    def conf_w(self) -> Optional[torch.Tensor]:
        return (None if self.confidence_head is None
                else self.confidence_head.f32_weights()[0])

    @property
    def conf_with_markov(self) -> bool:
        # shape-derived like the harness (not just the config flag)
        if self.confidence_head is None:
            return False
        return (self.confidence_head.proj.weight.shape[-1]
                == self.cfg.hidden_size + self.cfg.markov_rank)

    # --- rope cache ---------------------------------------------------------------------
    def _rope_cache(self, device) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cached is None or self._rope_cached[0] != device:
            cos, sin = build_rope_cache(self.cfg.max_rope_positions, self.cfg.head_dim,
                                        self.cfg.rope_theta, device)
            self._rope_cached = (device, cos, sin)
        return self._rope_cached[1], self._rope_cached[2]

    # --- drafting math (harness-verbatim) -----------------------------------------------
    def project_target_hidden(self, aux_cat: torch.Tensor) -> torch.Tensor:
        assert aux_cat.shape[-1] == self.cfg.aux_concat_size, (
            f"aux concat dim {aux_cat.shape[-1]} != {self.cfg.aux_concat_size}")
        x = F.linear(aux_cat.to(self.dtype), self.fc.weight)
        return _rms_norm(x, self.hidden_norm.weight, self.cfg.rms_norm_eps)

    def build_ctx_kv(self, ctx_hidden: torch.Tensor,
                     positions: torch.Tensor) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        cos, sin = self._rope_cache(ctx_hidden.device)
        return [lay.ctx_kv(ctx_hidden, positions, cos, sin) for lay in self.layers]

    def block_forward(self, block_ids: torch.Tensor, block_pos: torch.Tensor,
                      ctx_kv: List[Tuple[torch.Tensor, torch.Tensor]], ctx_len: int,
                      ctx_lo: int = 0) -> torch.Tensor:
        h = self.embed_tokens.weight[block_ids]        # embed_tokens(block_ids)
        cos, sin = self._rope_cache(h.device)
        for li, lay in enumerate(self.layers):
            ck, cv = ctx_kv[li]
            h = lay.block_step(h, block_pos, ck, cv, ctx_len, ctx_lo, cos, sin,
                               self.dtype)
        return _rms_norm(h, self.norm.weight, self.cfg.rms_norm_eps)

    def compute_base_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.lm_head.weight
        return (hidden.to(w.dtype) @ w.T).float()

    base_logits = compute_base_logits                   # harness method name

    def markov_bias(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        assert self.markov_head is not None, "markov head absent"
        w1, w2 = self.markov_head.f32_weights()
        return F.linear(w1[prev_tokens], w2)            # W2(W1[prev]), fp32

    def run_markov_block(self, base_logits: torch.Tensor, anchor_token) -> List[int]:
        """Greedy semi-autoregressive chain over ALL rows of base_logits, prev seeded
        with the anchor token (upstream run_markov_block). Row selection semantics
        (infill: proposals = rows 1..G-1 for tokens t+1..t+G-1) belong to the caller."""
        if self.markov_head is None:
            return base_logits.argmax(-1).tolist()
        if torch.is_tensor(anchor_token):
            prev = anchor_token.reshape(1).to(device=base_logits.device,
                                              dtype=torch.long)
        else:
            prev = torch.tensor([int(anchor_token)], dtype=torch.long,
                                device=base_logits.device)
        out: List[int] = []
        for r in range(base_logits.shape[0]):
            step_logits = base_logits[r].unsqueeze(0) + self.markov_bias(prev)
            nxt = step_logits.argmax(-1)
            out.append(int(nxt))
            prev = nxt
        return out

    def confidence(self, hidden_rows: torch.Tensor,
                   prev_tokens: torch.Tensor) -> Optional[torch.Tensor]:
        if self.confidence_head is None:
            return None
        w, b = self.confidence_head.f32_weights()
        feats = hidden_rows.float()
        if self.conf_with_markov:
            if self.markov_head is None:
                return None
            w1, _ = self.markov_head.f32_weights()
            feats = torch.cat([feats, w1[prev_tokens]], dim=-1)
        raw = F.linear(feats, w, b).squeeze(-1)
        sts = self.sts_temperature
        if sts is not None and sts.numel() in (feats.shape[0], 1):
            raw = raw / sts
        return torch.sigmoid(raw)

    # --- serving hooks -------------------------------------------------------------------
    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "DSparkDraftModel serving forward (ForwardBatch/RadixAttention) is Phase 3+ "
            "work (plan section 3.4/3.6). Phase 2 drives the standalone API: "
            "project_target_hidden / build_ctx_kv / block_forward / base_logits / "
            "run_markov_block / confidence.")

    def get_embed_and_head(self):
        return self.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed: torch.Tensor, head: torch.Tensor):
        """Share the target's embed/lm_head (fork qwen3_5_mtp.py convention)."""
        del self.embed_tokens.weight
        del self.lm_head.weight
        self.embed_tokens.weight = nn.Parameter(embed, requires_grad=False)
        self.lm_head.weight = nn.Parameter(head, requires_grad=False)

    # --- weight loading (fork qwen3.py contract) ------------------------------------------
    def _strip_prefix(self, name: str) -> str:
        changed = True
        while changed:
            changed = False
            for p in DSPARK_STRIP_PREFIXES:
                if name.startswith(p):
                    name = name[len(p):]
                    changed = True
        return name

    @staticmethod
    def _shard_bounds(param_name: str, shard_id, attn: "DSparkAttention",
                      inter: int) -> Tuple[int, int]:
        if shard_id == "q":
            return 0, attn.q_size
        if shard_id == "k":
            return attn.q_size, attn.q_size + attn.kv_size
        if shard_id == "v":
            return attn.q_size + attn.kv_size, attn.q_size + 2 * attn.kv_size
        if shard_id == 0:
            return 0, inter
        if shard_id == 1:
            return inter, 2 * inter
        raise ValueError(f"unknown shard id {shard_id!r} for {param_name}")

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        cfg = self.cfg
        params_dict = dict(self.named_parameters())
        loaded: Dict[str, object] = {}          # name -> True | set(shards)
        unmatched: List[str] = []
        attn0 = self.layers[0].self_attn

        for raw_name, loaded_weight in weights:
            name = self._strip_prefix(raw_name)
            if "rotary_emb." in name:            # cached rope tensors in some exports
                continue
            if "sts_temperature" in name:        # runtime STS calibration, if shipped
                self.sts_temperature = loaded_weight.detach().float().to(self.device)
                logger.info("[dspark_draft] loaded sts_temperature %s",
                            tuple(loaded_weight.shape))
                continue
            if name in ("embed_tokens.weight", "lm_head.weight") \
                    and not self.load_embed_and_head:
                loaded.setdefault(name, "skipped-shared")
                continue
            # orientation auto-fixes (harness behavior)
            if name == "fc.weight" and tuple(loaded_weight.shape) == (
                    cfg.aux_concat_size, cfg.hidden_size):
                logger.warning("[dspark_draft] fc.weight stored transposed %s; fixing",
                               tuple(loaded_weight.shape))
                loaded_weight = loaded_weight.T.contiguous()
            if name == "markov_head.markov_w2.weight" and tuple(loaded_weight.shape) == (
                    cfg.markov_rank, cfg.vocab_size) \
                    and cfg.markov_rank != cfg.vocab_size:
                logger.warning("[dspark_draft] markov_w2 stored [rank, vocab]; fixing")
                loaded_weight = loaded_weight.T.contiguous()

            matched_stacked = False
            for param_name, weight_name, shard_id in _STACKED_PARAMS_MAPPING:
                if weight_name not in name:
                    continue
                tgt = name.replace(weight_name, param_name)
                if tgt.endswith(".bias") and tgt not in params_dict:
                    matched_stacked = True       # GPTQ-style extra bias: skip
                    break
                if tgt not in params_dict:
                    continue
                param = params_dict[tgt]
                lo, hi = self._shard_bounds(tgt, shard_id, attn0,
                                            cfg.intermediate_size)
                chunk = param.data[lo:hi]
                if tuple(chunk.shape) != tuple(loaded_weight.shape):
                    raise ValueError(
                        f"[dspark_draft] shard shape mismatch for {raw_name} -> {tgt}"
                        f"[{shard_id}]: {tuple(loaded_weight.shape)} vs "
                        f"{tuple(chunk.shape)}")
                chunk.copy_(loaded_weight)
                loaded.setdefault(tgt, set()).add(shard_id)
                matched_stacked = True
                break
            if matched_stacked:
                continue

            if name in params_dict:
                param = params_dict[name]
                if tuple(param.shape) != tuple(loaded_weight.shape):
                    raise ValueError(
                        f"[dspark_draft] shape mismatch for {raw_name}: "
                        f"{tuple(loaded_weight.shape)} vs {tuple(param.shape)}")
                param.data.copy_(loaded_weight)
                loaded[name] = True
            else:
                unmatched.append(raw_name)

        # ---- completeness ------------------------------------------------------------
        def _shards_needed(pname: str):
            if pname.endswith("qkv_proj.weight"):
                return {"q", "k", "v"}
            if pname.endswith("gate_up_proj.weight"):
                return {0, 1}
            return None

        missing: List[str] = []
        for pname in params_dict:
            got = loaded.get(pname)
            need = _shards_needed(pname)
            if need is not None:
                if not isinstance(got, set) or got != need:
                    missing.append(f"{pname} (shards {sorted(map(str, need - (got or set())))})")
            elif got is None:
                missing.append(pname)

        optional_missing = [m for m in missing
                            if m.startswith(("markov_head.", "confidence_head."))]
        hard_missing = [m for m in missing if m not in optional_missing]
        # optional heads: drop cleanly ONLY if nothing of the head was loaded at all
        for head_name in ("markov_head", "confidence_head"):
            head_missing = [m for m in optional_missing if m.startswith(head_name + ".")]
            if not head_missing:
                continue
            head_loaded = [n for n in loaded
                           if n.startswith(head_name + ".") and loaded[n]]
            if head_loaded:
                hard_missing.extend(head_missing)   # partial head = corrupt checkpoint
            else:
                setattr(self, head_name, None)
                logger.warning("[dspark_draft] %s weights absent -- head disabled "
                               "(DFlash-compatible mode)", head_name)
        if hard_missing:
            raise RuntimeError(f"[dspark_draft] missing checkpoint tensors for: "
                               f"{sorted(hard_missing)}")
        if unmatched:
            logger.warning("[dspark_draft] %d unmatched checkpoint keys (ignored): %s%s",
                           len(unmatched), unmatched[:8],
                           " ..." if len(unmatched) > 8 else "")
        n_loaded = sum(1 for v in loaded.values() if v != "skipped-shared")
        logger.info("[dspark_draft] load_weights done: %d params loaded, %d unmatched, "
                    "embed/head=%s", n_loaded, len(unmatched),
                    "own" if self.load_embed_and_head else "shared")


# ---------------------------------------------------------------------------------------
# Checkpoint-side key inventory (header validation without loading tensors)
# ---------------------------------------------------------------------------------------
def expected_checkpoint_keys(cfg: DSparkDraftConfig,
                             include_embed_head: bool = True) -> Dict[str, Tuple[int, ...]]:
    """The exact tensor-name -> shape inventory this loader consumes (checkpoint-side
    names, i.e. SEPARATE q/k/v + gate/up). Verified == the live safetensors header
    (64 tensors) on 2026-07-17."""
    H, I = cfg.hidden_size, cfg.intermediate_size
    A = cfg.num_attention_heads * cfg.head_dim
    V, R = cfg.vocab_size, cfg.markov_rank
    out: Dict[str, Tuple[int, ...]] = {}
    if include_embed_head:
        out["embed_tokens.weight"] = (V, H)
        out["lm_head.weight"] = (V, H)
    out["fc.weight"] = (H, cfg.aux_concat_size)
    out["hidden_norm.weight"] = (H,)
    out["norm.weight"] = (H,)
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        out[p + "input_layernorm.weight"] = (H,)
        out[p + "post_attention_layernorm.weight"] = (H,)
        out[p + "self_attn.q_proj.weight"] = (A, H)
        out[p + "self_attn.k_proj.weight"] = (A, H)
        out[p + "self_attn.v_proj.weight"] = (A, H)
        out[p + "self_attn.o_proj.weight"] = (H, A)
        out[p + "self_attn.q_norm.weight"] = (cfg.head_dim,)
        out[p + "self_attn.k_norm.weight"] = (cfg.head_dim,)
        out[p + "mlp.gate_proj.weight"] = (I, H)
        out[p + "mlp.up_proj.weight"] = (I, H)
        out[p + "mlp.down_proj.weight"] = (H, I)
    if cfg.markov_head_type == "vanilla" and R > 0:
        out["markov_head.markov_w1.weight"] = (V, R)
        out["markov_head.markov_w2.weight"] = (V, R)   # nn.Linear(rank->V) layout
    if cfg.enable_confidence_head:
        in_f = H + (R if cfg.confidence_head_with_markov else 0)
        out["confidence_head.proj.weight"] = (1, in_f)
        out["confidence_head.proj.bias"] = (1,)
    return out


def synthetic_state_dict(cfg: DSparkDraftConfig, seed: int = 0,
                         scale: float = 0.02) -> Dict[str, torch.Tensor]:
    """Random checkpoint-shaped state dict (fp32) for selftests. Norm weights = ones."""
    g = torch.Generator().manual_seed(seed)
    sd: Dict[str, torch.Tensor] = {}
    for name, shape in expected_checkpoint_keys(cfg, include_embed_head=True).items():
        if name.endswith(("layernorm.weight", "norm.weight")) or name.endswith(".bias"):
            sd[name] = torch.zeros(shape) if name.endswith(".bias") else torch.ones(shape)
        else:
            sd[name] = torch.randn(shape, generator=g) * scale
    return sd


EntryClass = [DSparkDraftModel]


if __name__ == "__main__":   # tiny CPU smoke (no checkpoint): shapes + heads + loader
    logging.basicConfig(level=logging.INFO)
    tiny = DSparkDraftConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=5,
                             num_attention_heads=4, num_key_value_heads=4, head_dim=16,
                             vocab_size=64, draft_vocab_size=64, mask_token_id=63,
                             markov_rank=8, aux_hidden_state_layer_ids=(0, 1, 2, 3, 4),
                             max_rope_positions=4096)
    m = DSparkDraftModel(tiny, torch_dtype=torch.float32)
    m.load_weights(synthetic_state_dict(tiny).items())
    N, G = 24, tiny.block_size
    aux = torch.randn(N, tiny.aux_concat_size)
    ctx = m.project_target_hidden(aux)
    kv = m.build_ctx_kv(ctx, torch.arange(N))
    t = 10
    ids = torch.full((G,), tiny.mask_token_id, dtype=torch.long)
    ids[0] = 7
    hid = m.block_forward(ids, t + torch.arange(G), kv, ctx_len=t)
    logits = m.base_logits(hid)
    props = m.run_markov_block(logits, 7)
    conf = m.confidence(hid, torch.tensor([7] + props[:-1]))
    assert hid.shape == (G, 64) and logits.shape == (G, 64) and len(props) == G
    assert conf is not None and conf.shape == (G,)
    print("dspark_draft __main__ smoke: OK",
          {"hidden": tuple(hid.shape), "logits": tuple(logits.shape),
           "props": props[:4], "conf0": float(conf[0])})
