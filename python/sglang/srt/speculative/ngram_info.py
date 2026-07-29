from __future__ import annotations

import copy
import logging
from typing import Optional, Tuple

import torch
import triton

from sglang.srt.constrained.base_grammar_backend import BaseGrammarObject
from sglang.srt.server_args import get_global_server_args

logger = logging.getLogger(__name__)

from dataclasses import dataclass
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode

import torch.nn.functional as F

from sglang.srt.environ import envs
from sglang.srt.layers.attention.utils import create_flashinfer_kv_indices_triton
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import apply_custom_logit_processor
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.common import (
    alloc_paged_token_slots_extend,
    alloc_token_slots,
    get_last_loc,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.speculative.spec_utils import (
    TREE_SPEC_KERNEL_AVAILABLE,
    assign_req_to_token_pool,
    get_src_tgt_cache_loc,
    get_target_cache_loc,
)
from sglang.srt.utils import is_cuda, is_hip, next_power_of_2

# === KT R9 trace (2026-07-12): per-step JSONL, env-gated, buffered ===
import os as _tros, json as _trjs

# KT-fix 2026-07-12 (MASKFIX-D): worker-process-lifetime committed-token streams, keyed by
# req.rid — req OBJECTS are copied per overlap cycle and cannot carry state across cycles.
_NGRAM_STREAMS = {}

_TR_ON = _tros.environ.get("KT_NGRAM_TRACE", "0") == "1"
_TR_VERBOSE = _tros.environ.get("KT_NGRAM_VERBOSE", "0") == "1"
_TR_BUF = []
_TR_N = [0]
def _tr(rec):
    if not _TR_ON:
        return
    try:
        _TR_N[0] += 1
        rec["n"] = _TR_N[0]
        rec["pid"] = _tros.getpid()
        _TR_BUF.append(_trjs.dumps(rec, separators=(",", ":")))
        if len(_TR_BUF) >= 16:
            with open("/tmp/ngram_trace.jsonl", "a") as _f:
                _f.write("\n".join(_TR_BUF) + "\n")
            _TR_BUF.clear()
    except Exception:
        pass


if is_cuda():
    from sgl_kernel import (
        top_k_renorm_prob,
        top_p_renorm_prob,
        tree_speculative_sampling_target_only,
        verify_tree_greedy,
    )
elif is_hip():
    from sgl_kernel import verify_tree_greedy


@dataclass
class NgramVerifyInput(SpecInput):
    def __init__(
        self,
        draft_token: torch.Tensor,
        tree_mask: torch.Tensor,
        positions: torch.Tensor,
        retrive_index: torch.Tensor,
        retrive_next_token: torch.Tensor,
        retrive_next_sibling: torch.Tensor,
        draft_token_num: int,
        grammar: BaseGrammarObject = None,
    ):
        super().__init__(SpecInputType.NGRAM_VERIFY)
        self.draft_token = draft_token
        self.custom_mask = tree_mask
        self.positions = positions
        self.retrive_index = retrive_index
        self.retrive_next_token = retrive_next_token
        self.retrive_next_sibling = retrive_next_sibling
        self.draft_token_num = draft_token_num
        self.device = self.custom_mask.device
        self.grammar = grammar

    def get_spec_adjust_token_coefficient(self) -> Tuple[int, int]:
        return self.draft_token_num, self.draft_token_num

    def prepare_for_verify(self, batch: ScheduleBatch, page_size: int):
        if batch.forward_mode.is_idle():
            return

        batch.input_ids = self.draft_token

        if page_size == 1:
            batch.out_cache_loc = alloc_token_slots(
                batch.tree_cache,
                len(batch.input_ids),
            )
            end_offset = batch.seq_lens + self.draft_token_num
        else:
            # TODO(lsyin): add prefix lens cpu here to support page size > 1
            prefix_lens = batch.seq_lens
            prefix_lens_cpu = batch.seq_lens_cpu
            end_offset = prefix_lens + self.draft_token_num
            end_offset_cpu = prefix_lens_cpu + self.draft_token_num
            last_loc = get_last_loc(
                batch.req_to_token_pool.req_to_token,
                batch.req_pool_indices,
                prefix_lens,
            )
            batch.out_cache_loc = alloc_paged_token_slots_extend(
                batch.tree_cache,
                prefix_lens,
                prefix_lens_cpu,
                end_offset,
                end_offset_cpu,
                last_loc,
                len(batch.input_ids),
            )
            self.last_loc = last_loc

        bs = len(batch.reqs)
        assign_req_to_token_pool[(bs,)](
            batch.req_pool_indices,
            batch.req_to_token_pool.req_to_token,
            batch.seq_lens,
            end_offset,
            batch.out_cache_loc,
            batch.req_to_token_pool.req_to_token.shape[1],
            triton.next_power_of_2(bs),
        )

    def generate_attn_arg_prefill(
        self,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        req_to_token: torch.Tensor,
    ):
        bs = len(req_pool_indices)

        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device)

        paged_kernel_lens = paged_kernel_lens + self.draft_token_num
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        self.qo_indptr = (
            torch.arange(0, bs + 1, dtype=torch.int32, device=self.device)
            * self.draft_token_num
        )

        kv_indices = torch.empty(
            cum_kv_seq_len[-1], dtype=torch.int32, device=self.device
        )

        create_flashinfer_kv_indices_triton[(bs,)](
            req_to_token,
            req_pool_indices,
            paged_kernel_lens,
            cum_kv_seq_len,
            None,
            kv_indices,
            req_to_token.size(1),
        )
        return kv_indices, cum_kv_seq_len, self.qo_indptr, self.custom_mask

    def _fill_requests(
        self,
        batch: ScheduleBatch,
        logits_output: torch.Tensor,
    ):
        accept_index_cpu = self.accepted_indices.tolist()
        predict_cpu = self.predict.tolist()
        has_finished = False

        # Iterate every accepted token and check if req has finished after append the token
        # should be checked BEFORE free kv cache slots
        for i, (req, accept_index_row) in enumerate(zip(batch.reqs, accept_index_cpu)):
            for j, idx in enumerate(accept_index_row):
                if idx == -1:
                    break
                id = predict_cpu[idx]
                req.output_ids.append(id)
                req.check_finished()
                if req.finished():
                    has_finished = True
                    # set all tokens after finished token to -1 and break
                    self.accepted_indices[i, j + 1 :] = -1
                    break
                else:
                    if req.grammar is not None:
                        try:
                            req.grammar.accept_token(id)
                        except ValueError as e:
                            logger.info(
                                f"{i=}, {req=}\n"
                                f"{self.accepted_indices=}\n"
                                f"{self.predict=}\n"
                            )
                            raise e
            req.spec_verify_ct += 1
            accepted_draft_tokens = sum(1 for idx in accept_index_row if idx != -1) - 1
            req.spec_accepted_tokens += accepted_draft_tokens
            req.update_spec_acceptance_histogram(accepted_draft_tokens)

        if has_finished:
            self.accept_length = (self.accepted_indices != -1).sum(dim=1) - 1
        self.accepted_indices = self.accepted_indices[self.accepted_indices != -1]

        logits_output.next_token_logits = logits_output.next_token_logits[
            self.accepted_indices
        ]
        if logits_output.hidden_states:
            logits_output.hidden_states = logits_output.hidden_states[
                self.accepted_indices
            ]
        self.verified_id = self.predict[self.accepted_indices]

    def _free_cache(
        self, batch: ScheduleBatch, page_size: int, accept_length_cpu: torch.Tensor
    ):
        bs = len(batch.reqs)
        # Free the KV cache for unaccepted tokens
        if page_size == 1:
            # TODO: boolean array index leads to a device sync. Remove it.
            evict_mask = torch.full_like(self.draft_token, True, dtype=torch.bool)
            evict_mask[self.accepted_indices] = False
            batch.token_to_kv_pool_allocator.free(batch.out_cache_loc[evict_mask])
            batch.out_cache_loc = batch.out_cache_loc[self.accepted_indices]
        else:
            # Shift the accepted tokens to the beginning.
            # Only evict the last part
            src_cache_loc, tgt_cache_loc, to_free_num_slots = get_src_tgt_cache_loc(
                batch.seq_lens,
                batch.out_cache_loc,
                self.accepted_indices,
                self.accept_length,
                self.draft_token_num,
                page_size,
            )
            _tr({"t": "fc",
                 "ai_ndim": int(self.accepted_indices.dim()),
                 "ai_shape": list(self.accepted_indices.shape),
                 "neg1": int((self.accepted_indices == -1).sum().item()),
                 "src_n": int(src_cache_loc.numel()),
                 "tgt_n": int(tgt_cache_loc.numel()),
                 "acc_sum": int((self.accept_length + 1).sum().item()),
                 "ocl_n": int(batch.out_cache_loc.numel())})
            to_free_slots = torch.empty(
                (to_free_num_slots.sum().item(),),
                dtype=torch.int64,
                device=to_free_num_slots.device,
            )

            # out_cache_loc: [0  1  2,  3  4  5,  6  7  8]
            # accept_index:  [0 -1  2,  3  4 -1,  6 -1 -1]
            # tgt_cache_loc: [0  1   ,  3  4   ,  6      ]
            # to_free_slots: [      2,        5,     7  8]
            # to_free_slots also needs to be page-aligned without the first partial page
            #
            # split each row of out_cache_loc into two parts.
            # 1. the first part goes to tgt_cache_loc. length = accept_length[i] + 1
            # 2. the second part goes to to_free_slots.
            get_target_cache_loc[(bs,)](
                tgt_cache_loc,
                to_free_slots,
                self.accept_length,
                to_free_num_slots,
                batch.out_cache_loc,
                self.draft_token_num,
                next_power_of_2(self.draft_token_num),
                next_power_of_2(bs),
            )

            # Free the kv cache
            batch.token_to_kv_pool_allocator.free(to_free_slots)

            # Copy the kv cache
            batch.token_to_kv_pool_allocator.get_kvcache().move_kv_cache(
                tgt_cache_loc, src_cache_loc
            )
            batch.out_cache_loc = tgt_cache_loc

        accept_length_list = accept_length_cpu.tolist()
        for i, req in enumerate(batch.reqs):
            req.kv_committed_len += accept_length_list[i] + 1
            req.kv_allocated_len = req.kv_committed_len

        assign_req_to_token_pool[(bs,)](
            batch.req_pool_indices,
            batch.req_to_token_pool.req_to_token,
            batch.seq_lens,
            batch.seq_lens + self.accept_length + 1,
            batch.out_cache_loc,
            batch.req_to_token_pool.req_to_token.shape[1],
            triton.next_power_of_2(bs),
        )

    def _greedy_verify(
        self,
        batch: ScheduleBatch,
        logits_output: LogitsProcessorOutput,
    ):
        bs = len(batch.reqs)
        target_predict = torch.argmax(logits_output.next_token_logits, dim=-1)
        target_predict = target_predict.reshape(bs, self.draft_token_num)

        candidates = self.draft_token.reshape(bs, self.draft_token_num)
        predict_shape = list(logits_output.next_token_logits.shape)[:-1]
        predict_shape[-1] += 1
        self.predict = torch.empty(predict_shape, dtype=torch.int32, device=self.device)
        self.accepted_indices = torch.full(
            (bs, self.draft_token_num), -1, dtype=torch.int32, device=self.device
        )
        self.accept_length = torch.empty((bs,), dtype=torch.int32, device=self.device)

        verify_tree_greedy(
            predicts=self.predict,  # mutable
            accept_index=self.accepted_indices,  # mutable
            accept_token_num=self.accept_length,  # mutable
            candidates=candidates,
            retrive_index=self.retrive_index,
            retrive_next_token=self.retrive_next_token,
            retrive_next_sibling=self.retrive_next_sibling,
            target_predict=target_predict,
        )

    def _sampling_verify(
        self,
        batch: ScheduleBatch,
        logits_output: LogitsProcessorOutput,
        sampling_info: SamplingBatchInfo,
    ):
        bs = len(batch.reqs)
        candidates = self.draft_token.reshape(bs, self.draft_token_num)
        predict_shape = list(logits_output.next_token_logits.shape)[:-1]
        predict_shape[-1] += 1
        self.predict = torch.empty(predict_shape, dtype=torch.int32, device=self.device)
        self.accepted_indices = torch.full(
            (bs, self.draft_token_num), -1, dtype=torch.int32, device=self.device
        )
        self.accept_length = torch.empty((bs,), dtype=torch.int32, device=self.device)
        # apply temperature and get target probs
        expanded_temperature = torch.repeat_interleave(
            sampling_info.temperatures, self.draft_token_num, dim=0
        )  # (bs * draft_token_num, 1)

        target_probs = F.softmax(
            logits_output.next_token_logits / expanded_temperature, dim=-1
        )  # (bs * draft_token_num, vocab_size)

        # NOTE: The test shows that top_p_renorm_prob and top_k_renorm_prob are the key factors
        # contributing to the poor performance of _sampling_verify.
        target_probs = top_k_renorm_prob(
            target_probs,
            torch.repeat_interleave(sampling_info.top_ks, self.draft_token_num, dim=0),
        )  # (bs * draft_token_num, vocab_size)

        if sampling_info.need_top_p_sampling:
            # logger.info("Using top-p sampling in speculative decoding verification.")
            target_probs = top_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.top_ps, self.draft_token_num, dim=0
                ),
            )

        target_probs = target_probs.reshape(bs, self.draft_token_num, -1)
        draft_probs = torch.zeros(
            target_probs.shape, dtype=torch.float32, device=self.device
        )

        # coins for rejection sampling
        coins = torch.rand_like(candidates, dtype=torch.float32, device=self.device)
        # coins for final sampling
        coins_for_final_sampling = torch.rand(
            (bs,), dtype=torch.float32, device=self.device
        )
        tree_speculative_sampling_target_only(
            predicts=self.predict,  # mutable
            accept_index=self.accepted_indices,  # mutable
            accept_token_num=self.accept_length,  # mutable
            candidates=candidates.to(torch.int64),
            retrive_index=self.retrive_index.to(torch.int64),
            retrive_next_token=self.retrive_next_token.to(torch.int64),
            retrive_next_sibling=self.retrive_next_sibling.to(torch.int64),
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=get_global_server_args().speculative_accept_threshold_single,
            threshold_acc=get_global_server_args().speculative_accept_threshold_acc,
            deterministic=True,
        )

    def verify(
        self,
        batch: ScheduleBatch,
        logits_output: LogitsProcessorOutput,
        page_size: int,
        vocab_mask: Optional[torch.Tensor] = None,  # For grammar
    ) -> torch.Tensor:
        bs = self.retrive_index.shape[0]
        sampling_info = batch.sampling_info

        if bs != len(sampling_info):
            sampling_info = copy.deepcopy(sampling_info)
            # NOTE: retrive_index are the indices of the requests that are kept.
            sampling_info.filter_batch(self.retrive_index.tolist(), self.retrive_index)

        # Apply the custom logit processors if registered in the sampling info.
        if sampling_info.has_custom_logit_processor:
            apply_custom_logit_processor(
                logits_output.next_token_logits,
                sampling_info,
                num_tokens_in_batch=self.draft_token_num,
            )

        # Apply penalty
        if sampling_info.penalizer_orchestrator.is_required:
            # This is a relaxed version of penalties for speculative decoding.
            linear_penalty = torch.zeros(
                (bs, logits_output.next_token_logits.shape[1]),
                dtype=torch.float32,
                device=self.device,
            )
            sampling_info.apply_logits_bias(linear_penalty)
            logits_output.next_token_logits.add_(
                torch.repeat_interleave(linear_penalty, self.draft_token_num, dim=0)
            )

        # Apply grammar mask
        if vocab_mask is not None:
            assert self.grammar is not None
            self.grammar.apply_vocab_mask(
                logits=logits_output.next_token_logits, vocab_mask=vocab_mask
            )

        # Sample tokens. Force greedy sampling on AMD
        is_all_greedy = (
            sampling_info.is_all_greedy or envs.SGLANG_NGRAM_FORCE_GREEDY_VERIFY.get()
        )
        if (not is_all_greedy) and (not TREE_SPEC_KERNEL_AVAILABLE):
            logger.warning(
                "Tree speculative sampling kernel unavailable (likely AMD/HIP build). "
                "Falling back to greedy verification."
            )

        if is_all_greedy or not TREE_SPEC_KERNEL_AVAILABLE:
            self._greedy_verify(batch, logits_output)
        else:
            # NOTE: Compared with greedy_verify, the performance of _sampling_verify is relatively poor.
            self._sampling_verify(batch, logits_output, sampling_info)

        self._fill_requests(batch, logits_output)

        accept_length_cpu = self.accept_length.cpu()
        num_accepted_tokens = accept_length_cpu.sum().item()

        self._free_cache(batch, page_size, accept_length_cpu)

        batch.seq_lens.add_(self.accept_length + 1)
        batch.seq_lens_cpu.add_(accept_length_cpu + 1)

        return logits_output, self.verified_id, num_accepted_tokens

    # ===== KT fork patch (NGRAM V2 port) — overlap (spec-v2) path =====
    # These methods mirror EagleVerifyInput.prepare_for_v2_verify (eagle_info_v2.py) and the
    # EAGLE V2 verify flow. Under the overlap scheduler, forward_batch_generation receives a
    # ModelWorkerBatch (no tree_cache/req_to_token_pool), so the V1 prepare_for_verify (which
    # allocates KV via batch.tree_cache) cannot run. Instead:
    #   - ScheduleBatch.prepare_for_decode (is_spec_v2 NGRAM branch) over-allocated
    #     draft_token_num KV slots per req into req_to_token BEFORE the ModelWorkerBatch was
    #     created.
    #   - prepare_for_v2_verify reads those slots out of req_to_token via
    #     assign_extend_cache_locs_func (pure Triton, no tree_cache) and builds a fresh
    #     ForwardBatch for the target verify forward.
    #   - verify_overlap runs the NGRAM sampling (_greedy/_sampling_verify) and builds the
    #     overlap result contract (strided CPU next_token_ids + accept_lens + next_draft_input)
    #     WITHOUT _fill_requests or _free_cache (the overlap resolver does output_ids.extend +
    #     kv_committed_len; the over-allocation model replaces eager KV free).
    # capture_hidden_mode stays NULL for NGRAM (no draft model needs hidden states); EAGLE V2
    # sets FULL because its draft consumes them. Don't set FULL here.

    def prepare_for_v2_verify(
        self,
        req_to_token_pool,
        batch,
        target_worker,
    ):
        """V2 verify KV-loc assignment + ForwardBatch build. Mirrors
        EagleVerifyInput.prepare_for_v2_verify (eagle_info_v2.py:214).

        Runs on a ModelWorkerBatch. Uses assign_extend_cache_locs_func to read the already-
        over-allocated verify slots out of req_to_token (allocated by
        ScheduleBatch._ngram_prepare_decode_over_alloc). Does NOT touch tree_cache.
        """
        from sglang.srt.speculative.eagle_info_v2 import assign_extend_cache_locs_func

        if not batch.forward_mode.is_idle():
            bs = len(batch.req_pool_indices)
            batch.input_ids = self.draft_token
            device = batch.input_ids.device
            batch.out_cache_loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                end_offset=batch.seq_lens + self.draft_token_num,
                batch_size=bs,
                draft_token_num=self.draft_token_num,
                device=device,
            )

        try:
            _ocl = batch.out_cache_loc[:8].tolist() if getattr(batch, "out_cache_loc", None) is not None else None
            _sl = batch.seq_lens.tolist() if getattr(batch, "seq_lens", None) is not None else None
            _tr({"t": "vprep", "sl": _sl, "ocl": _ocl})
        except Exception as _e:
            print(f"[NGKV-VERIFY] fail {_e}", file=__import__("sys").stderr, flush=True)
        # Get a forward batch. NGRAM target verify needs logits (for sampling) but NOT
        # hidden_states (no draft model) -> keep capture_hidden_mode NULL (do not set FULL).
        batch.forward_mode = (
            ForwardMode.IDLE
            if batch.forward_mode.is_idle()
            else ForwardMode.TARGET_VERIFY
        )
        # Ensure capture_hidden_mode is NULL for NGRAM (the ModelWorkerBatch may carry a
        # stale value from a prior EAGLE-style path; NGRAM never needs hidden capture).
        # [DSPARK-AUXG] exception: KT_DSPARK_AUX_GRAPH=1 (DSpark Phase-5 graph mode) runs the
        # verify with FULL aux capture (EAGLE3-style) so the DSpark draft reads the target's
        # aux hiddens from logits_output.hidden_states under BOTH eager verify and graph
        # REPLAY (verify graphs are captured FULL via get_spec_info). Idle batches keep NULL
        # (never verify-replayed; keeps the idle path byte-identical).
        if (_tros.environ.get("KT_DSPARK_AUX_GRAPH", "0") == "1"
                and not batch.forward_mode.is_idle()):
            batch.capture_hidden_mode = CaptureHiddenMode.FULL
            self.capture_hidden_mode = CaptureHiddenMode.FULL
        else:
            batch.capture_hidden_mode = CaptureHiddenMode.NULL
        verify_forward_batch = ForwardBatch.init_new(batch, target_worker.model_runner)

        # Run attention backend plan and cuda graph preparation.
        can_run_cuda_graph = bool(
            target_worker.model_runner.graph_runner
            and target_worker.model_runner.graph_runner.can_run(verify_forward_batch)
        )
        # KT-fix 2026-07-12 (BSGATE): bs>1 TARGET_VERIFY graph replay segfaults the scheduler
        # (evidence: pure-eager bs=3 survives; replay bs>1 dies page-independently). Verify
        # eagerly above the gate until the replay path is fixed (upstream fa3 sync, P2).
        try:
            _bs_gate = int(_tros.environ.get("KT_VERIFY_GRAPH_MAX_BS", "1"))
        except Exception:
            _bs_gate = 1
        if can_run_cuda_graph and len(batch.req_pool_indices) > _bs_gate:
            can_run_cuda_graph = False
        if can_run_cuda_graph:
            target_worker.model_runner.graph_runner.replay_prepare(verify_forward_batch)
            # KT-fix test 2026-07-12: doubling suggests the replay graph can launch before
            # replay_prepare buffer copies land (stream race). Env-gated full sync barrier.
            if _tros.environ.get("KT_VERIFY_SYNC", "1") == "1":
                import torch as _vst
                _vst.cuda.synchronize()
            # [NGKV-GDIFF] probe (2026-07-11): captured-buffer vs intended-value diff
            _gd = globals().setdefault("_NGKV_GDIFF_N", [0])
            if _gd[0] < 14:
                _gd[0] += 1
                try:
                    import sys as _gds, torch as _gdt
                    _gr = target_worker.model_runner.graph_runner
                    _ab = target_worker.model_runner.attn_backend
                    _b = _gr.buffers
                    _fb = verify_forward_batch
                    _nt = int(_fb.input_ids.numel())
                    _bsr = int(len(batch.req_pool_indices))
                    _eq = lambda a, c: bool(_gdt.equal(a, c))
                    ok_in = _eq(_b.input_ids[:_nt], _fb.input_ids)
                    ok_pos = _eq(_b.positions[:_nt], _fb.positions)
                    ok_ocl = _eq(_b.out_cache_loc[:_nt], _fb.out_cache_loc.to(_b.out_cache_loc.dtype))
                    ok_sl = _eq(_b.seq_lens[:_bsr], _fb.seq_lens)
                    _slc = _b.seq_lens_cpu[:_bsr].tolist()
                    _sld = _fb.seq_lens.tolist()
                    _fbslc = None if getattr(_fb, "seq_lens_cpu", None) is None else _fb.seq_lens_cpu[:_bsr].tolist()
                    _md = None
                    try:
                        _md = _ab.target_verify_metadata.get(_gr.bs, None)
                    except Exception:
                        pass
                    _cs = _md.cache_seqlens_int32[:_bsr].tolist() if _md is not None else None
                    _cuk = _md.cu_seqlens_k[:_bsr + 1].tolist() if _md is not None else None
                    _pt0 = _md.page_table[0, :4].tolist() if _md is not None else None
                    _ptexp = None
                    try:
                        _row = req_to_token_pool.req_to_token[batch.req_pool_indices[0]]
                        _ps = int(getattr(_ab, "page_size", 64))
                        _ptexp = (_row[0:4 * _ps:_ps] // _ps).tolist()
                    except Exception:
                        pass
                    _msg = ("[NGKV-GDIFF] n=%d nt=%d bs=%d gbs=%s in=%s pos=%s ocl=%s sl=%s | slc_buf=%s sld_dev=%s fb_slc=%s | cs=%s cuk=%s | pt0=%s ptexp=%s | pos_val=%s ocl_val=%s"
                            % (_gd[0], _nt, _bsr, getattr(_gr, "bs", None), ok_in, ok_pos, ok_ocl, ok_sl,
                               _slc, _sld, _fbslc, _cs, _cuk, _pt0, _ptexp,
                               _fb.positions[:6].tolist(), _fb.out_cache_loc[:6].tolist()))
                    print(_msg, file=_gds.stderr, flush=True)
                    with open("/tmp/ngkv_gdiff.txt", "a") as _gdf:
                        _gdf.write(_msg + "\n")
                except Exception as _e:
                    print("[NGKV-GDIFF] fail %r" % (_e,), file=__import__("sys").stderr, flush=True)
        else:
            if not batch.forward_mode.is_idle():
                target_worker.model_runner.attn_backend.init_forward_metadata(
                    verify_forward_batch
                )

        return verify_forward_batch, can_run_cuda_graph

    def verify_overlap(
        self,
        batch,
        logits_output,
        page_size,
        vocab_mask=None,
    ):
        """Overlap-path verify: run NGRAM sampling, build strided CPU next_token_ids +
        accept_lens + verified_id. Does NOT call _fill_requests (resolver does
        output_ids.extend) or _free_cache (over-allocation model replaces eager KV free).

        Returns (logits_output, next_token_ids_cpu, num_accepted_tokens). Also sets
        self.verified_id and self.accept_length so the worker can build next_draft_input.
        """
        bs = self.retrive_index.shape[0]
        sampling_info = batch.sampling_info

        if bs != len(sampling_info):
            sampling_info = copy.deepcopy(sampling_info)
            sampling_info.filter_batch(self.retrive_index.tolist(), self.retrive_index)

        if sampling_info.has_custom_logit_processor:
            apply_custom_logit_processor(
                logits_output.next_token_logits,
                sampling_info,
                num_tokens_in_batch=self.draft_token_num,
            )

        if getattr(sampling_info, "penalizer_orchestrator", None) is not None and sampling_info.penalizer_orchestrator.is_required:
            linear_penalty = torch.zeros(
                (bs, logits_output.next_token_logits.shape[1]),
                dtype=torch.float32,
                device=self.device,
            )
            sampling_info.apply_logits_bias(linear_penalty)
            logits_output.next_token_logits.add_(
                torch.repeat_interleave(linear_penalty, self.draft_token_num, dim=0)
            )

        if vocab_mask is not None:
            assert self.grammar is not None
            self.grammar.apply_vocab_mask(
                logits=logits_output.next_token_logits, vocab_mask=vocab_mask
            )

        is_all_greedy = (
            sampling_info.is_all_greedy or envs.SGLANG_NGRAM_FORCE_GREEDY_VERIFY.get()
        )
        if is_all_greedy or not TREE_SPEC_KERNEL_AVAILABLE:
            self._greedy_verify(batch, logits_output)
        else:
            self._sampling_verify(batch, logits_output, sampling_info)

        # (SHAPE probe removed 2026-07-12 — replaced by KT R9 JSONL trace)

        # NGRAM accept_length excludes the bonus token; the overlap resolver advances
        # kv_committed_len by accept_lens[i], so accept_lens must include the bonus =>
        # accept_length + 1. result.accept_length_per_req_cpu = [x-1 for x in accept_lens]
        # reproduces accept_length.
        accept_length_cpu = self.accept_length.cpu()
        accept_lens_cpu = accept_length_cpu + 1  # include bonus
        num_accepted_tokens = int(accept_length_cpu.sum().item())

        # (V2-PROBE removed 2026-07-12 — replaced by KT R9 JSONL trace)

        # verified_id + next_token_ids: mirror EAGLE V2's verify (eagle_worker_v2.py:793-811).
        # self.predict is filled by _greedy_verify/_sampling_verify; its first dim is
        # bs*draft_token_num (NOT bs). self.accepted_indices is (bs, draft_token_num) with -1
        # for rejected slots. The robust, shape-agnostic gather:
        #   all_accepted = self.predict[self.accepted_indices]   # (bs, draft_token_num) int
        # gives the accepted-token id per (req, draft-slot), where rejected slots index predict[-1]
        # (garbage but masked out downstream). Then:
        #   verified_id[i] = all_accepted[i, max(accept_length_i - 1, 0)]  # the bonus token (last accepted)
        #   next_token_ids_cpu row i = all_accepted[i] flattened, padded to stride draft_token_num
        #     (resolver slices [i*stride : i*stride+accept_lens[i]] so trailing garbage is ignored).
        predict_dev = self.predict
        accepted_indices_dev = self.accepted_indices
        # gather: predict[accepted_indices] — advanced indexing, works for any predict first-dim
        # that is >= max(accepted_indices)+1 (true by construction: accepted_indices are valid
        # rows of predict). For -1 entries, predict[-1] is read (last row) — masked out downstream.
        all_accepted = predict_dev[accepted_indices_dev]  # (bs, draft_token_num)
        all_accepted_cpu = all_accepted.cpu()
        accept_length_list = accept_length_cpu.tolist()
        # verified_id: the bonus token per req = the token at the LAST accepted position.
        # EAGLE V2 fill_new_verified_id uses index (num_draft_tokens*i + accept_length_i - 1)
        # of the FLAT gathered predict, which equals all_accepted[i, accept_length_i - 1].
        # Guard accept_length_i==0 (nothing accepted) -> use position 0 (matches EAGLE's -1 wrap
        # without pulling a garbage last-row element; semantically the bonus for 0-accept is the
        # first draft slot's prediction, which the model would resample anyway).
        verified_id = torch.empty((bs,), dtype=torch.int32, device="cpu")
        for i in range(bs):
            # KT-fix 2026-07-11 (M1): NGRAM accept_length EXCLUDES the bonus, so accepted_indices
            # has accept_length+1 valid entries; the last committed (bonus) token is at column
            # accept_length. The original copied EAGLE-V2 (accept_length INCLUDES the bonus) using
            # accept_length-1 -> off-by-one -> seeded next draft from the 2nd-to-last token ->
            # draft/KV desync -> garble. col=accept_length is always in [0,dn-1] (valid, non -1).
            col = int(accept_length_list[i])
            verified_id[i] = all_accepted_cpu[i, col]
        self.verified_id = verified_id

        # next_token_ids: flat CPU tensor at stride draft_token_num. Row i = the accepted tokens
        # of req i (predict[accepted_indices[i] non(-1)]) in order, padded to stride. We build it
        # from all_accepted_cpu row i, writing each column whose accepted_indices[i, j] != -1.
        accepted_indices_cpu = accepted_indices_dev.tolist()
        stride = self.draft_token_num
        next_token_ids_cpu = torch.full(
            (bs * stride,), -1, dtype=torch.int32, device="cpu"
        )
        for i in range(bs):
            row_idx = accepted_indices_cpu[i]
            out_off = i * stride
            for j, idx in enumerate(row_idx):
                if idx == -1:
                    break
                next_token_ids_cpu[out_off + j] = all_accepted_cpu[i, j]

        _tr({"t": "emit",
             "al": accept_length_list,
             "vid": verified_id.tolist(),
             "ntk": next_token_ids_cpu.tolist()})

        # [NGKV-CHAIN-B] emit summary (first 30)
        _cb = globals().setdefault("_NGKV_CHAIN_B", [0])
        if _cb[0] < 30:
            _cb[0] += 1
            try:
                import sys as _cbs
                _msg = ("[NGKV-CHAIN-B] n=%d predict5=%s acc_idx0=%s acc_len=%s verified_id=%s ntk_row0=%s"
                        % (_cb[0], predict_dev[:5].tolist(), accepted_indices_dev[0].tolist(),
                           accept_length_cpu.tolist(), verified_id.tolist(),
                           next_token_ids_cpu[:stride].tolist()))
                print(_msg, file=_cbs.stderr, flush=True)
                with open("/tmp/ngkv_chain.txt", "a") as _cbf:
                    _cbf.write(_msg + "\n")
            except Exception as _e:
                print("[NGKV-CHAIN-B] fail %r" % (_e,), file=__import__("sys").stderr, flush=True)
        # Store accept_length + verified_id for the worker's next_draft_input construction.
        self._overlap_accept_length = self.accept_length
        self._overlap_verified_id = verified_id.to(self.device)

        return logits_output, next_token_ids_cpu, num_accepted_tokens


    def filter_batch(self, new_indices: torch.Tensor, has_been_filtered: bool = True):
        pass

    def merge_batch(self, spec_info: NgramVerifyInput):
        pass


# ===== KT fork patch (NGRAM V2 port) — overlap dataclasses / helpers =====


class NgramNextDraftInput:
    """Minimal duck-typed draft-input carrier for the overlap_utils.FutureMap buffer round-trip.

    overlap_utils.FutureMap._lazy_init_buf indexes [0] into topk_p / topk_index / verified_id /
    new_seq_lens / hidden_states (the last when spec_need_hidden_states()=True, which holds for
    NGRAM since enable_multi_layer_eagle=False). NGRAM has no draft-model semantics for these,
    so topk_p/topk_index/hidden_states are DUMMY zeros that survive the round-trip but are never
    consumed by NGRAM logic. verified_id (bonus token per req) and new_seq_lens (seq_lens +
    accept_length + 1) are REAL and are what the scheduler + resolver actually rely on.
    """

    __slots__ = (
        "new_seq_lens",
        "verified_id",
        "topk_p",
        "topk_index",
        "hidden_states",
        "accept_length",
        "future_indices",
        "verify_done",
    )

    def __init__(
        self,
        new_seq_lens,
        verified_id,
        hidden_states=None,
        topk_p=None,
        topk_index=None,
        accept_length=None,
        future_indices=None,
        verify_done=None,
    ):
        bs = int(new_seq_lens.shape[0])
        device = new_seq_lens.device
        self.new_seq_lens = new_seq_lens
        self.verified_id = verified_id
        self.hidden_states = hidden_states
        if topk_p is None:
            # NGRAM speculative_ngram_max_bfs_breadth = 1 => topk=1
            topk_p = torch.zeros((bs, 1), dtype=torch.float32, device=device)
        if topk_index is None:
            topk_index = torch.zeros((bs, 1), dtype=torch.int64, device=device)
        if accept_length is None:
            accept_length = torch.zeros((bs,), dtype=torch.int32, device=device)
        self.topk_p = topk_p
        self.topk_index = topk_index
        self.accept_length = accept_length
        self.future_indices = future_indices
        self.verify_done = verify_done

    def filter_batch(self, new_indices, has_been_filtered=True):
        pass

    def merge_batch(self, other):
        pass


def _record_pending_accepted(reqs, verify_input, streams=None):
    """Record each req's accepted tokens (predict[accepted_indices non(-1)]) onto
    req._ngram_pending_accepted so the next batch's _prepare_draft_tokens /
    _update_ngram_cache can splice them in (under overlap, req.output_ids trails by one
    verify because the resolver appends AFTER the next batch is scheduled).

    Mirrors NgramVerifyInput._fill_requests' accept-token enumerate but does NOT touch
    req.output_ids / spec_verify_ct / histogram (the overlap resolver owns output_ids.extend
    + spec metrics). Only stashes the pending list.
    """
    if verify_input.accepted_indices is None or verify_input.predict is None:
        return
    accepted_indices_cpu = verify_input.accepted_indices.tolist()
    predict_cpu = verify_input.predict.tolist()
    for i, req in enumerate(reqs):
        row = accepted_indices_cpu[i]
        pending = []
        for idx in row:
            if idx == -1:
                break
            pending.append(predict_cpu[idx])
        req._ngram_pending_accepted = pending
        # KT-fix 2026-07-12 (MASKFIX-D): the committed stream must survive the per-cycle req
        # COPIES the overlap path hands the worker (attr-based storage evaporated at every
        # cycle boundary -> tail 9 cycles stale, trace-proven). Key by rid in a module dict.
        _map = streams if streams is not None else _NGRAM_STREAMS
        _sq = _map.get("__seq__", 0) + 1
        _map["__seq__"] = _sq
        _rid = getattr(req, "rid", None)
        _st = _map.get(_rid)
        if _st is None or len(req.output_ids) > len(_st):
            _st = list(req.output_ids)
            _map[_rid] = _st
        _st.extend(pending)
        # [F2-GUARD G3] evict oldest rids beyond a cap — the dict grew unbounded (candidate for
        # the H2 long-run degradation). Kill-switch: KT_STREAMS_CAP=0.
        import os as _g3os
        _g3cap = int(_g3os.environ.get("KT_STREAMS_CAP", "512"))
        if _g3cap and len(_map) > _g3cap + 1:
            for _g3k in list(_map.keys()):
                if _g3k != "__seq__" and _g3k != _rid:
                    _map.pop(_g3k, None)
                    if len(_map) <= _g3cap + 1:
                        break
        if i == 0:
            _tr({"t": "rec", "rid": str(_rid)[:12], "stl": len(_st), "pend": len(pending),
                 "oid": len(req.output_ids), "mid": id(_map) % 1000000, "sq": _sq})

