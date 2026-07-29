import logging
from typing import List, Optional

import numpy as np
import torch
from sgl_kernel.speculative import reconstruct_indices_from_tree_mask

from sglang.srt.layers.utils.logprob import add_output_logprobs_for_spec_v1
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.cpp_ngram.ngram_cache import NgramCache
from sglang.srt.speculative.ngram_info import (
    NgramVerifyInput,
    NgramNextDraftInput,
    _record_pending_accepted,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import generate_token_bitmask
# [DSPARK-SERVE] Phase-5 DSpark-draft proposal source (KT_DSPARK_SERVE=1). Env unset => the two
# call sites below are None-gated no-ops => byte-identical ngram serving.
try:
    from sglang.srt.dspark_serve import DSPARK_SERVE as _DSPARK_SERVE
except Exception:
    _DSPARK_SERVE = None

# === KT R9 trace (2026-07-12): per-step JSONL, env-gated, buffered ===
import os as _tros, json as _trjs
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


logger = logging.getLogger(__name__)


USE_FULL_MASK = True


class NGRAMWorker:
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: int,
        dp_rank: Optional[int],
        moe_ep_rank: int,
        attn_cp_rank: int,
        moe_dp_rank: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        self.target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.tp_rank = tp_rank
        self.page_size = server_args.page_size
        self.draft_token_num: int = server_args.speculative_num_draft_tokens
        self.branch_length: int = server_args.speculative_ngram_branch_length
        self.max_match_window_size: int = (
            server_args.speculative_ngram_max_match_window_size
        )

        self.max_batch_size = target_worker.max_running_requests
        # KT fork patch (NGRAM V2 port): mirror EAGLEWorkerV2.__init__ — stash the scheduler
        # memory pools so the worker can run prepare_for_v2_verify (V2 KV-loc assignment)
        # on a ModelWorkerBatch (which has no tree_cache/req_to_token_pool of its own).
        (
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
        ) = target_worker.get_memory_pool()
        self.enable_overlap = not server_args.disable_overlap_schedule
        # KT fork patch (NGRAM V2 port): stash the speculative args on the worker itself.
        # The overlap resolver (scheduler_output_processor_mixin._resolve_spec_overlap_token_ids)
        # reads `self.draft_worker.speculative_num_draft_tokens` (line 356), and other overlap
        # helpers may read speculative_num_steps / speculative_algorithm. Upstream EAGLE V2
        # stashes all three in __init__ (eagle_worker_v2.py:99-101); NGRAM's __init__ did not.
        # They are ServerArgs fields, not NGRAMWorker attrs — mirror EAGLE's stash.
        self.server_args = server_args
        self.speculative_num_steps = server_args.speculative_num_steps
        self.speculative_num_draft_tokens = server_args.speculative_num_draft_tokens
        self.speculative_algorithm = SpeculativeAlgorithm.from_string(
            server_args.speculative_algorithm
        )
        # Dummy hidden_states shape for the overlap_utils.FutureMap buffer round-trip.
        # NGRAM capture_hidden_mode=NULL so logits_output.hidden_states is None; the buffer
        # still indexes hidden_states[0] (spec_need_hidden_states()=True since
        # enable_multi_layer_eagle=False), so carry a real zeros tensor that's never consumed
        # by NGRAM logic.
        self._dummy_hidden_size = int(target_worker.model_config.hidden_size)
        self._dummy_dtype = target_worker.model_config.dtype
        self.device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cuda"

        self._init_preallocated_tensors()

        self.ngram_cache = NgramCache(
            min_match_window_size=server_args.speculative_ngram_min_match_window_size,
            max_match_window_size=server_args.speculative_ngram_max_match_window_size,
            min_bfs_breadth=server_args.speculative_ngram_min_bfs_breadth,
            max_bfs_breadth=server_args.speculative_ngram_max_bfs_breadth,
            capacity=server_args.speculative_ngram_capacity,
            branch_length=server_args.speculative_ngram_branch_length,
            draft_token_num=server_args.speculative_num_draft_tokens,
        )

    def clear_cache_pool(self):
        self.ngram_cache.reset()

    def _req_token_tail(self, req):
        # KT fork patch (NGRAM V2 port): under overlap, req.output_ids trails by one verify
        # (the resolver appends AFTER the next batch is scheduled). Splice in the pending-
        # accepted tokens recorded by _record_pending_accepted so the ngram corpus sees the
        # up-to-date token stream. Under non-overlap req.output_ids is already up to date.
        if self.enable_overlap:
            # KT-fix 2026-07-12 (MASKFIX-D): stream lives in ngram_info._NGRAM_STREAMS keyed
            # by rid — req objects are per-cycle COPIES under overlap, so attr storage
            # (MASKFIX-C) evaporated each cycle and the tail fell back to resolver-lagged
            # output_ids (9 cycles stale, trace-proven). Resync guard: if output_ids ever
            # runs AHEAD of the stream (legacy step), re-adopt it wholesale.
            st_map = getattr(self, "_ngram_streams", None)
            if st_map is None:
                st_map = self._ngram_streams = {}
            rid = getattr(req, "rid", None)
            _sq = st_map.get("__seq__", 0) + 1
            st_map["__seq__"] = _sq
            self._last_tail_seq = _sq
            st = st_map.get(rid)
            self._tail_adopted = (st is None or len(req.output_ids) > len(st))
            if st is None or len(req.output_ids) > len(st):
                st = list(req.output_ids)
                st_map[rid] = st
                if len(st_map) > 512:
                    for _k in list(st_map.keys())[:256]:
                        if _k != rid:
                            del st_map[_k]
            return st
        return req.output_ids

    def _efficient_concat_last_n(self, seq1: List[int], seq2: List[int], n: int):
        seq2_len = len(seq2)
        if seq2_len >= n:
            return seq2[-n:]

        need_from_seq1 = n - seq2_len
        return seq1[-need_from_seq1:] + seq2

    def _init_preallocated_tensors(self):
        max_total_drafts = self.max_batch_size * self.draft_token_num
        max_total_mask_size = (
            self.max_batch_size * self.draft_token_num * self.draft_token_num
        )

        self.draft_tokens = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_indexes = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrive_next_token = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrive_next_sibling = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.positions = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.tree_mask = torch.empty(
            (max_total_mask_size,), dtype=torch.bool, device=self.device
        )

        self.draft_tokens_batch = []
        self.tree_mask_batch = []
        self.retrieve_indexes_batch = []
        self.retrive_next_token_batch = []
        self.retrive_next_sibling_batch = []
        self.positions_batch = []

        for bs in range(0, self.max_batch_size + 1):
            self.retrieve_indexes_batch.append(self.retrieve_indexes[:bs, :])
            self.retrive_next_token_batch.append(self.retrive_next_token[:bs, :])
            self.retrive_next_sibling_batch.append(self.retrive_next_sibling[:bs, :])
            self.positions_batch.append(self.positions[: bs * self.draft_token_num])
            self.draft_tokens_batch.append(
                self.draft_tokens[: bs * self.draft_token_num]
            )
            self.tree_mask_batch.append(
                self.tree_mask[: bs * self.draft_token_num * self.draft_token_num]
            )

    def _prepare_draft_tokens(
        self, batch: ScheduleBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(batch.reqs)

        self.ngram_cache.synchronize()
        batch_tokens = []
        for req in batch.reqs:
            check_token = self._efficient_concat_last_n(
                req.origin_input_ids, self._req_token_tail(req), self.max_match_window_size
            )
            batch_tokens.append(check_token)
        # [NGKV-CHAIN-A] tail provenance (first 30)
        _ca = globals().setdefault("_NGKV_CHAIN_A", [0])
        if _ca[0] < 30:
            _ca[0] += 1
            try:
                import sys as _cas
                _r0 = batch.reqs[0]
                _p = getattr(_r0, "_ngram_pending_accepted", None)
                _st = getattr(_r0, "_ngram_pending_stamp", None)
                _msg = ("[NGKV-CHAIN-A] n=%d tail_last2=%s out_len=%d pend=%s stamp=%s check_last3=%s"
                        % (_ca[0], list(self._req_token_tail(_r0))[-2:], len(_r0.output_ids),
                           None if _p is None else list(_p), _st, batch_tokens[0][-3:]))
                print(_msg, file=_cas.stderr, flush=True)
                with open("/tmp/ngkv_chain.txt", "a") as _caf:
                    _caf.write(_msg + "\n")
            except Exception as _e:
                print("[NGKV-CHAIN-A] fail %r" % (_e,), file=__import__("sys").stderr, flush=True)
        req_drafts, mask = self.ngram_cache.batch_get(batch_tokens)
        total_draft_token_num = len(req_drafts)

        # Check if speculative decoding is needed; here we always enforce it
        assert (
            total_draft_token_num == bs * self.draft_token_num
        ), f"{total_draft_token_num=}, {bs=}, {self.draft_token_num=}"
        return req_drafts, mask

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch, overlap: bool = False):
        if batch.forward_mode.is_extend():
            return

        bs = len(batch.reqs)
        # KT SPEC-BYPASS (2026-07-13): bs>gate decode batches stay plain DECODE (no draft,
        # no TARGET_VERIFY) -> forwarded via the standard non-verify path.
        if bs > int(_tros.environ.get("KT_SPEC_MAX_BS", "999")) and not any(
            getattr(_r, "_kt_ever_spec", False) for _r in batch.reqs
        ):
            # v3 (all-fresh only): bypass to plain decode; spec_info cleared so fa3 takes
            # the Normal Decode branch (v2 fix). Requests that ever spec'd never bypass
            # (spec->non-spec transition = the v2 Triton-assert crash surface).
            # v4: input_ids from the RESOLVED future (verified_id = last committed token per
            # req) — under spec there is no plain token future buffer, so without this the
            # batch forwards sentinel input_ids -> OOB embedding (cadence #24).
            _vid = getattr(batch.spec_info, "verified_id", None)
            if _vid is not None:
                batch.input_ids = _vid.reshape(-1).to(batch.input_ids.dtype)
            batch.spec_info = None
            return
        for _r in batch.reqs:
            _r._kt_ever_spec = True

        retrive_index = self.retrieve_indexes_batch[bs]
        retrive_next_token = self.retrive_next_token_batch[bs]
        retrive_next_sibling = self.retrive_next_sibling_batch[bs]
        positions = self.positions_batch[bs]
        tree_mask = self.tree_mask_batch[bs]
        draft_tokens = self.draft_tokens_batch[bs]

        req_drafts, mask = self._prepare_draft_tokens(batch)
        # [DSPARK-SERVE] swap the proposal tokens draft_token[1:dn] + chain mask with the DSpark
        # draft's linear chain (per-req, drafted last verify step). Keeps ngram's anchor
        # (draft_token[0] = last committed token) + count invariant; downstream verify unchanged.
        if _DSPARK_SERVE is not None and _DSPARK_SERVE.enabled:
            try:
                req_drafts, mask = _DSPARK_SERVE.override_proposals(
                    batch, self.draft_token_num, req_drafts, mask
                )
            except Exception as _dse:
                _DSPARK_SERVE.disable("override", _dse)
        tree_mask.copy_(torch.from_numpy(mask), non_blocking=True)
        draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

        reconstruct_indices_from_tree_mask(
            tree_mask,
            batch.seq_lens,
            positions,  # mutable
            retrive_index,  # mutable
            retrive_next_token,  # mutable
            retrive_next_sibling,  # mutable
            bs,
            self.draft_token_num,
        )
        try:
            _r0 = batch.reqs[0] if getattr(batch, "reqs", None) else None
            _kc = int(_r0.kv_committed_len) if _r0 is not None and hasattr(_r0, "kv_committed_len") else None
            _dn = self.draft_token_num
            _pgv = None
            try:
                if _r0 is not None and batch.seq_lens is not None:
                    _sl0 = int(batch.seq_lens[0].item())
                    _rt = self.req_to_token_pool.req_to_token[batch.req_pool_indices[0], : _sl0 + _dn]
                    _n = _rt.numel()
                    _idx = torch.arange(_n, device=_rt.device)
                    _base = _rt[(_idx // 64) * 64]
                    _expected = _base + (_idx % 64)
                    _bad = (_rt != _expected).nonzero()
                    if _bad.numel() > 0:
                        _i = int(_bad[0].item())
                        _pgv = [_i, int(_rt[_i].item()), int(_expected[_i].item()), int(_bad.numel())]
            except Exception as _pe:
                _pgv = ["err", str(_pe)[:40]]
            _tr({"t": "prep",
                 "sl": batch.seq_lens.tolist(),
                 "kv": _kc,
                 "pgv": _pgv,
                 "tail": (len(self._req_token_tail(_r0)) if _r0 is not None else None),
                 "rid": (str(getattr(_r0, "rid", None))[:12] if _r0 is not None else None),
                 "mid": (id(getattr(self, "_ngram_streams", None)) % 1000000),
                 "sq": getattr(self, "_last_tail_seq", None),
                 "adopt": getattr(self, "_tail_adopted", None),
                 "oid": (len(_r0.output_ids) if _r0 is not None else None),
                 "pos": positions[: 2 * _dn].tolist(),
                 "dr": draft_tokens[: 2 * _dn].tolist()})
        except Exception as _e:
            print("[NGKV-PREP-TRACE] fail %r" % (_e,), file=__import__("sys").stderr, flush=True)

        # NOTE: QLEN_MASK is faster than FULL_MASK, but requires corresponding changes in flashinfer.
        # Testing shows about 8% performance improvement (the effect is roughly proportional to batch size).
        if USE_FULL_MASK:
            tree_mask = []
            # KT-fix 2026-07-11 (MASKFIX-A): authoritative committed widths for the mask.
            # Under overlap req.output_ids trails the resolver by one verify, so
            # len(origin)+len(output_ids) under-counts committed KV; the attention metadata
            # uses batch.seq_lens -- the FULL_MASK width MUST match it exactly.
            _maskfix_sl = batch.seq_lens.tolist()
            mask = mask.reshape(
                len(batch.reqs), self.draft_token_num, self.draft_token_num
            )
            for i, req in enumerate(batch.reqs):
                # KT-fix 2026-07-11 (MASKFIX-A): width from seq_lens (was origin+output_ids).
                seq_len = int(_maskfix_sl[i]) + 1
                # [NGKV-MASKW] probe (review 2026-07-11): mask committed-width vs seq_lens
                _mwc = globals().setdefault("_NGKV_MASKW_N", [0])
                if _mwc[0] < 40:
                    _mwc[0] += 1
                    try:
                        import sys as _mws
                        _sl_t = int(batch.seq_lens[i].item()) if hasattr(batch, "seq_lens") else -1
                        _pend = getattr(req, "_ngram_pending_accepted", None)
                        _msg = ("[NGKV-MASKW] n=%d i=%d mask_committed=%d seq_lens_t=%d out_len=%d pend=%s diff=%d"
                                % (_mwc[0], i, seq_len - 1, _sl_t, len(req.output_ids),
                                   "None" if _pend is None else len(_pend), _sl_t - (seq_len - 1)))
                        print(_msg, file=_mws.stderr, flush=True)
                        with open("/tmp/ngkv_maskw.txt", "a") as _mwf:
                            _mwf.write(_msg + "\n")
                    except Exception as _e:
                        print("[NGKV-MASKW] fail %r" % (_e,), file=__import__("sys").stderr, flush=True)
                # KT MASKOPT 2026-07-14: build the ones-block directly on GPU (was
                # torch.ones(...).cuda() = CPU memset + H2D of a context-sized tensor EVERY
                # verify step -> the O(context) host cost that decays decode/s with context).
                # Values identical: all-True block cat the tree mask, bool.
                if _tros.environ.get("KT_MASKOPT", "1") != "0":
                    _ones = torch.ones((self.draft_token_num, seq_len - 1),
                                       dtype=torch.bool, device="cuda")
                    _tree = torch.from_numpy(mask[i]).to("cuda", non_blocking=True).to(torch.bool)
                    req_mask = torch.cat((_ones, _tree), dim=1)
                else:
                    req_mask = torch.ones((self.draft_token_num, seq_len - 1)).cuda()
                    req_mask = torch.cat(
                        (req_mask, torch.from_numpy(mask[i]).cuda()), dim=1
                    ).to(torch.bool)
                tree_mask.append(req_mask.flatten())
            tree_mask = torch.cat(tree_mask, dim=0)

        batch.spec_algorithm = SpeculativeAlgorithm.NGRAM
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = NgramVerifyInput(
            draft_tokens,
            tree_mask,
            positions,
            retrive_index,
            retrive_next_token,
            retrive_next_sibling,
            self.draft_token_num,
        )
        if not overlap:
            batch.spec_info.prepare_for_verify(batch, self.page_size)
        # When overlap=True the V2 path calls prepare_for_v2_verify from the worker (it needs
        # req_to_token_pool which the ModelWorkerBatch lacks, so the worker passes the stashed
        # pool explicitly). Skipping prepare_for_verify here is intentional.

    def _update_ngram_cache(self, batch: ScheduleBatch):
        batch_tokens = []
        for req in batch.reqs:
            # FIXME: Whether to insert 'extend' into the cache or not, after testing,
            # there is not much difference, so we will not insert it for now.
            # if batch.forward_mode.is_extend():
            #     put_ids = req.origin_input_ids + req.output_ids
            # else:
            put_ids = self._efficient_concat_last_n(
                req.origin_input_ids, self._req_token_tail(req), self.branch_length
            )
            # [F2-GUARD G1] keep health-check/warmup special tokens out of the global trie
            # (they degrade draft quality for real traffic). Kill-switch: KT_TRIE_FILTER=0.
            import os as _g1os
            if _g1os.environ.get("KT_TRIE_FILTER", "1") == "1":
                _g1min = int(_g1os.environ.get("KT_TRIE_SPECIAL_MIN", "154820"))
                if any(t >= _g1min for t in put_ids):
                    continue
            batch_tokens.append(put_ids)
        self.ngram_cache.batch_put(batch_tokens)

    def forward_batch_generation(self, batch) -> GenerationBatchResult:
        # KT fork patch (NGRAM V2 port):
        # Under the overlap scheduler the caller (Scheduler.run_batch) has ALREADY converted
        # the ScheduleBatch to a ModelWorkerBatch via batch.get_model_worker_batch() and passes
        # that directly. Under the legacy non-overlap path the arg is the ScheduleBatch and we
        # convert it here. Detect by duck-type: ScheduleBatch has get_model_worker_batch();
        # ModelWorkerBatch does not.
        #
        # LEGACY ORDER (boot-8 regression was reordering these — never reorder):
        #   _prepare_for_speculative_decoding(batch) THEN get_model_worker_batch()
        # _prepare_for_speculative_decoding sets batch.spec_info + forward_mode=TARGET_VERIFY
        # + (legacy only) prepare_for_verify; get_model_worker_batch then captures those.
        # The overlap path does NOT call prepare_for_verify inside _prepare_for_speculative_decoding
        # (overlap=True skips it) because the worker calls prepare_for_v2_verify instead.
        is_overlap_batch = not hasattr(batch, "get_model_worker_batch")
        if is_overlap_batch:
            # batch is already a ModelWorkerBatch (overlap path). The ScheduleBatch equivalent
            # is gone; _prepare_for_speculative_decoding runs on the ModelWorkerBatch directly
            # (it only reads batch.reqs.output_ids + preallocated tensors keyed by len(reqs);
            # it does NOT touch tree_cache/req_to_token_pool when overlap=True).
            model_worker_batch = batch
            # Need a ScheduleBatch-like view for _prepare_for_speculative_decoding: it reads
            # batch.batch_size() (absent on ModelWorkerBatch) -> use len(batch.reqs); and
            # batch.seq_lens / batch.reqs (both present). Reuse the ModelWorkerBatch directly.
            self._prepare_for_speculative_decoding(model_worker_batch, overlap=True)
            spec_info = model_worker_batch.spec_info
        else:
            # Legacy non-overlap path: batch is a ScheduleBatch. KEEP ORIGINAL ORDER.
            self._prepare_for_speculative_decoding(batch, overlap=False)
            model_worker_batch = batch.get_model_worker_batch()
            spec_info = model_worker_batch.spec_info

        num_accepted_tokens = 0
        accept_lens = None
        next_draft_input = None

        # KT-fix 2026-07-13 (RINGRESET v3): full deferred-state reset (flag chain + all rings)
        # ONLY at a true idle boundary (extend after >0.5s worker inactivity). v2's every-extend
        # reset desynced in-flight requests; at a real idle boundary nothing is in flight.
        if _tros.environ.get("KT_RING_RESET", "1") == "1":
            try:
                import time as _rr3_time
                _rr3_now = _rr3_time.monotonic()
                _rr3_gap = _rr3_now - getattr(self, "_rr_last_fwd", 0.0)
                self._rr_last_fwd = _rr3_now
                if model_worker_batch.forward_mode.is_extend() and _rr3_gap > 0.15:
                    # KT WARM-ENTRY: force the next N verify steps eager (see verify site).
                    self._warm_eager_left = int(
                        _tros.environ.get("KT_WARM_EAGER_STEPS", "12"))
                    # KT_RING_ZERO (default OFF): the flag-clear + ring zeroing is the
                    # native-thread segfault suspect at the concurrency->single boundary;
                    # warm-entry alone is the proven correctness fixer (control-arm data).
                    if _tros.environ.get("KT_RING_ZERO", "0") == "1":
                        from kt_kernel.experts_base import (
                            BaseMoEWrapper as _rr3_BW,
                            KExpertsCPUBuffer as _rr3_KB,
                        )
                        _rr3_BW._layer_has_pending_deferred.clear()
                        for _rr3_bufs in list(_rr3_KB.capture_buffers.values()):
                            for _rr3_t in _rr3_bufs[4]:
                                _rr3_t.zero_()
                        if _rr3_KB.temp_buffer:
                            for _rr3_t in _rr3_KB.temp_buffer[4]:
                                _rr3_t.zero_()
            except Exception as _rr3_e:
                _g3 = globals().setdefault("_RR3_ERR", [0])
                if _g3[0] < 2:
                    _g3[0] += 1
                    print("[RINGRESET3] fail %r" % (_rr3_e,),
                          file=__import__("sys").stderr, flush=True)

        if model_worker_batch.forward_mode.is_target_verify():
            if batch.has_grammar:
                retrieve_next_token_cpu = spec_info.retrive_next_token.cpu()
                retrieve_next_sibling_cpu = spec_info.retrive_next_sibling.cpu()
                draft_tokens_cpu = spec_info.draft_token.view(
                    spec_info.retrive_next_token.shape
                ).cpu()

            if self.enable_overlap:
                # ===== V2 overlap path (mirrors EAGLEWorkerV2.verify) =====
                verify_input: NgramVerifyInput = model_worker_batch.spec_info
                # V2 KV-loc assignment + ForwardBatch build (reads over-allocated slots out of
                # req_to_token; no tree_cache).
                verify_forward_batch, can_run_cuda_graph = (
                    verify_input.prepare_for_v2_verify(
                        self.req_to_token_pool,
                        model_worker_batch,
                        self.target_worker,
                    )
                )
                # KT WARM-ENTRY (2026-07-13): consume the post-idle warm window — the first
                # N verify steps after an idle boundary run EAGER (always-correct path); the
                # transient is proven confined to ~8 steps and steady-state replay bit-exact.
                _we_left = getattr(self, "_warm_eager_left", 0)
                if _we_left > 0:
                    self._warm_eager_left = _we_left - 1
                    if can_run_cuda_graph:
                        can_run_cuda_graph = False
                # KT-fix 2026-07-13 (RINGRESET, defect-2): zero the kt activation output ring
                # before the verify forward. After the pipeline empties (idle), the first
                # replays' baked incremental accumulate otherwise reads the PREVIOUS request's
                # stale deferred contributions (first ~8 steps garble, then self-heal). Safe:
                # within one forward every incremental slot is rewritten by the previous
                # layer's same-forward deferred task before it is consumed.
                if _tros.environ.get("KT_RING_RESET", "1") == "1":
                    try:
                        from kt_kernel.experts_base import KExpertsCPUBuffer as _rr_KB
                        _rr_nt = int(verify_forward_batch.input_ids.numel())
                        _rr_bufs = _rr_KB.capture_buffers.get(_rr_nt)
                        if _rr_bufs is None and _rr_KB.temp_bs == _rr_nt:
                            _rr_bufs = _rr_KB.temp_buffer
                        if _rr_bufs:
                            for _rr_t in _rr_bufs[4]:
                                _rr_t.zero_()
                    except Exception as _rr_e:
                        _g = globals().setdefault("_RR_ERR", [0])
                        if _g[0] < 2:
                            _g[0] += 1
                            print("[RINGRESET] fail %r" % (_rr_e,),
                                  file=__import__("sys").stderr, flush=True)
                # Run the target verify forward in the main compute stream.
                # KT-fix 2026-07-12 (BSGATE-2): when gated eager, the model_runner must not
                # re-decide replay (replay() without replay_prepare() = stale raw_num_token =
                # the bs>1 shape crash). Swap graph_runner out for this forward (LDIFF pattern).
                if _tros.environ.get("KT_CANRUN_PROBE","0")=="1":  # [CANRUN-PROBE]
                    _cp=globals().setdefault("_CANRUN_STATS",{"g":0,"e":0,"n":0})
                    _cp["n"]+=1; _cp["g" if can_run_cuda_graph else "e"]+=1
                    if _cp["n"]%40==0:
                        import sys as _cps
                        print("[CANRUN] n=%d graph=%d eager=%d numel=%d warm_left=%d"%(_cp["n"],_cp["g"],_cp["e"],int(verify_forward_batch.input_ids.numel()),int(getattr(self,"_warm_eager_left",0))),file=_cps.stderr,flush=True)
                _vg_mr = self.target_worker.model_runner
                _vg_swap = (not can_run_cuda_graph) and (_vg_mr.graph_runner is not None)
                _vg_saved = _vg_mr.graph_runner
                if _vg_swap:
                    _vg_mr.graph_runner = None
                _f34t_on = _tros.environ.get("KT_F34_TIME", "0") == "1"
                _f34t_bs = int(model_worker_batch.seq_lens.shape[0])
                if _f34t_on and _f34t_bs > 1:
                    import time as _f34tm, json as _f34j, sys as _f34s
                    _t0 = _f34tm.perf_counter()
                try:
                    forward_batch_output = self.target_worker.forward_batch_generation(
                        model_worker_batch=None,
                        forward_batch=verify_forward_batch,
                        is_verify=True,
                        skip_attn_backend_init=True,
                    )
                finally:
                    if _vg_swap:
                        _vg_mr.graph_runner = _vg_saved
                if _f34t_on and _f34t_bs > 1:
                    try:
                        import torch as _f34pt
                        _f34pt.cuda.synchronize()
                        _dt = (_f34tm.perf_counter() - _t0) * 1000.0
                        _vb = verify_forward_batch
                        _rec = {"bs": _f34t_bs, "graph": bool(can_run_cuda_graph),
                                "fwd_ms": round(_dt, 1),
                                "seq_lens": _vb.seq_lens.tolist(),
                                "rpi": _vb.req_pool_indices.tolist(),
                                "ocl_head": _vb.out_cache_loc[:min(8, _vb.out_cache_loc.numel())].tolist()}
                        _f34s.stderr.write("[F34-TIME] " + _f34j.dumps(_rec) + "\n"); _f34s.stderr.flush()
                        with open("/tmp/f34_time.jsonl", "a") as _f: _f.write(_f34j.dumps(_rec) + "\n")
                    except Exception as _f34e:
                        _f34s.stderr.write("[F34-TIME] fail %r\n" % (_f34e,)); _f34s.stderr.flush()
                logits_output = forward_batch_output.logits_output

                # [NGKV-LDIFF] graph-vs-eager logit diff (2026-07-11 diagnostic)
                _ld = globals().setdefault("_NGKV_LDIFF_N", [0])
                _ld_e2 = _tros.environ.get("KT_LDIFF_MODE", "") == "eager2"
                if _TR_VERBOSE and _ld[0] < 20 and (can_run_cuda_graph or _ld_e2):
                    _ld[0] += 1
                    try:
                        import sys as _lds
                        _mr = self.target_worker.model_runner
                        _g_logits = logits_output.next_token_logits.detach().clone()
                        # KT LDIFF-KV (2026-07-13) + LDIFF-PINBUF-V2: snapshot replay-written KV at the draft slots.
                        _kv_pool = _mr.token_to_kv_pool
                        _lids = list(range(78))
                        _slots = verify_forward_batch.out_cache_loc.to(__import__("torch").int64)
                        def _kv_read(_l):
                            try:
                                return _kv_pool.get_key_buffer(_l)[_slots].detach().float().clone()
                            except Exception:
                                return _kv_pool.kv_buffer[_l][_slots].detach().float().clone()
                        def _pb_snap():
                            try:
                                from kt_kernel.experts_base import KExpertsCPUBuffer as _KB
                            except Exception:
                                import sys as _pbs
                                _KB = None
                                for _mn, _mo in list(_pbs.modules.items()):
                                    if _mo is not None and hasattr(_mo, "KExpertsCPUBuffer"):
                                        _KB = getattr(_mo, "KExpertsCPUBuffer")
                                        break
                            if _KB is None:
                                return None
                            _nt_pb = int(verify_forward_batch.input_ids.numel())
                            _bufs = _KB.capture_buffers.get(_nt_pb)
                            if _bufs is None:
                                return None
                            return ([t.detach().float().clone() for t in _bufs[0]],
                                    [t.detach().float().clone() for t in _bufs[4]])
                        _kv_pre = {l: _kv_read(l) for l in _lids}
                        _pb_r1 = _pb_snap()
                        _gr_saved = _mr.graph_runner
                        # KT LDIFF replay2 mode (2026-07-13): second REPLAY instead of eager —
                        # keeps graph_runner so _mr.forward takes the replay path again on the
                        # same buffers. No KV heal (graph rewrites same slots), same serialization.
                        _ld_mode = _tros.environ.get("KT_LDIFF_MODE", "eager")
                        if _ld_mode != "replay2":
                            _mr.graph_runner = None
                        try:
                            _out2 = _mr.forward(
                                verify_forward_batch,
                                skip_attn_backend_init=(_ld_mode == "replay2"),
                            )
                            _e_logits = _out2.logits_output.next_token_logits
                            # KT LDIFF-KV: eager re-forward just rewrote the same slots; diff.
                            _kv_post = {l: _kv_read(l) for l in _lids}
                            _pb_r2 = _pb_snap()
                            if _pb_r1 is not None and _pb_r2 is not None:
                                _kvd_pin_in = [round(float((a - b).abs().max().item()), 4)
                                               for a, b in zip(_pb_r1[0], _pb_r2[0])]
                                _kvd_pin_out = [round(float((a - b).abs().max().item()), 4)
                                                for a, b in zip(_pb_r1[1], _pb_r2[1])]
                            else:
                                _kvd_pin_in = _kvd_pin_out = None
                            _kvd = {l: round(float((_kv_pre[l] - _kv_post[l]).abs().max().item()), 4)
                                    for l in _lids}
                            _kvd["pin_in"] = _kvd_pin_in
                            _kvd["pin_out"] = _kvd_pin_out
                            _d = (_g_logits.float() - _e_logits.float()).abs()
                            _rowmax = [round(x, 3) for x in _d.max(dim=-1).values.tolist()]
                            _gam = _g_logits.argmax(dim=-1).tolist()
                            _eam = _e_logits.argmax(dim=-1).tolist()
                            _msg = ("[NGKV-LDIFF] n=%d rows=%d rowmax_absdiff=%s g_argmax=%s e_argmax=%s agree=%s kvdiff=%s"
                                    % (_ld[0], _d.shape[0], _rowmax, _gam, _eam,
                                       [int(a == b) for a, b in zip(_gam, _eam)],
                                       {k: v for k, v in _kvd.items()}))
                            print(_msg, file=_lds.stderr, flush=True)
                            with open("/tmp/ngkv_ldiff.txt", "a") as _ldf:
                                _ldf.write(_msg + "\n")
                        finally:
                            _mr.graph_runner = _gr_saved
                    except Exception as _e:
                        print("[NGKV-LDIFF] fail %r" % (_e,), file=__import__("sys").stderr, flush=True)

                vocab_mask = None
                if batch.has_grammar:
                    vocab_mask = generate_token_bitmask(
                        batch.reqs,
                        verify_input,
                        retrieve_next_token_cpu,
                        retrieve_next_sibling_cpu,
                        draft_tokens_cpu,
                        batch.sampling_info.vocab_size,
                    )
                    if vocab_mask is not None:
                        assert verify_input.grammar is not None
                        vocab_mask = vocab_mask.to(verify_input.retrive_next_token.device)
                        batch.sampling_info.vocab_mask = None

                # NGRAM sampling + overlap result contract (strided CPU next_token_ids +
                # accept_lens=accept_length+1). verify_overlap does NOT call _fill_requests
                # (resolver does output_ids.extend) or _free_cache (over-allocation replaces
                # eager KV free). It sets self._overlap_accept_length + _overlap_verified_id.
                logits_output, next_token_ids, num_accepted_tokens = (
                    verify_input.verify_overlap(
                        batch, logits_output, self.page_size, vocab_mask
                    )
                )
                # Record per-req pending-accepted tokens so the next batch's
                # _prepare_draft_tokens / _update_ngram_cache can splice them in.
                _record_pending_accepted(batch.reqs, verify_input, getattr(self, "_ngram_streams", None))
                accept_lens = (verify_input._overlap_accept_length + 1).cpu()
                # [DSPARK-SERVE] update per-req draft ctx-KV from the verify aux + draft the
                # next chain (consumed by override_proposals next step). Aux source: eager
                # FWD-hook stash, or [DSPARK-AUXG] logits_output.hidden_states (cat(aux), FULL
                # capture — valid under graph REPLAY). Any error self-disables.
                if _DSPARK_SERVE is not None and _DSPARK_SERVE.enabled:
                    try:
                        _DSPARK_SERVE.on_verify(
                            model_worker_batch, verify_input, accept_lens, self.draft_token_num,
                            logits_output=logits_output,
                        )
                    except Exception as _dse:
                        _DSPARK_SERVE.disable("on_verify", _dse)
                    if getattr(_DSPARK_SERVE, "aux_graph", False) and logits_output is not None:
                        # [DSPARK-AUXG] restore the downstream contract: NGRAM never exposes
                        # hidden_states (the overlap resolver expects None here).
                        logits_output.hidden_states = None
                _bs = int(model_worker_batch.seq_lens.shape[0])
                _hs = (
                    torch.zeros((_bs, self._dummy_hidden_size),
                                dtype=self._dummy_dtype, device=self.device)
                    if self._dummy_hidden_size > 0 else None
                )
                # KT-fix M1 Bug C v2: restore seq_lens so advancement (new_seq_lens) is correct.
                next_draft_input = NgramNextDraftInput(
                    new_seq_lens=model_worker_batch.seq_lens + verify_input._overlap_accept_length + 1,
                    verified_id=verify_input._overlap_verified_id,
                    hidden_states=_hs,
                )
                if batch.return_logprob:
                    add_output_logprobs_for_spec_v1(batch, verify_input, logits_output)
                self._update_ngram_cache(batch)
                model_worker_batch.forward_mode = ForwardMode.DECODE
            else:
                # ===== Legacy non-overlap V1 path (unchanged) =====
                batch_result = self.target_worker.forward_batch_generation(
                    model_worker_batch, is_verify=True
                )
                logits_output, can_run_cuda_graph = (
                    batch_result.logits_output,
                    batch_result.can_run_cuda_graph,
                )
                verify_input: NgramVerifyInput = model_worker_batch.spec_info
                vocab_mask = None
                if batch.has_grammar:
                    vocab_mask = generate_token_bitmask(
                        batch.reqs,
                        verify_input,
                        retrieve_next_token_cpu,
                        retrieve_next_sibling_cpu,
                        draft_tokens_cpu,
                        batch.sampling_info.vocab_size,
                    )
                    if vocab_mask is not None:
                        assert verify_input.grammar is not None
                        vocab_mask = vocab_mask.to(verify_input.retrive_next_token.device)
                        batch.sampling_info.vocab_mask = None
                logits_output, next_token_ids, num_accepted_tokens = verify_input.verify(
                    batch, logits_output, self.page_size, vocab_mask
                )
                accept_lens = verify_input.accept_length
                if batch.return_logprob:
                    add_output_logprobs_for_spec_v1(batch, verify_input, logits_output)
                self._update_ngram_cache(batch)
                model_worker_batch.forward_mode = ForwardMode.DECODE

        else:
            # Extend (prefill) branch
            batch_result = self.target_worker.forward_batch_generation(
                model_worker_batch
            )
            logits_output, next_token_ids, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.next_token_ids,
                batch_result.can_run_cuda_graph,
            )
            if self.enable_overlap:
                # is_spec_v2 is True for NGRAM extend batches too (enables overlap + not none),
                # so the scheduler's overlap path reads batch_result.next_draft_input.new_seq_lens.
                # Provide a minimal next_draft_input for the extend (prefill) result. NGRAM has
                # no draft model, so no draft-KV prep is needed here — only satisfy the
                # overlap_utils.FutureMap buffer round-trip (real tensors for all 5 fields).
                _bs_e = int(model_worker_batch.seq_lens.shape[0])
                _hs_e = (
                    torch.zeros((_bs_e, self._dummy_hidden_size),
                                dtype=self._dummy_dtype, device=self.device)
                    if self._dummy_hidden_size > 0 else None
                )
                next_draft_input = NgramNextDraftInput(
                    new_seq_lens=model_worker_batch.seq_lens,
                    verified_id=torch.zeros((_bs_e,), dtype=torch.int32, device=self.device),
                    hidden_states=_hs_e,
                )

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            num_accepted_tokens=num_accepted_tokens,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            next_draft_input=next_draft_input,
        )
