"""[DSPARK-SERVE][DSPARK-AUXG] env-gated DSpark serving observer (Phase 5, v2).

v2 adds KT_DSPARK_AUX_GRAPH=1 (Stage B):
  - the verify aux is read from logits_output.hidden_states (= torch.cat(aux,-1), FULL capture
    baked into the verify graphs) so drafting keeps working under gate=3 graph REPLAY;
  - PREFILL-WINDOW SEEDING (the Phase-4 shadow's _on_extend, tau 3.81 evidence): extend
    forwards always run EAGER (never graphed), so the FWD hook seeds each req's draft ctx with
    the projected aux of the last <=window prompt rows. Without it (Stage A v1 cold-ramp) the
    ctx holds only generated tokens and acceptance sits ~2.2-2.5; with it the draft sees the
    same window the shadow measured 3.81 on.
With KT_DSPARK_AUX_GRAPH unset the Stage-A eager behavior is preserved: the deepseek_v2 FWD
hook stashes the eager verify aux and consumes it (returns None downstream), no seeding.

Correctness invariant (both modes): greedy verify commits the target's own argmax
(predict[accepted_indices]), so served output == non-spec argmax REGARDLESS of the draft.
The DSpark chain only changes acceptance (tokens/step).
"""
import os
import threading
import time

import numpy as np
import torch

_TRUE = ("1", "true", "True")


class _ServeState:
    __slots__ = ("rid", "start_pos", "n", "expected_next_pos", "k_bufs", "v_bufs",
                 "next_chain", "chain_anchor", "last_seen", "frozen")

    def __init__(self, rid, start_pos):
        self.rid = rid
        self.start_pos = start_pos          # absolute position of buffer row 0
        self.n = 0                          # valid ctx rows
        self.expected_next_pos = start_pos  # continuity sentinel (abort/radix-jump detector)
        self.k_bufs = None                  # per-layer [CAP, kv_heads, head_dim]
        self.v_bufs = None
        self.next_chain = None              # list[int] props for the next injection (or None)
        self.chain_anchor = None            # token the next_chain was drafted from (telemetry)
        self.last_seen = 0
        self.frozen = False                 # rope range exceeded => stop drafting this rid


class _DsparkServe:
    LAYER_IDS = (8, 23, 39, 55, 70)         # target layer OUTPUTS consumed by the draft fc

    def __init__(self):
        self.enabled = os.environ.get("KT_DSPARK_SERVE", "0") in _TRUE
        # [DSPARK-AUXG] Stage-B switch: aux from logits_output.hidden_states (FULL capture,
        # graph-replay-compatible) instead of the eager FWD-hook stash.
        self.aux_graph = os.environ.get("KT_DSPARK_AUX_GRAPH", "0") in _TRUE
        # sglang layers_to_capture convention: id+1 captures the OUTPUT of layer id.
        self.layers_to_capture_plus1 = [i + 1 for i in self.LAYER_IDS]
        self.model_dir = os.environ.get("KT_DSPARK_SERVE_MODEL",
                                        "/opt/llm/models/GLM-5.2-speculator.dspark")
        self.min_ctx = max(1, int(os.environ.get("KT_DSPARK_SERVE_MIN_CTX", "8")))
        self.max_anchors = max(64, int(os.environ.get("KT_DSPARK_SERVE_WINDOW", "1024")))
        self.gamma_env = int(os.environ.get("KT_DSPARK_SERVE_GAMMA", "0"))
        self.report_every = max(1, int(os.environ.get("KT_DSPARK_SERVE_REPORT_EVERY", "100")))
        self.cap = self.max_anchors + 256
        self.min_free_vram = 10 * (1 << 30)

        self.model = None
        self.G = None                       # draft block rows (= min(dn, block_size))
        self._dead = False
        self._lock = threading.Lock()
        self._warned = set()
        self._states = {}
        self._verify_aux = None             # eager mode: list of 5 [ntok, 6144] stash
        self._verify_ntok = 0
        self._steps = 0
        self._load_secs = None

        # telemetry
        self.acc_sum = 0                     # sum of accept_lens (= accept_length+1)
        self.acc_n = 0
        self.hist = None
        self.drafts = 0
        self.draft_ms_sum = 0.0
        self.inj_reqs = 0                    # reqs offered DSpark proposals
        self.inj_total = 0                   # reqs seen at injection
        self.anchor_ok = 0
        self.anchor_n = 0
        self.skips_ntok = 0
        self.hs_none = 0                     # graph mode: steps with hidden_states None
        self.seeds = 0                       # extend segments seeded into draft ctx
        self.seed_ms_sum = 0.0
        self.step_ms_sum = 0.0               # wall time override->on_verify (~verify step)
        self.step_ms_max = 0.0
        self.step_ms_n = 0
        self._t_step = None

    # -------------------------------------------------------------------- plumbing
    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            print("[DSPARK-SERVE] " + msg, flush=True)

    def disable(self, where, exc):
        self._dead = True
        self._warn_once("dead", "DISABLED at %s: %r (engine unaffected; ngram fallback)"
                        % (where, exc))

    # -------------------------------------------------------------------- aux capture hook
    def on_forward(self, input_ids, forward_batch, aux_hidden_states, final_hidden):
        """Called from deepseek_v2 forward.
        [DSPARK-AUXG] graph mode: PASS-THROUGH (aux must reach logits_processor so the FULL
        capture stores/bakes cat(aux); consuming it here would silently store the 6144-wide
        final hidden instead) + PREFILL SEEDING on eager EXTEND forwards (never graphed).
        During stream capture nothing python-side is touched (graph-capture safe).
        Eager mode (Stage A): stash the verify aux for on_verify, return None => downstream
        byte-identical to an unpatched boot."""
        if self.aux_graph:
            try:
                if (self.enabled and not self._dead
                        and aux_hidden_states is not None
                        and len(aux_hidden_states) == len(self.LAYER_IDS)
                        and not torch.cuda.is_current_stream_capturing()
                        and getattr(forward_batch, "spec_info", None) is None
                        and forward_batch.forward_mode.is_extend()
                        and not forward_batch.forward_mode.is_target_verify()):
                    self._seed_extend(input_ids, forward_batch, aux_hidden_states)
            except Exception as e:
                self.disable("seed_extend", e)
            return aux_hidden_states
        try:
            if self._dead or not self.enabled:
                return None
            if aux_hidden_states is None or len(aux_hidden_states) != len(self.LAYER_IDS):
                return None
            if torch.cuda.is_current_stream_capturing():
                return None  # defense-in-depth; the Stage-A serve boot is eager
            if getattr(forward_batch, "spec_info", None) is not None:
                # TARGET_VERIFY forward: stash (rows req-major: req i = [i*dn:(i+1)*dn]).
                self._verify_aux = aux_hidden_states
                self._verify_ntok = int(aux_hidden_states[0].shape[0])
        except Exception as e:
            self.disable("on_forward", e)
        return None

    # -------------------------------------------------------------------- model load
    def _ensure_model(self, device):
        if self.model is not None:
            return True
        if self._dead:
            return False
        t0 = time.time()
        free, _ = torch.cuda.mem_get_info(device)
        if free < self.min_free_vram:
            self._dead = True
            self._warn_once("vram", "DISABLED: only %.1f GiB free VRAM (< %.1f needed)"
                            % (free / (1 << 30), self.min_free_vram / (1 << 30)))
            return False
        from safetensors.torch import load_file
        from sglang.srt.dspark_draft import DSparkDraftModel
        model = DSparkDraftModel(self.model_dir, torch_dtype=torch.bfloat16)
        sd = load_file(os.path.join(self.model_dir, "model.safetensors"))
        model.load_weights(sd.items())
        del sd
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        g = self.gamma_env + 1 if self.gamma_env > 0 else model.cfg.block_size
        self.G = max(2, min(g, model.cfg.block_size))
        self.hist = [0] * (self.G + 1)
        self._load_secs = time.time() - t0
        free2, _ = torch.cuda.mem_get_info(device)
        print("[DSPARK-SERVE] LOADED draft %s in %.1fs on %s (G=%d min_ctx=%d window=%d "
              "report_every=%d aux_graph=%d) vram_free %.1f->%.1f GiB"
              % (self.model_dir, self._load_secs, device, self.G, self.min_ctx,
                 self.max_anchors, self.report_every, int(self.aux_graph),
                 free / (1 << 30), free2 / (1 << 30)), flush=True)
        return True

    # -------------------------------------------------------------------- prefill seeding
    def _seed_extend(self, input_ids, forward_batch, aux):
        """[DSPARK-AUXG] Seed per-rid draft ctx from EXTEND-forward aux (prompt window).
        Mirrors the Phase-4 shadow _on_extend: last <=max_anchors rows per req segment,
        continuity-checked; a mid-window chunk gap restarts the ctx from the tail (the draft
        was never evaluated on holes)."""
        t0 = time.perf_counter()
        if not self._ensure_model(aux[0].device):
            return
        rids = getattr(forward_batch, "rids", None)
        if not rids:
            return
        esl = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if esl is None:
            if len(rids) == 1:
                esl = [int(input_ids.numel())]
            else:
                return
        pos_t = getattr(forward_batch, "positions", None)
        if pos_t is None or pos_t.numel() < 1:
            return
        G = self.G or 8
        off = 0
        with torch.no_grad():
            for i, rid in enumerate(rids):
                t = int(esl[i])
                if t <= 0:
                    continue
                pos0 = int(pos_t[off].item())
                st = self._states.get(rid)
                if st is None or pos0 != st.expected_next_pos:
                    st = self._states[rid] = _ServeState(rid, pos0)
                st.last_seen = self._steps
                if st.frozen:
                    off += t
                    continue
                if pos0 + t + G >= self.model.cfg.max_rope_positions:
                    st.frozen = True
                    off += t
                    continue
                tail = min(t, self.max_anchors)
                lo = t - tail
                if lo > 0 and st.n > 0:
                    # dropping the chunk head would leave a HOLE between old rows and the
                    # tail — restart the ctx from the tail (shadow behavior).
                    st.n = 0
                    st.start_pos = pos0 + lo
                aux_cat = torch.cat(
                    [a[off + lo: off + t] for a in aux], dim=-1).to(self.model.dtype)
                rows = self.model.project_target_hidden(aux_cat)
                positions = torch.arange(pos0 + lo, pos0 + t,
                                         device=rows.device, dtype=torch.long)
                kv = self.model.build_ctx_kv(rows, positions)
                self._append_rows(st, kv, tail)
                st.expected_next_pos = pos0 + t
                st.next_chain = None
                self.seeds += 1
                off += t
        self.seed_ms_sum += (time.perf_counter() - t0) * 1000.0

    # -------------------------------------------------------------------- injection (step start)
    def override_proposals(self, batch, dn, req_drafts, mask):
        """Overwrite draft_token[1:dn] + the chain mask with the DSpark chain for reqs that have
        a ready chain. Keep ngram's anchor (draft_token[0]) + all shape invariants (count = bs*dn)."""
        self._t_step = time.perf_counter()
        if self._dead or self.model is None:
            return req_drafts, mask
        reqs = getattr(batch, "reqs", None)
        if not reqs:
            return req_drafts, mask
        bs = len(reqs)
        ready = []
        for i, req in enumerate(reqs):
            st = self._states.get(getattr(req, "rid", None))
            if st is not None and st.next_chain:
                ready.append((i, st))
        self.inj_total += bs
        if not ready:
            return req_drafts, mask
        req_drafts = np.array(req_drafts, copy=True)
        mask = np.array(mask, copy=True)
        mask3 = mask.reshape(bs, dn, dn)
        tril = np.tril(np.ones((dn, dn), dtype=mask.dtype))
        for i, st in ready:
            props = st.next_chain
            st.next_chain = None                 # consume (a fresh chain is drafted each verify)
            base = i * dn
            m = min(len(props), dn - 1)
            for j in range(m):
                req_drafts[base + 1 + j] = int(props[j])
            mask3[i] = tril                       # full linear chain => all props verified
            self.inj_reqs += 1
            self.anchor_n += 1
            if st.chain_anchor is not None and int(req_drafts[base]) == int(st.chain_anchor):
                self.anchor_ok += 1
        return req_drafts, mask

    # -------------------------------------------------------------------- post-verify (step end)
    def on_verify(self, model_worker_batch, verify_input, accept_lens, dn, logits_output=None):
        """Append the committed tokens' aux to each req's draft ctx-KV, then draft the next chain.
        accept_lens[i] = accept_length_i + 1 = committed tokens this step for req i.
        Aux source: [DSPARK-AUXG] logits_output.hidden_states (cat(aux), FULL capture — valid
        under graph replay AND eager fallback), else the eager FWD-hook stash."""
        try:
            if self._dead or not self.enabled:
                return
            reqs = getattr(model_worker_batch, "reqs", None)
            if not reqs:
                return
            bs = len(reqs)
            if self.aux_graph:
                hs = getattr(logits_output, "hidden_states", None)
                if hs is None:
                    self.hs_none += 1
                    self._warn_once("hsnone", "graph mode but logits_output.hidden_states is "
                                    "None — FULL capture not effective? (counting; no ctx update)")
                    return
                if int(hs.shape[0]) != bs * dn:
                    self.skips_ntok += 1
                    return
                aux_cat_full = hs                       # [bs*dn, 30720] already cat'ed
            else:
                aux = self._verify_aux
                self._verify_aux = None
                if aux is None:
                    return
                if self._verify_ntok != bs * dn:
                    self.skips_ntok += 1
                    return  # aux/verify shape mismatch (graphed/cold) — skip, stay correct
                aux_cat_full = None                     # cat lazily below
            device = (aux_cat_full.device if aux_cat_full is not None else aux[0].device)
            if not self._ensure_model(device):
                return
            sl = model_worker_batch.seq_lens.detach().to("cpu", non_blocking=False).tolist()
            al = accept_lens.tolist() if hasattr(accept_lens, "tolist") else list(accept_lens)
            vid = verify_input._overlap_verified_id.detach().to(
                "cpu", non_blocking=False).tolist()
            with torch.no_grad():
                if aux_cat_full is None:
                    aux_cat_full = torch.cat([a for a in aux], dim=-1)   # [bs*dn, 30720]
                for i, req in enumerate(reqs):
                    acc = int(al[i])                            # accept_length+1
                    if acc < 1:
                        continue
                    rid = getattr(req, "rid", None)
                    sl_i = int(sl[i])
                    st = self._states.get(rid)
                    if st is None or sl_i != st.expected_next_pos:
                        # fresh request OR discontinuity (abort / radix jump) => cold restart
                        st = self._states[rid] = _ServeState(rid, sl_i)
                    st.last_seen = self._steps
                    if st.frozen:
                        continue
                    # 1) append the committed rows' aux (positions sl_i .. sl_i+acc-1)
                    base = i * dn
                    rows = aux_cat_full[base:base + acc].to(self.model.dtype)
                    ctx = self.model.project_target_hidden(rows)
                    positions = torch.arange(sl_i, sl_i + acc, device=device, dtype=torch.long)
                    kv = self.model.build_ctx_kv(ctx, positions)
                    self._append_rows(st, kv, acc)
                    st.expected_next_pos = sl_i + acc
                    # 2) draft the NEXT chain anchored at the bonus at position sl_i+acc
                    anchor = int(vid[i])
                    p_b = sl_i + acc
                    if (st.n >= self.min_ctx
                            and p_b + self.G < self.model.cfg.max_rope_positions):
                        st.next_chain = self._draft_props(st, anchor, p_b)
                        st.chain_anchor = anchor
                    else:
                        st.next_chain = None
                    # telemetry: real acceptance from the verify
                    self.acc_sum += acc
                    self.acc_n += 1
                    if 0 <= acc <= self.G:
                        self.hist[acc] += 1
                self._steps += 1
                if self._t_step is not None:
                    dt = (time.perf_counter() - self._t_step) * 1000.0
                    self._t_step = None
                    self.step_ms_sum += dt
                    self.step_ms_n += 1
                    if dt > self.step_ms_max:
                        self.step_ms_max = dt
                if self._steps % 256 == 0:
                    self._evict()
                if self.acc_n and self.acc_n % self.report_every == 0:
                    self._report()
        except Exception as e:
            self.disable("on_verify", e)

    # -------------------------------------------------------------------- ctx buffers / drafting
    def _append_rows(self, st, kv, nrows):
        m = self.model
        dev, dt = kv[0][0].device, kv[0][0].dtype
        nl = len(m.layers)
        if st.k_bufs is None:
            kvh, hd = kv[0][0].shape[-2], kv[0][0].shape[-1]
            st.k_bufs = [torch.empty(self.cap, kvh, hd, device=dev, dtype=dt)
                         for _ in range(nl)]
            st.v_bufs = [torch.empty(self.cap, kvh, hd, device=dev, dtype=dt)
                         for _ in range(nl)]
        if st.n + nrows > self.cap:
            keep = min(st.n, max(0, self.max_anchors - nrows))
            off = st.n - keep
            for li in range(nl):
                st.k_bufs[li][:keep] = st.k_bufs[li][off:st.n].clone()
                st.v_bufs[li][:keep] = st.v_bufs[li][off:st.n].clone()
            st.start_pos += off
            st.n = keep
        for li in range(nl):
            st.k_bufs[li][st.n:st.n + nrows] = kv[li][0]
            st.v_bufs[li][st.n:st.n + nrows] = kv[li][1]
        st.n += nrows

    def _draft_props(self, st, anchor_tok, p):
        t0 = time.perf_counter()
        m, G = self.model, self.G
        dev = st.k_bufs[0].device
        ids = torch.full((G,), m.mask_id, dtype=torch.long, device=dev)
        ids[0] = anchor_tok
        bpos = torch.arange(p, p + G, device=dev, dtype=torch.long)
        ctx_kv = [(st.k_bufs[i], st.v_bufs[i]) for i in range(len(m.layers))]
        lo = max(0, st.n - self.max_anchors)
        hidden = m.block_forward(ids, bpos, ctx_kv, ctx_len=st.n, ctx_lo=lo)
        logits = m.base_logits(hidden)
        sampled = m.run_markov_block(logits, anchor_tok)      # full-block infill markov chain
        self.drafts += 1
        self.draft_ms_sum += (time.perf_counter() - t0) * 1000.0
        return sampled[1:G]                                    # props for positions p+1..p+G-1

    def _evict(self):
        stale = [rid for rid, st in self._states.items()
                 if self._steps - st.last_seen > 1024]
        for rid in stale:
            del self._states[rid]

    def _fmt(self, xs, n=3):
        return "[" + ",".join(("%%.%df" % n) % x for x in xs) + "]"

    def _report(self):
        tau = self.acc_sum / max(1, self.acc_n)
        inj = self.inj_reqs / max(1, self.inj_total)
        print("[DSPARK-SERVE] REPORT verify_steps=%d tau_live=%.3f hist=%s inject_rate=%.3f "
              "anchor_ok=%.3f drafts=%d draft_ms_avg=%.2f step_ms_avg=%.1f step_ms_max=%.1f "
              "seeds=%d seed_ms_avg=%.1f rids=%d skips_ntok=%d hs_none=%d mode=%s load_s=%.1f"
              % (self.acc_n, tau, self.hist, inj,
                 self.anchor_ok / max(1, self.anchor_n),
                 self.drafts, self.draft_ms_sum / max(1, self.drafts),
                 self.step_ms_sum / max(1, self.step_ms_n), self.step_ms_max,
                 self.seeds, self.seed_ms_sum / max(1, self.seeds),
                 len(self._states), self.skips_ntok, self.hs_none,
                 ("graph" if self.aux_graph else "eager"),
                 self._load_secs or -1.0), flush=True)


DSPARK_SERVE = _DsparkServe()
