"""[DSPARK-SHADOW] env-gated DSpark shadow-mode observer (DSPARK Phase 3+4).

Enabled by KT_DSPARK_SHADOW=1 on an EAGER boot (--disable-cuda-graph): under graph replay
the model's python forward never runs (model_runner.py forward_decode replay branch), so
this hook only observes eager steps. It measures LIVE-TRAFFIC draft acceptance with ZERO
effect on served outputs: aux is consumed (None passed downstream, hdump contract), engine
tensors are never mutated, draft math runs under torch.no_grad(), and any internal error
permanently self-disables the observer.

Drafting arm: INFILL/gamma-8 (Phase-1 F19 adjudication, tau_TF=3.475): at a decode step
that processes committed token t at position p, ctx = projected target aux features of
positions < p (the anchor's own hidden EXCLUDED — appended only after drafting), block =
[t, mask x (G-1)] at positions p..p+G-1, full-block markov chain seeded with t; proposals
= rows 1..G-1 for positions p+1..p+G-1; scored later against the tokens the target
actually commits (they arrive as input_ids of the next decode forwards). accepted len =
consecutive prefix matches + 1 bonus (compute_dflash_correct_drafts_and_bonus rule).
"""
import os
import threading
import time
from collections import deque

import torch

_TRUE = ("1", "true", "True")


class _Block:
    __slots__ = ("anchor_pos", "props_on", "props_off", "conf", "truths")

    def __init__(self, anchor_pos, props_on, props_off, conf):
        self.anchor_pos = anchor_pos
        self.props_on = props_on
        self.props_off = props_off
        self.conf = conf
        self.truths = []


class _ReqState:
    __slots__ = ("rid", "start_pos", "n", "expected_next_pos", "decode_steps",
                 "k_bufs", "v_bufs", "pending", "last_seen", "frozen")

    def __init__(self, rid, start_pos):
        self.rid = rid
        self.start_pos = start_pos          # absolute position of buffer row 0
        self.n = 0                          # valid rows in the buffers
        self.expected_next_pos = start_pos  # continuity sentinel (harness F5 analog)
        self.decode_steps = 0
        self.k_bufs = None                  # per-layer [CAP, kv_heads, head_dim]
        self.v_bufs = None
        self.pending = deque()
        self.last_seen = 0
        self.frozen = False                 # rope-range exceeded => stop observing rid


class _DsparkShadow:
    LAYER_IDS = (8, 23, 39, 55, 70)        # target layer OUTPUTS consumed by the draft fc

    def __init__(self):
        self.enabled = os.environ.get("KT_DSPARK_SHADOW", "0") in _TRUE
        # sglang layers_to_capture convention: id+1 captures the OUTPUT of layer id.
        self.layers_to_capture_plus1 = [i + 1 for i in self.LAYER_IDS]
        self.K = max(1, int(os.environ.get("KT_DSPARK_SHADOW_K", "4")))
        self.report_every = max(1, int(os.environ.get("KT_DSPARK_SHADOW_REPORT_EVERY", "50")))
        self.model_dir = os.environ.get("KT_DSPARK_SHADOW_MODEL",
                                        "/opt/llm/models/GLM-5.2-speculator.dspark")
        self.max_anchors = max(64, int(os.environ.get("KT_DSPARK_SHADOW_MAX_ANCHORS", "1024")))
        self.min_ctx = max(1, int(os.environ.get("KT_DSPARK_SHADOW_MIN_CTX", "8")))
        self.cap = self.max_anchors + 256   # buffer slack; compaction keeps the last window
        self.pending_cap = 4
        self.min_free_vram = 10 * (1 << 30)

        self.model = None
        self.G = None                       # set at load: min(env gamma, checkpoint block_size)
        self._dead = False
        self._lock = threading.Lock()
        self._warned = set()
        self._states = {}
        self._steps = 0
        self._load_secs = None

        # stats (sized at load when G is known)
        self.blocks = 0
        self.acc_sum = 0
        self.off_acc_sum = 0
        self.hist = None
        self.prefix_hits = self.prefix_n = self.raw_hits = None
        self.off_prefix_hits = None
        self.conf_sum = self.conf_hit = self.conf_n = None
        self.anchor_diag_ok = 0
        self.anchor_diag_n = 0
        self.drafts = 0
        self.draft_ms_sum = 0.0
        self.append_ms_sum = 0.0
        self.append_ms_n = 0
        self.appends = 0
        self.unscored = 0
        self.skipped_bs = 0
        self.skipped_spec = 0

    # ------------------------------------------------------------------ plumbing
    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            print("[DSPARK-SHADOW] " + msg, flush=True)

    def on_forward(self, input_ids, forward_batch, aux_hidden_states, final_hidden):
        """ALWAYS returns None so the caller passes aux=None to logits_processor and the
        serving path is byte-identical to an unpatched boot (hdump contract)."""
        try:
            self._observe(input_ids, forward_batch, aux_hidden_states)
        except Exception as e:  # never let instrumentation kill the scheduler
            self._dead = True
            self._warn_once("err", "DISABLED after error: %r" % (e,))
        return None

    def _observe(self, input_ids, forward_batch, aux):
        if self._dead or not self.enabled:
            return
        if aux is None or len(aux) != len(self.LAYER_IDS):
            return
        if torch.cuda.is_current_stream_capturing():
            return  # defense-in-depth; the shadow boot is eager anyway
        if getattr(forward_batch, "spec_info", None) is not None:
            self.skipped_spec += 1
            self._warn_once("spec", "spec_info present — shadow requires a NON-SPEC boot; skipping")
            return
        if getattr(forward_batch, "batch_size", 0) != 1:
            # bs>1 windows are skipped by design; the per-rid position-continuity check
            # detects the resulting gap and resets that rid when it returns to bs=1.
            self.skipped_bs += 1
            return
        t = int(input_ids.numel())
        if t < 1 or t > 65536:
            return
        rids = getattr(forward_batch, "rids", None)
        if rids:
            rid = rids[0]
        else:
            rid = "pool%d" % int(forward_batch.req_pool_indices.reshape(-1)[0].item())
        pos_t = getattr(forward_batch, "positions", None)
        if pos_t is None or pos_t.numel() < 1:
            return
        pos0 = int(pos_t.reshape(-1)[0].item())

        with torch.no_grad():
            if not self._ensure_model(aux[0].device):
                return
            self._steps += 1
            st = self._states.get(rid)
            if t == 1:
                tok = int(input_ids.reshape(-1)[0].item())
                self._on_decode(rid, st, tok, pos0, aux)
            else:
                self._on_extend(rid, st, pos0, t, aux)
        if self._steps % 256 == 0:
            self._evict()

    # ------------------------------------------------------------------ model load
    def _ensure_model(self, device):
        if self.model is not None:
            return True
        if self._dead:
            return False
        t0 = time.time()
        free, total = torch.cuda.mem_get_info(device)
        if free < self.min_free_vram:
            self._dead = True
            self._warn_once("vram", "DISABLED: only %.1f GiB free VRAM (< %.1f GiB needed "
                            "for the 7.6 GB draft)" % (free / (1 << 30),
                                                       self.min_free_vram / (1 << 30)))
            return False
        from safetensors.torch import load_file
        from sglang.srt.dspark_draft import DSparkDraftModel
        model = DSparkDraftModel(self.model_dir, torch_dtype=torch.bfloat16)
        sd = load_file(os.path.join(self.model_dir, "model.safetensors"))  # CPU first
        model.load_weights(sd.items())
        del sd
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        g_env = int(os.environ.get("KT_DSPARK_SHADOW_GAMMA", "0")) or model.cfg.block_size
        self.G = max(2, min(g_env, model.cfg.block_size))  # never exceed the training block
        np1 = self.G - 1
        self.hist = [0] * self.G                      # matched = 0..G-1
        self.prefix_hits = [0] * np1
        self.prefix_n = [0] * np1
        self.raw_hits = [0] * np1
        self.off_prefix_hits = [0] * np1
        self.conf_sum = [0.0] * np1
        self.conf_hit = [0] * np1
        self.conf_n = [0] * np1
        self._load_secs = time.time() - t0
        free2, _ = torch.cuda.mem_get_info(device)
        print("[DSPARK-SHADOW] LOADED draft %s in %.1fs on %s (G=%d K=%d max_anchors=%d "
              "min_ctx=%d report_every=%d) vram_free %.1f->%.1f GiB"
              % (self.model_dir, self._load_secs, device, self.G, self.K,
                 self.max_anchors, self.min_ctx, self.report_every,
                 free / (1 << 30), free2 / (1 << 30)), flush=True)
        return True

    # ------------------------------------------------------------------ per-forward paths
    def _on_extend(self, rid, st, pos0, t, aux):
        if st is None or pos0 != st.expected_next_pos:
            if st is not None:
                self._finalize_all(st, "reset-extend")
            st = self._states[rid] = _ReqState(rid, pos0)
        st.last_seen = self._steps
        if st.frozen:
            return
        if pos0 + t + self.G >= self.model.cfg.max_rope_positions:
            st.frozen = True
            self._warn_once("rope", "rid beyond draft rope range (%d) — frozen"
                            % self.model.cfg.max_rope_positions)
            return
        tail = min(t, self.max_anchors)
        lo = t - tail
        if lo > 0 and st.n > 0:
            # dropping the chunk head would leave a HOLE between old rows and the tail;
            # the draft was never evaluated on holes — restart the ctx from the tail.
            st.n = 0
            st.start_pos = pos0 + lo
        aux_cat = torch.cat([a.reshape(t, -1)[lo:] for a in aux], dim=-1).to(self.model.dtype)
        rows = self.model.project_target_hidden(aux_cat)
        positions = torch.arange(pos0 + lo, pos0 + t, device=rows.device, dtype=torch.long)
        kv = self.model.build_ctx_kv(rows, positions)
        self._append_rows(st, kv, tail)
        st.expected_next_pos = pos0 + t

    def _on_decode(self, rid, st, tok, p, aux):
        if st is None:
            st = self._states[rid] = _ReqState(rid, p)
        elif p != st.expected_next_pos:
            self._finalize_all(st, "gap")
            st = self._states[rid] = _ReqState(rid, p)
        st.last_seen = self._steps
        if st.frozen:
            return
        if p + self.G >= self.model.cfg.max_rope_positions:
            st.frozen = True
            return

        # 1) delayed scoring: this committed token is truth for pending blocks
        done = []
        for blk in st.pending:
            if p == blk.anchor_pos + 1 + len(blk.truths):
                blk.truths.append(tok)
                if len(blk.truths) == self.G - 1:
                    done.append(blk)
        for blk in done:
            st.pending.remove(blk)
            self._score(blk)

        # 2) draft every K-th decode step, BEFORE appending this row (harness D2: the
        #    anchor's own hidden is excluded from ctx)
        st.decode_steps += 1
        if (st.n >= self.min_ctx and st.decode_steps % self.K == 0
                and len(st.pending) < self.pending_cap):
            self._draft(st, tok, p)

        # 3) append this committed token's ctx row for future drafts
        t0 = time.perf_counter()
        aux_cat = torch.cat([a.reshape(1, -1) for a in aux], dim=-1).to(self.model.dtype)
        row = self.model.project_target_hidden(aux_cat)
        pos = torch.tensor([p], device=row.device, dtype=torch.long)
        kv = self.model.build_ctx_kv(row, pos)
        self._append_rows(st, kv, 1)
        st.expected_next_pos = p + 1
        self.appends += 1
        if self.appends % 32 == 0:  # sampled; launch-side wall time (no cuda sync)
            self.append_ms_sum += (time.perf_counter() - t0) * 1000.0
            self.append_ms_n += 1

    # ------------------------------------------------------------------ ctx buffers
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
            for i in range(nl):
                st.k_bufs[i][:keep] = st.k_bufs[i][off:st.n].clone()
                st.v_bufs[i][:keep] = st.v_bufs[i][off:st.n].clone()
            st.start_pos += off
            st.n = keep
        for i in range(nl):
            st.k_bufs[i][st.n:st.n + nrows] = kv[i][0]
            st.v_bufs[i][st.n:st.n + nrows] = kv[i][1]
        st.n += nrows

    # ------------------------------------------------------------------ drafting
    def _draft(self, st, anchor_tok, p):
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
        sampled = m.run_markov_block(logits, anchor_tok)   # full-block infill markov chain
        props_on = sampled[1:G]
        props_off = logits[1:G].argmax(-1).tolist()
        conf = None
        if m.confidence_head is not None:
            prevs = torch.tensor([sampled[0]] + props_on[:-1], dtype=torch.long, device=dev)
            c = m.confidence(hidden[1:G], prevs)
            if c is not None:
                conf = c.float().cpu().tolist()
        self.anchor_diag_n += 1
        self.anchor_diag_ok += int(sampled[0] == anchor_tok)
        st.pending.append(_Block(p, props_on, props_off, conf))
        self.drafts += 1
        self.draft_ms_sum += (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------ scoring / report
    def _score(self, blk):
        K = len(blk.truths)
        if K == 0:
            self.unscored += 1
            return
        with self._lock:
            matched, broken = 0, False
            for k in range(K):
                hit = blk.props_on[k] == blk.truths[k]
                self.raw_hits[k] += int(hit)
                self.prefix_n[k] += 1
                if not broken and hit:
                    matched += 1
                    self.prefix_hits[k] += 1
                elif not broken:
                    broken = True
                if blk.conf is not None:
                    self.conf_sum[k] += float(blk.conf[k])
                    self.conf_hit[k] += int(hit)
                    self.conf_n[k] += 1
            off_matched = 0
            for k in range(K):
                if blk.props_off[k] == blk.truths[k]:
                    off_matched += 1
                    self.off_prefix_hits[k] += 1
                else:
                    break
            self.blocks += 1
            self.acc_sum += matched + 1        # + bonus (verify rule)
            self.off_acc_sum += off_matched + 1
            self.hist[matched] += 1
            if self.blocks % self.report_every == 0:
                self._report()

    def _finalize_all(self, st, reason):
        while st.pending:
            self._score(st.pending.popleft())
        st.k_bufs = None
        st.v_bufs = None
        st.n = 0

    def _evict(self):
        stale = [rid for rid, st in self._states.items()
                 if self._steps - st.last_seen > 2048]
        for rid in stale:
            self._finalize_all(self._states[rid], "evict")
            del self._states[rid]

    def _fmt(self, xs, n=3):
        return "[" + ",".join(("%%.%df" % n) % x for x in xs) + "]"

    def _report(self):
        b = max(1, self.blocks)
        tau_on = self.acc_sum / b
        tau_off = self.off_acc_sum / b
        prefix = [h / n if n else 0.0 for h, n in zip(self.prefix_hits, self.prefix_n)]
        raw = [h / n if n else 0.0 for h, n in zip(self.raw_hits, self.prefix_n)]
        offp = [h / n if n else 0.0 for h, n in zip(self.off_prefix_hits, self.prefix_n)]
        print("[DSPARK-SHADOW] REPORT blocks=%d drafts=%d steps=%d tau_on=%.3f tau_off=%.3f "
              "hist=%s anchor_ok=%.3f draft_ms_avg=%.2f append_ms_sampled=%.2f "
              "rids_active=%d unscored=%d skipped_bs=%d skipped_spec=%d load_s=%.1f"
              % (self.blocks, self.drafts, self._steps, tau_on, tau_off, self.hist,
                 (self.anchor_diag_ok / max(1, self.anchor_diag_n)),
                 self.draft_ms_sum / max(1, self.drafts),
                 self.append_ms_sum / max(1, self.append_ms_n),
                 len(self._states), self.unscored, self.skipped_bs, self.skipped_spec,
                 self._load_secs or -1.0), flush=True)
        print("[DSPARK-SHADOW] REPORT-POS prefix_on=%s raw_on=%s prefix_off=%s"
              % (self._fmt(prefix), self._fmt(raw), self._fmt(offp)), flush=True)
        if any(self.conf_n):
            cm = [s / n if n else 0.0 for s, n in zip(self.conf_sum, self.conf_n)]
            ch = [h / n if n else 0.0 for h, n in zip(self.conf_hit, self.conf_n)]
            print("[DSPARK-SHADOW] REPORT-CONF conf_mean=%s conf_hit_rate=%s"
                  % (self._fmt(cm), self._fmt(ch)), flush=True)


DSPARK_SHADOW = _DsparkShadow()
