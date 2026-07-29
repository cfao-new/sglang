"""[DSPARK-HDUMP] env-gated target aux-hidden dumper for DSpark/DFlash draft training.

Enabled by KT_DSPARK_HDUMP=1. Appends fixed-size records to /root/f2/dspark/hdump.bin:
    int32 LE token_id | 6*6144 bf16 raw bytes = 5 ctx aux (layer-output order [8,23,39,55,70])
    + the FINAL post-norm hidden (6th slice, F6).
Record size = 4 + 6*6144*2 = 73732 bytes. Hard cap 500 MB then self-disable.

Collection contract: NON-SPEC boot, cuda graphs DISABLED, bs=1. Under plain decode each forward
processes exactly the last committed token t, so (input_id, hidden rows) == (t, hiddens at t's
position) — exactly what the drafting harness needs. Prefill rows are captured too (F4). Spec
verify forwards (draft positions, uncommitted tokens) are skipped via the spec_info guard.
"""
import os
import struct
import threading


class _DsparkHdump:
    LAYER_IDS = (8, 23, 39, 55, 70)  # target layer OUTPUTS to capture (ctx aux, 5 slices)
    N_SLICES = len(LAYER_IDS) + 1    # + FINAL post-norm hidden (6th slice, F6)
    HIDDEN = 6144
    OUT_PATH = "/root/f2/dspark/hdump.bin"
    MAX_BYTES = 500 * 1024 * 1024    # hard cap (F4), then self-disable
    FLUSH_EVERY = 1024 * 1024        # ~14 records (73732 B each); bounds tail loss on service stop

    def __init__(self):
        self.enabled = os.environ.get("KT_DSPARK_HDUMP", "0") == "1"
        # sglang layers_to_capture convention: id+1 captures hidden+residual at the TOP of
        # layer id+1 == the OUTPUT of layer id (see set_eagle3_layers_to_capture).
        self.layers_to_capture_plus1 = [i + 1 for i in self.LAYER_IDS]
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._fh = None
        self._written = 0
        self._dead = False
        self._warned = set()
        self._last_seqlen = None  # stream-boundary detection (F5: discontinuity cur != last + t)

    def _warn_once(self, key, msg):
        if key not in self._warned:
            self._warned.add(key)
            print("[DSPARK-HDUMP] " + msg, flush=True)

    def on_forward(self, input_ids, forward_batch, aux_hidden_states, final_hidden):
        """Dump if eligible. ALWAYS returns None so logits_processor sees aux=None and the
        downstream non-spec path is byte-identical to an unpatched boot. `final_hidden` is the
        final post-norm hidden that feeds logits_processor (F6, recorded as the 6th slice)."""
        try:
            self._maybe_record(input_ids, forward_batch, aux_hidden_states, final_hidden)
        except Exception as e:  # never let instrumentation kill the scheduler
            self._dead = True
            self._warn_once("err", "disabled after error: %r" % (e,))
        return None

    def _maybe_record(self, input_ids, forward_batch, aux, final_hidden):
        import torch
        if self._dead or aux is None or len(aux) != len(self.LAYER_IDS):
            return
        if final_hidden is None:
            return  # F6 needs the final post-norm hidden as the 6th slice
        if torch.cuda.is_current_stream_capturing():
            return  # no file I/O / sync inside cuda-graph capture
        if getattr(forward_batch, "spec_info", None) is not None:
            self._warn_once(
                "spec",
                "spec_info present -- spec verify processes DRAFT (uncommitted) positions; "
                "collection requires a NON-SPEC boot. Skipping.",
            )
            return
        if getattr(forward_batch, "batch_size", 0) != 1:
            return  # bs=1 only
        t = int(input_ids.numel())
        if t < 1 or t > 4096:
            return  # plain decode (t==1) + prefill rows (t=prompt_len); F4 captures prefill too
        ids = input_ids.reshape(-1).to(torch.int32).cpu()
        # 6 slices per row: the 5 ctx aux hiddens then the FINAL post-norm hidden (F6).
        feats = torch.cat(
            [a.reshape(t, -1).to(torch.bfloat16) for a in aux]
            + [final_hidden.reshape(t, -1).to(torch.bfloat16)], dim=-1
        )
        if feats.shape[1] != self.N_SLICES * self.HIDDEN:
            self._dead = True
            self._warn_once("shape", "unexpected feat shape %s -- disabled" % (tuple(feats.shape),))
            return
        rows = feats.cpu().contiguous().view(torch.int16).numpy()
        # stream-boundary sentinel (F5, discontinuity rule): under controlled bs=1 sequential
        # collection, a continued stream satisfies cur_seqlen == last_seqlen + t (t = tokens this
        # forward). ANY other value (new request, or a watchdog bs=2 gap that skipped forwards)
        # is a discontinuity -> emit a sentinel record BEFORE the new rows so the harness splits.
        cur_seqlen = None
        try:
            sl = getattr(forward_batch, "seq_lens", None)
            if sl is not None:
                cur_seqlen = int(sl.reshape(-1)[0].item())
        except Exception:
            cur_seqlen = None
        with self._lock:
            if self._dead:
                return
            if (cur_seqlen is not None and self._last_seqlen is not None
                    and cur_seqlen != self._last_seqlen + t):
                self._buf += struct.pack("<i", -1)
                self._buf += bytes(2 * self.N_SLICES * self.HIDDEN)
            if cur_seqlen is not None:
                self._last_seqlen = cur_seqlen
            for k in range(t):
                self._buf += struct.pack("<i", int(ids[k]))
                self._buf += rows[k].tobytes()
            if len(self._buf) >= self.FLUSH_EVERY:
                self._flush_locked()

    def _flush_locked(self):
        if self._fh is None:
            os.makedirs(os.path.dirname(self.OUT_PATH), exist_ok=True)
            self._fh = open(self.OUT_PATH, "ab")
            self._written = self._fh.tell()  # cap counts pre-existing bytes
        self._fh.write(self._buf)
        self._fh.flush()
        self._written += len(self._buf)
        self._buf = bytearray()
        if self._written >= self.MAX_BYTES:
            self._dead = True
            try:
                self._fh.close()
            finally:
                self._fh = None
            self._warn_once("cap", "200MB cap reached (%d bytes) -- self-disabled" % self._written)


DSPARK_HDUMP = _DsparkHdump()
