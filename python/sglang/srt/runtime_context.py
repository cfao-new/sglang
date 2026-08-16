# [SYNC-V0515] compat shim for upstream runtime_context accessors (TP1, no CP/DP-attn).
from types import SimpleNamespace
from sglang.srt.server_args import get_global_server_args

_PARALLEL = SimpleNamespace(attn_cp_size=1, attn_cp_rank=0, attn_dp_rank=0, attn_tp_size=1, attn_tp_rank=0, tp_size=1, tp_rank=0)
_SA_DEFAULTS = {
    "dsa_paged_mqa_logits_backend": "auto",
    "dsa_topk_backend": "sgl-kernel",
    "enable_dsa_prefill_context_parallel": False,
    "dsa_prefill_cp_mode": None,
}

class _ServerArgsAdapter:
    def __init__(self, inner):
        self._inner = inner
    def __getattr__(self, name):
        try:
            return getattr(self._inner, name)
        except AttributeError:
            if name in _SA_DEFAULTS:
                return _SA_DEFAULTS[name]
            raise

def get_parallel():
    return _PARALLEL

def get_server_args():
    return _ServerArgsAdapter(get_global_server_args())
