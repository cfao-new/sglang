# [SYNC-V0515 STUB] BCG never enabled on this fork; inert stand-ins.
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (  # noqa: F401
    is_in_breakable_cuda_graph,
)

def eager_on_graph(*_a, **_k):
    def _deco(fn):
        return fn
    return _deco
