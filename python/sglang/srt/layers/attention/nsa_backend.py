# [SYNC-DSAB] router shim: selects the attention-backend lineage.
#   KT_DSA_BACKEND_V0515=1 -> dsa_backend (synced sglang v0.5.15 lineage)
#   else                   -> nsa_backend_legacy (the weeks-proven fork file)
# One-env rollback; both modules are complete and independent.
import os
import logging

_rlog = logging.getLogger(__name__)

if os.environ.get("KT_DSA_BACKEND_V0515", "0") == "1":
    _rlog.warning("[SYNC-DSAB-ROUTE] attention backend lineage -> v0.5.15 dsa_backend")
    from sglang.srt.layers.attention.dsa_backend import *  # noqa: F401,F403
    from sglang.srt.layers.attention.dsa_backend import (  # noqa: F401
        DeepseekSparseAttnBackend,
        DeepseekSparseAttnMultiStepBackend,
        DSAFlashMLAMetadata,
        DSAIndexerMetadata,
        DSAMetadata,
        NativeSparseAttnBackend,
        NativeSparseAttnMultiStepBackend,
        NSAFlashMLAMetadata,
        NSAIndexerMetadata,
        NSAMetadata,
    )
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import (  # noqa: F401
        TopkTransformMethod,
    )
else:
    _rlog.warning("[SYNC-DSAB-ROUTE] attention backend lineage -> legacy fork nsa_backend")
    from sglang.srt.layers.attention.nsa_backend_legacy import *  # noqa: F401,F403
    from sglang.srt.layers.attention.nsa_backend_legacy import (  # noqa: F401
        NativeSparseAttnBackend,
        NativeSparseAttnMultiStepBackend,
        NSAFlashMLAMetadata,
        NSAIndexerMetadata,
        NSAMetadata,
        TopkTransformMethod,
    )
