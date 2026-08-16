# [SYNC-V0515] re-export shim: the real indexer is sglang.srt.layers.attention.dsa.dsa_indexer
# (v0.5.15 lineage). Backup of the pre-sync module: nsa_indexer.py.presync-*
from sglang.srt.layers.attention.dsa.dsa_indexer import *  # noqa: F401,F403
from sglang.srt.layers.attention.dsa.dsa_indexer import (  # noqa: F401
    BaseIndexerMetadata,
    Indexer,
)
