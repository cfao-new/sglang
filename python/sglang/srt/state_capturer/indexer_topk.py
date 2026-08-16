# [SYNC-V0515 STUB] RL indexer-topk capture is not wired on this fork; PASS-THROUGH (must
# return the result — upstream call sites do `return maybe_capture_indexer_topk(...)`).
def maybe_capture_indexer_topk(layer_id, topk_result):
    return topk_result
