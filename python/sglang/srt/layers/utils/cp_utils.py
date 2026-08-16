# [SYNC-V0515 STUB] context-parallel helpers. This fork serves TP1 attention with NO context
# parallelism (runtime_context shim pins attn_cp_size=1), so these paths are unreachable.
# Loud-fail stand-ins replace the upstream implementations (which need memory_pool.KVWriteLoc,
# a class this fork's memory pool predates).
def cp_all_gather_rerange_output(*_a, **_k):
    raise RuntimeError("[SYNC-V0515] CP path invoked but context parallelism is not enabled on this fork")

def get_cp_padding_align_size(*_a, **_k):
    raise RuntimeError("[SYNC-V0515] CP path invoked but context parallelism is not enabled on this fork")


def cp_split_and_rebuild_position(*args, **kwargs):  # [SYNC-DSAB] loud-fail stub
    # Only reachable on context-parallel / trtllm paths; cp_size==1 here.
    raise NotImplementedError(
        "[SYNC-DSAB] cp_split_and_rebuild_position called but context-parallel is stubbed (cp_size=1)"
    )
