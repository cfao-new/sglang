# Serving GLM-5.2 at scale: sparse attention, fp8 KV, and a CPU/GPU hybrid MoE

This fork carries the changes we made to serve **GLM-5.2** (Zhipu AI's 1M-context
MoE model) in production on a single H200-class GPU, with the ~230 of 256 experts
per layer that don't fit on the GPU streamed from CPU memory. Companion fork:
[cfao-new/ktransformers](https://github.com/cfao-new/ktransformers) (branch
`kt064-glm52`; the `kt-kernel` package this stack depends on for the CPU
expert path).

Everything below is live in production, not a benchmark-only branch. Numbers are
from our own canonical benchmark harness (fixed concurrency/context matrix,
fresh boots, salted prompts) unless stated otherwise.

## Why a CPU/GPU hybrid at all

GLM-5.2's routed experts don't fit in one GPU's VRAM at int4. The standard answer
(`kt-kernel`'s AMX/AVX-512 CPU expert path, already open source) keeps the
hot/frequent experts GPU-resident and streams the rest from host memory per
token. That gets you a working server. Everything here is about what it took to
make that server **fast and correct** under real, varied traffic rather than a
narrow benchmark profile.

## The wins

### 1. Native sparse attention, restored (+7 to +69% prefill, flatter decode curve)

GLM-5.2 is a genuine **DSA (DeepSeek Sparse Attention)** model: every layer
carries a trained-in indexer that scores prior tokens and selects roughly 2048
of them for actual attention. At long context this isn't an approximation
bolted on afterward -- it's what the checkpoint was trained to do, so it costs
no accuracy to use it.

Our sglang checkout had this orchestrator go silently dormant: an explicit
`--attention-backend` flag (set for unrelated prefill-tuning reasons) suppressed
the auto-detection that would otherwise route to it, so production had been
running **fully dense** attention for weeks with the indexer computing pure
dead weight. Nothing failed -- dense is the zero-error case sparse only
approximates -- so every quality gate passed regardless, and the capability was
just never turned on.

Restoring it meant syncing forward to upstream's newer DSA backend lineage
(TopK-V2 planning, a native sparse-indices fp8 decode kernel), fixing a JIT
toolchain gap (`cuobjdump` missing from a partial CUDA install), and building a
compatibility layer for our fork's KV-cache row layout and single-runner
process model, since the sparse decode kernel can only read one specific packed
byte layout.

Measured on our production config at full context:

| context | prefill | decode (conc.3) |
|---|---|---|
| 8k  | +8%  | parity |
| 32k | +7%  | +10%  |
| 64k | +24% | -- |
| 128k | +69% | -- |

Full battery clean at adoption: a 150-trial sampled correctness ladder,
needle-in-haystack recall at 48k and 200k tokens, a soak test, and client-abort
handling.

### 2. Native fp8 MLA decode + a 1.78x larger KV-cache pool

`sgl_kernel` ships an SM90-native fp8 MLA decode kernel
(`fwd_kvcache_mla_fp8`) that reads half the KV bytes per step with no
on-the-fly dequant -- but it was unreachable through our attention backend: the
write path asserted fp8 off, the buffer-width calculation was hardcoded to the
bf16 row size, and the kernel call never told it the cache was fp8. Three small,
self-disabling fixes later, fp8 KV decode works end to end and funds a KV-cache
pool **1.78x larger** (524,288 vs 294,912 tokens) at decode parity, with zero
measured quality regression.

### 3. Weight-staging overlap, and the two bugs that were quietly costing all of it

When a prefill batch is large enough, the engine takes a "full-GPU" shortcut:
promote all 256 experts onto the GPU for that layer instead of the normal
per-token hybrid dispatch. Promoting means staging ~5.4 GB/layer of
marlin-repacked weights from pinned host buffers to the GPU. We built an
overlap system (two alternating staging contexts) so layer N+1 stages while
layer N computes -- and then found two real bugs hiding inside it:

- **A VRAM-doubling leak.** An unconditional call meant for a different
  quantization format was allocating a *second* full 256-expert weight set as
  uninitialized memory on every layer swap. Scoping it to the format it was
  actually meant for recovered ~10 GiB.
- **A CPU-affinity leak that was silently costing every configuration ~8%
  decode throughput.** The weight-staging code pins the calling thread to a
  NUMA-local core for the duration of each write, and never released the pin.
  With both staging slots built at boot, the thread that issues every CUDA
  launch for the rest of the process's life was pinned to one core out of
  ~190, for the life of the process. Restoring the prior affinity mask on
  every exit path fixed it -- measured via a same-boot, single-variable
  control: **+8.6% / +7.7% decode at 8k/32k, prefill unaffected.** This also
  retired a belief held for weeks, that overlap traded prefill speed for
  decode speed -- it never did; this bug was the entire cost.

With both fixed, overlap is an unambiguous win: **+29% to +50% prefill**
across 8k-128k for an 11 GB VRAM cost, decode untouched.

### 4. Skip re-staging experts that are already on the GPU (+13.9% @ 8k prefill)

The staging path streamed all 256 experts from CPU stores on every full-GPU
pass, even though ~32 are already GPU-resident in the exact byte layout the
staging write produces (once weights are repacked to their final GPU format
during the write, rather than after). Device-to-device-copying the residents
instead of restreaming them cuts ~12.5% of the PCIe bytes moved -- the entire
bottleneck at short context, where prefill *is* the PCIe transfer.

Two earlier attempts at this were built, measured, and discarded before this
one shipped: per-expert copy launches regressed throughput 12-19% from driver
contention between the staging thread and the main thread; a batched version
fixed that but leaked temporary GPU allocations on fresh CUDA streams and
OOM'd production under sustained concurrent load a canonical benchmark run
caught within 35 minutes of shipping. The version here does one bulk tensor
copy per weight tensor with zero temporary allocation, verified bitwise
against live inference weights before and after adoption, and re-validated
crash-free under the exact concurrency/context matrix that caught the
previous version's leak.

**+13.1% prefill at 8k, parity at 32k/64k/128k.**

### 5. A silent correctness bug in expert deferral (protected_k)

The CPU expert path can defer a configurable number of an incoming token's
lowest-weight experts to the next pipeline stage, to overlap their compute
with the following layer. If that configured depth reaches the number of
experts routed per token, the selection math goes negative, gets clamped to
zero, and -- silently, with no error or warning -- the implementation switches
to a branch that defers **every** expert for that token and computes nothing
on time. The result isn't garbage; it's a layer's entire MoE contribution
shifted one layer downstream. The model stays coherent (it's still computing
*something*), but individual token decisions can flip.

This was found by chasing a user-visible symptom (a model reliably emitting
the wrong digit in a numeric identifier, resistant to correction even when
re-reading the correct value from a file) to a single-variable, same-checkpoint
control: identical config, only this clamp differing, 16/16 wrong vs. 0/16
wrong on a minimal-context recall probe. A long-context coherence check never
caught it -- there is enough redundant signal in a long transcript to survive a
perturbed expert weight; a short, single-occurrence fact does not.

Fix: clamp the deferral depth to a minimum of 1 instead of 0, and warn loudly
when a configured value would have hit the degenerate case. Any valid
configuration is completely unaffected.

### 6. GPU-side dispatch, off the host-function-launch path

The CPU/GPU handoff for each MoE layer originally used `cudaLaunchHostFunc` to
signal work and completion -- a real per-layer overhead source on a model this
deep. Two mechanisms replace it:

- **Device-side completion words**: a pinned, GPU-mapped control word a CPU
  task writes as its last act, waited on via a CUDA driver memop
  (`cuStreamWaitValue32`) instead of a blocking host-function callback.
- **A GPU doorbell**: register each layer's dispatch functions once at boot,
  then ring a single memop write per layer from the GPU stream to a dedicated,
  core-pinned CPU dispatcher thread -- one memop instead of two host-function
  launches per layer.

Both are additive and fall back cleanly on older builds.

## Attribution and licensing

GLM-5.2 is released by Zhipu AI under the MIT license. `kvcache-ai/sglang` and
`kvcache-ai/ktransformers` are Apache-2.0. Nothing in this fork changes those
terms; see each repository's own `LICENSE`.

## What's *not* here

This fork represents the current, adopted, in-production configuration --
not the full history that got us here. A handful of measured-and-discarded
approaches are noted inline in code comments where they explain a design
decision (e.g. the two failed staging-skip implementations above); the
broader exploration (spin-wait tuning, an alternate distance-k deferred
execution scheme, several kernel micro-optimizations that did not move the
needle) is summarized rather than included, in the interest of shipping a
codebase that is legible rather than archaeological.
