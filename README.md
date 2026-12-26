# XLA fork: attention softmax in one GPU kernel

**Up to 26% less prefill time for Gemma 4 on an RTX 4090, without touching the model.**

In Gemma 4's attention, XLA scatters each row of scores in memory and splits the softmax into two or three kernels. Two compiler changes keep the rows contiguous and fuse the softmax into one kernel.

| Prompt | XLA | This fork | |
|---|---:|---:|---:|
| 4,096 tokens | 187 ms | **159 ms** | **−15%** |
| 8,192 tokens | 534 ms | **396 ms** | **−26%** |

*Gemma 4 E4B in bf16, one request, prefill jitted as one function, wall-clock time. Both changes are on; the layout change needs `--xla_gpu_experimental_dot_keep_reduced_dim_minor`. Based on XLA [`65aac95`](https://github.com/openxla/xla/commit/65aac95934108a34934291081677b7d448679a76) of 24 December 2026.*

## What each change brings

GPU kernel time, 4,096 tokens:

| Kernel time (ms) | RTX 4090 | RTX A6000 |
|---|---:|---:|
| XLA | 183.2 | 238.2 |
| Dead code removed | 181.8 (−0.8%) | 232.1 (−2.5%) |
| Layout look-ahead | 163.5 (−10.8%) | 224.6 (−5.7%) |
| **Both** | **155.6 (−15.1%)** | **216.8 (−9.0%)** |

Kernel time with both changes, on XLA of 14 December:

- **RTX 4090, 8,192 tokens:** −27% (529.3 to 386.3 ms). XLA splits the max itself in two there, so each softmax starts with three kernels.
- **RTX 4090, 2,048 tokens:** −2.3% to −8.3% in four series of runs.
- **RTX 5080, 4,096 tokens:** −8.3%.

*Method for kernel time: the median time of every kernel, summed, without the first run; median of 5 processes, which reuse one autotuning result per variant. The 2,048-token series varied processes, repeats and tuning; the most controlled one gave −5.2%. Uninitialized inputs, command buffers off. The timing scripts are not included yet.*

## Problem

XLA has a pass that turns a softmax into one GPU kernel. For the grouped-query attention in Google's `gemma` library (`'BTKGH,BSKH->BTKGS'`), the max ends up in a separate kernel on RTX 4090 and A6000. At 4,096 tokens on the 4090, 20 of the 23 attention softmaxes also write their masked scores to memory in between, 268 MB each. On the RTX 5080 the max is not split off, but those writes happen there too.

The softmax is only where it shows. The cause is two general gaps between compiler passes:

- **Dead code blocks fusion.** `PriorityFusion` merges an instruction only if it can be merged into all its users. It also counts users whose result nobody reads. Here, one dead branch keeps the max out of the softmax kernel.
- **Layout is chosen too locally.** Layout assignment picks the memory order of a matrix product from its direct users and, through simple operations, a later transpose. It does not consider that a later reduction needs each row to be contiguous.

[Trace through the five passes, with HLO](docs/softmax_fusion/trace.md)

## Changes

1. **[Remove dead code before fusion](https://github.com/KyleCS0/xla-softmax-fusion/commit/b687249627c04c4588e3c15e2f169733ae14e845).** Runs `HloDCE` once more, right before `PriorityFusion`. One line, always on. This alone puts the max and the sum in one kernel. On the 4090, 20 other kernels then write the masked scores, so the time hardly changes.
2. **[Look ahead when choosing the layout](https://github.com/KyleCS0/xla-softmax-fusion/commit/844ca94fab7d28ec111910194281651c81487871).** Follows the users of a matrix product to a later reduction, and writes the product with the reduced dimension contiguous where the matrix library allows it. About 120 lines, behind `--xla_gpu_experimental_dot_keep_reduced_dim_minor` (off by default). This brings most of the speedup, and on the 4090 the masked scores are no longer written. The max kernel stays separate without the first change.

Each commit comes with a unit test.

## Design notes

- **Why in the compiler?** A model can avoid much of this by itself. Swapping the two operands of the score `einsum` gets about 70% of the gain at 4,096 tokens and 77% at 8,192 (wall-clock, RTX 4090). But both forms mean the same, and a user has to know which one is fast. The compiler can choose a good memory order without changes to the model.
- **Why not compute the softmax in f32?** That gives one kernel, but saves only 1.5% on the 4090. The memory order matters more than the number of kernels.
- **Why is the look-ahead behind a flag?** It is a heuristic: it takes the first reduction it finds and does not compare costs.
- **Compile time:** XLA's own passes take 2 to 9% longer for the Gemma 4 E4B prefill programs (0.05 to 0.26 s).
- **Status:** prototype, measured on one model. Compiling 27 programs for two GPUs also changed the kernel counts of three that were not the target; the two that were timed moved by at most 0.2%. Outputs of one attention layer are identical at 4,096 and 8,192 tokens. At 2,048, 243 of 4,194,304 values differ, by at most 0.00098. With the `gemma` library as it is, a 16,384-token prompt needs 10% more GPU memory (RTX A6000); so does the swapped `einsum`.

Other places to fix this are listed at the end of the [trace](docs/softmax_fusion/trace.md#other-places-to-fix-it).

## Reproduce

**Without a GPU,** compile one attention layer for an RTX A6000. XLA's [developer guide](docs/developer_guide.md) describes the build container.

```bash
./configure.py --backend=CUDA --cuda_compute_capabilities=8.6,8.9
bazel build --config=cuda //xla/tools:hlo-opt
bazel-bin/xla/tools/hlo-opt --platform=CUDA --stage=hlo \
  --xla_gpu_target_config_filename=xla/backends/gpu/target_config/specs/a6000.txtpb \
  --xla_gpu_experimental_dot_keep_reduced_dim_minor=true \
  docs/softmax_fusion/attention.hlo > out.hlo
python3 docs/softmax_fusion/repro.py out.hlo      # prints "one kernel"
```

For the original behavior, copy `docs/softmax_fusion` outside the repository, check out `65aac95`, and rebuild. Then run the last two commands without the new flag, with the paths of your copies of `attention.hlo` and `repro.py`. It prints "separate kernels". This small example shows the first change only: with it, the result is one kernel with or without the flag.

**With an installed JAX,** on an RTX 4090 or A6000, `python3 docs/softmax_fusion/repro.py` shows the original behavior. Last run on an RTX A6000 with JAX 0.12.3.dev20261223 (CUDA 13).

**Tests**

```bash
bazel test --config=cuda //xla/backends/gpu/hlo/transforms/fusion:fusion_pipeline_test \
  //xla/backends/gpu/hlo/transforms:layout_assignment_test
```

---

*The original XLA README follows.*

# XLA

XLA (Accelerated Linear Algebra) is an open-source machine learning (ML)
compiler for GPUs, CPUs, and ML accelerators.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/openxla_dark.svg">
  <img alt="OpenXLA Ecosystem" src="docs/images/openxla.svg">
</picture>

The XLA compiler takes models from popular ML frameworks such as PyTorch,
TensorFlow, and JAX, and optimizes them for high-performance execution across
different hardware platforms including GPUs, CPUs, and ML accelerators.

[openxla.org](https://openxla.org/) is the project's website.

## Get started

If you want to use XLA to compile your ML project, refer to the corresponding
documentation for your ML framework:

* [PyTorch](https://pytorch.org/xla)
* [TensorFlow](https://www.tensorflow.org/xla)
* [JAX](https://jax.readthedocs.io/en/latest/notebooks/quickstart.html)

If you're not contributing code to the XLA compiler, you don't need to clone and
build this repo. Everything here is intended for XLA contributors who want to
develop the compiler and XLA integrators who want to debug or add support for ML
frontends and hardware backends.

## Contribute

If you'd like to contribute to XLA, review
[How to Contribute](docs/contributing.md) and then see the
[developer guide](docs/developer_guide.md).

## Contacts

*   For questions, contact the maintainers - maintainers at openxla.org

## Resources

*   [Community Resources](https://github.com/openxla/community)

## Code of Conduct

While under TensorFlow governance, all community spaces for SIG OpenXLA are
subject to the
[TensorFlow Code of Conduct](https://github.com/tensorflow/tensorflow/blob/master/CODE_OF_CONDUCT.md).

## CI Checks

Status of GitHub Actions checks evaluated on pull requests and internal
submissions. Any GitHub Actions check not listed below (such as nightly,
postsubmit, multi-device, ASAN, or formatting checks) is non-blocking for
submission.

<!-- BEGIN_CI_STATUS_TABLE -->
| Check | Status |
| --- | --- |
| `XLA Linux ARM64 CPU` | Blocking |
| `XLA Linux X86 GPU ONEAPI` | Non-blocking |
| `XLA Linux x86 AMD Instinct GPU` | Non-blocking |
| `XLA Linux x86 CPU` | Blocking |
| `XLA Linux x86 CPU WORKSPACE` | Blocking |
| `XLA Linux x86 GPU Hermetic ROCm` | Blocking |
| `XLA Linux x86 GPU T4` | Blocking |
| `XLA Windows x86 CPU` | Blocking |
| `JAX Linux x86 AMD Instinct GPU` | Blocking |
| `JAX Linux x86 CPU Bzlmod` | Blocking |
| `JAX Linux x86 GPU T4` | Blocking |
| `JAX Windows x86 CPU` | Blocking |
| `GitHub Actions Security Analysis` | Blocking |
| `actionlint` | Blocking |
| `bazel-query` | Blocking |
| `bazel-tags` | Blocking |
| `buildifier-lint` | Blocking |
| `clang-tidy-cuda` | Non-blocking |
| `dwyu` | Non-blocking |
| `license-check` | Non-blocking |
| `no-cuda-only-targets-in-rocm-build` | Blocking |
| `no-gpu-targets-in-cpu-build` | Blocking |
| `no-rocm-only-targets-in-cuda-build` | Blocking |
<!-- END_CI_STATUS_TABLE -->
