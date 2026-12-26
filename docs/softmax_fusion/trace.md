# How the softmax gets split: a trace through five passes

One attention layer ([`attention.hlo`](attention.hlo): 1,024 tokens, 8 query heads in 2 groups of 4), compiled for an RTX A6000 with this branch, without the cleanup and with the layout flag off. That compiles like XLA `65aac95`. HLO is shortened; `...` marks what is left out.

**In short:** the max and the subtract end up reading the scores in different memory orders, so the softmax pass takes only the sum part. Fusion could still add the max later, but a dead branch stops it.

## 1. The simplifier moves the max above a reshape

The 2 x 4 heads are reshaped to 8. The max does not touch the heads, so it can read the scores before the reshape. The subtract stays below.

```
%select_n.3 = bf16[1,1024,2,4,1024] select(...)                         # masked scores
%reduce.2   = bf16[1,1024,2,4]      reduce(%select_n.3, ...), dimensions={4}
%reshape.41 = bf16[1024,8,1024]     reshape(%select_n.3)
%sub.0      = bf16[1024,8,1024]     subtract(%reshape.41, ...)
```

Source: [`algebraic_simplifier.cc`](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/hlo/transforms/simplifiers/algebraic_simplifier.cc#L9457-L9478). On GPUs this happens even if the reshape has other users ([`gpu_pipeline.cc`](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/backends/gpu/hlo/gpu_pipeline.cc#L190-L195)).

## 2. Layout assignment scatters each row

The matrix product lists its result as [group, key, query x head]. It gets the default layout, so the keys of one row are not contiguous:

```
%dot.2 = bf16[2,1024,4096]{2,1,0} dot(...)
```

The subtract's input gets a layout with contiguous keys, so a transpose is added on its side. (Fusion later pulls it into the softmax kernel.) The max keeps reading the original order. After layout normalization:

```
%reduce.4    = bf16[2,1024,4]{2,0,1}       reduce(%bitcast.41, ...), dimensions={1}    # keys far apart
%transpose.6 = bf16[1,1024,2,4,1024]{4,3,2,1,0} transpose(%select), ...
%bitcast.6   = bf16[1024,8,1024]{2,1,0}    bitcast(%transpose.6)
%sub.0       = bf16[1024,8,1024]{2,1,0}    subtract(%bitcast.6, %broadcast.5)           # keys contiguous
```

Source: [`layout_assignment.cc`](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/backends/gpu/hlo/transforms/layout_assignment.cc#L1149-L1151).

## 3. The softmax pass rejects the max

`SoftmaxRewriterTriton` checks that the max is broadcast along the dimension it was reduced over, judged by position in memory. The positions differ, so it builds its kernel from the sum part only. From the log:

```
Cannot match the diamond pattern for instruction %sub.0 = ... Reason: Broadcast is not along the reduction dimension.
```

Source: [`softmax_rewriter_triton.cc`](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/backends/gpu/hlo/transforms/softmax_rewriter_triton.cc#L506-L563).

## 4. An f32 conversion leaves dead code behind

For GPUs older than Hopper, XLA does not treat a bf16 subtract as native ([`gpu_float_support.cc`](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/backends/gpu/hlo/utils/gpu_float_support.cc#L196-L205)). It adds converts to f32:

```
%broadcast.5 = bf16[1024,8,1024] broadcast(%bitcast.7), dimensions={0,1}
%convert.4   = f32[1024,8,1024]  convert(%broadcast.5)
%sub.0       = f32[1024,8,1024]  subtract(%convert.3, %convert.4)
```

The simplifier then converts before it broadcasts, which is cheaper. It redirects the subtract to the new pair and leaves the old one ([source](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/hlo/transforms/simplifiers/algebraic_simplifier.cc#L6614-L6625)):

```
%bitcast.7    = bf16[1024,8]      bitcast(%reduce.4)                        # the max
%convert.6    = f32[1024,8]       convert(%bitcast.7)                       # new
%broadcast.16 = f32[1024,8,1024]  broadcast(%convert.6), dimensions={0,1}   # new
%sub.0        = f32[1024,8,1024]  subtract(%convert.3, %broadcast.16)
%broadcast.5  = bf16[1024,8,1024] broadcast(%bitcast.7), dimensions={0,1}   # old
%convert.4    = f32[1024,8,1024]  convert(%broadcast.5)                     # old: dead, nothing reads it
```

No dead code elimination runs between this point and fusion.

## 5. Fusion refuses to merge the max

`PriorityFusion` first merges the bitcast into both branches. Then it checks every user of the max ([source](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc#L1416-L1450)). The dead branch is a loop fusion, and a reduction may not be merged into one ([source](https://github.com/openxla/xla/blob/65aac95934108a34934291081677b7d448679a76/xla/backends/gpu/hlo/transforms/fusion/priority_fusion.cc#L1132-L1147)):

```
Cannot fuse reduce.4.0 with fusion.4, because: fusion into output of a reduce fusion would drop the reduction emitter
```

One refusal is enough, so the max stays separate:

```
%input_reduce_fusion = bf16[2,1024,4]      fusion(%scores, %mask), ...                          # mask and max
%fusion.8            = bf16[2,1024,4,1024] fusion(%scores, %mask, %input_reduce_fusion), ...    # mask, subtract, exp, sum, divide
```

The dead branch is removed right after fusion, so the final program does not show why.

## Evidence

**Step 5 is confirmed by changing one thing.** Take the program just before fusion, delete only the dead pair from step 4 (now named `%broadcast.5.0` and `%convert.4.0`), and run the remaining passes:

| input | kernels with max or sum |
|---|---|
| as it is | 2 |
| two dead instructions deleted | 1 |

Steps 1 to 4 were read from the pass dumps, the log and the source.

**What this trace does not explain:** why 20 of 23 layers of the full model also write the masked scores to memory on the RTX 4090. The layout change avoids those writes, but this single layer does not show them. At 8,192 tokens, XLA also splits the max itself in two, so each softmax starts with three kernels instead of two.

## Other places to fix it

- **In the simplifier (step 4):** delete the old pair where it is replaced. This is closest to the origin. A prototype gives the same softmax kernels for the Gemma prefill programs without the extra cleanup. But the code is shared with the other backends, and a first version crashed an existing test, because another rule had already deleted the instruction. The cleanup before fusion is simpler.
- **By extending [openxla/xla#55367](https://github.com/openxla/xla/pull/55367) (step 2):** that change fixes the layout when queries and keys have equally many heads. An extension to grouped heads takes 57 lines instead of 120. Together with the cleanup, it gives the same kernel counts as this branch in 51 of 54 test compilations, but it changes a layout that an existing test expects. Its speed was not measured.

## Repeat it

Copy `attention.hlo` out of the tree, build `hlo-opt` from `65aac95` as described in the [README](../../README.md#reproduce), and dump every pass:

```bash
TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_VMODULE=softmax_rewriter_triton=5,priority_fusion=10 \
bazel-bin/xla/tools/hlo-opt --platform=CUDA --stage=hlo \
  --xla_gpu_target_config_filename=xla/backends/gpu/target_config/specs/a6000.txtpb \
  --xla_dump_to=/tmp/trace --xla_dump_hlo_pass_re='.*' /path/to/attention.hlo
```

For the test above, copy the dump that ends in `pre-fusion.after_rename-instructions.before_pipeline-end.txt` to a `.hlo` file, delete the lines that define `%broadcast.5.0` and `%convert.4.0`, and run it with `--xla_run_hlo_passes_starting_from=priority-fusion`.
