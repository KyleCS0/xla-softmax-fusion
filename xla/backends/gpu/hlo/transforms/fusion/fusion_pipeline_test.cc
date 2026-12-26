/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/gpu/hlo/transforms/fusion/fusion_pipeline.h"

#include <gtest/gtest.h>

#include "absl/strings/string_view.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/backends/gpu/hlo/analysis/alias_info.h"
#include "xla/hlo/analysis/symbolic_expr.h"
#include "xla/hlo/pass/hlo_pass_pipeline.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/hlo_cost_analysis.h"
#include "xla/stream_executor/device_description.h"
#include "xla/stream_executor/gpu_device_info_for_tests.h"

namespace xla {
namespace gpu {
namespace {

class FusionPipelineTest : public HloHardwareIndependentTestBase {
 public:
  FusionPipelineTest() { RegisterSymbolicExprStorage(&mlir_context_); }

  HloPassPipeline CreatePipeline() {
    return FusionPipeline(GetDebugOptionsForTest(),
                          HloCostAnalysis::DefaultShapeSize, &alias_info_,
                          /*thread_pool=*/nullptr, device_info_,
                          &mlir_context_);
  }

 protected:
  se::DeviceDescription device_info_ = TestGpuDeviceInfo::RTXA6000DeviceInfo();
  GpuAliasInfo alias_info_{device_info_};
  mlir::MLIRContext mlir_context_;
};

// The algebraic simplifier rewrites convert(broadcast(x)) into
// broadcast(convert(x)) and leaves the old broadcast and convert without live
// users. They must not count as users of the max reduction, otherwise it cannot
// be fused into the softmax fusion and becomes a separate kernel.
TEST_F(FusionPipelineTest, DeadUsersDoNotBlockFusionOfReduceIntoSoftmax) {
  constexpr absl::string_view kHlo = R"(
    HloModule test_module

    max {
      p0 = bf16[] parameter(0)
      p1 = bf16[] parameter(1)
      ROOT max = bf16[] maximum(p0, p1)
    }

    add {
      p0 = f32[] parameter(0)
      p1 = f32[] parameter(1)
      ROOT add = f32[] add(p0, p1)
    }

    triton_softmax_computation {
      exp = bf16[1024,8,1024]{2,1,0} parameter(0)
      exp_f32 = f32[1024,8,1024]{2,1,0} convert(exp)
      zero = f32[] constant(0)
      sum = f32[1024,8]{1,0} reduce(exp_f32, zero), dimensions={2}, to_apply=add
      sum_broadcast = f32[1024,8,1024]{2,1,0} broadcast(sum), dimensions={0,1}
      div = f32[1024,8,1024]{2,1,0} divide(exp_f32, sum_broadcast)
      ROOT result = bf16[1024,8,1024]{2,1,0} convert(div)
    }

    // CHECK: ENTRY
    ENTRY main {
      // CHECK-NEXT: %[[SCORES:.*]] = bf16[1024,8,1024]{2,1,0} parameter(0)
      scores = bf16[1024,8,1024]{2,1,0} parameter(0)
      scores_f32 = f32[1024,8,1024]{2,1,0} convert(scores)
      min = bf16[] constant(-inf)
      row_max = bf16[1024,8]{1,0} reduce(scores, min), dimensions={2}, to_apply=max
      row_max_f32 = f32[1024,8]{1,0} convert(row_max)
      row_max_broadcast = f32[1024,8,1024]{2,1,0} broadcast(row_max_f32), dimensions={0,1}
      sub = f32[1024,8,1024]{2,1,0} subtract(scores_f32, row_max_broadcast)
      sub_bf16 = bf16[1024,8,1024]{2,1,0} convert(sub)
      exp = bf16[1024,8,1024]{2,1,0} exponential(sub_bf16)
      dead_broadcast = bf16[1024,8,1024]{2,1,0} broadcast(row_max), dimensions={0,1}
      dead_convert = f32[1024,8,1024]{2,1,0} convert(dead_broadcast)
      // CHECK-NEXT: ROOT %{{.*}} = bf16[1024,8,1024]{2,1,0} fusion(%[[SCORES]]), kind=kCustom
      // CHECK-SAME: "kind":"__triton"
      ROOT softmax = bf16[1024,8,1024]{2,1,0} fusion(exp), kind=kCustom,
        calls=triton_softmax_computation,
        backend_config={"fusion_backend_config":{"kind":"__triton","block_level_fusion_config":{"output_tiles":[{"sizes":["1","2","1024"]}],"num_warps":"4"}}}
    }
  )";
  RunAndFilecheckHloRewrite(kHlo, CreatePipeline());
}

}  // namespace
}  // namespace gpu
}  // namespace xla
