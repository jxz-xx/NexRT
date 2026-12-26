// Copyright (c) Nex-AGI. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
namespace nexrt::dsv4_flash {
constexpr int kL1Tiles = 8;
constexpr int kExpertL1Ctas = 32 + 6 * kRows * kL1Tiles + kRows;
// Written by the routing/worklist CTA every replay. No host readback is needed.
struct ExpertPlan {
  int next, experts, l1_tasks, activation_tasks, l2_bundle, l2_tasks, workers;
  int produced[kMaxRouted + 1];
  int activated[kMaxRouted + 1];
  int ready_count;
  int ready[kMaxRouted + 1];
#if NEXRT_ROWS >= 12
  int front_arrived;
#endif
};
} // namespace nexrt::dsv4_flash
