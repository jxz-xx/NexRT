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
// Live compute rows and the physical MMA tile are separate. Twelve-row
// projections serve BS2/M6; sequence ownership is supplied by the caller.
#ifndef NEXRT_ROWS
#define NEXRT_ROWS 8
#endif
#ifndef NEXRT_BATCH_SIZE
#define NEXRT_BATCH_SIZE 1
#endif
namespace nexrt::dsv4_flash {
constexpr int kBatchSize = NEXRT_BATCH_SIZE;
constexpr int kRows = NEXRT_ROWS;
// When even the last query sees at most 512 compressed keys, CSA selects every key.
// floor((position + kRows) / 4) <= 512 through this inclusive position.
constexpr bool kBypassCompleteCsa = kRows == 4 || (kBatchSize == 1 && kRows == 6);
constexpr int kLastCompleteCsaPosition = 4 * (512 + 1) - 1 - kRows;
constexpr int kTileRows = ((kRows + 7) / 8) * 8;
constexpr int kTileAcc = kTileRows / 2;
constexpr int kMaxRouted = kRows > 8 ? kRows * 6 : 48;
constexpr int kDraftRows = kRows - 1;
static_assert(kRows == 4 || kRows == 6 || kRows == 8 || kRows == 12 || kRows == 16 || kRows == 18 || kRows == 24);
}
