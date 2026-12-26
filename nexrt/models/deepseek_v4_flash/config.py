# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSeek-V4-Flash-0731 target geometry, M4/M6 and TP8 on H200.

NEXRT_DSV4_CKPT_DIR overrides the read-only checkpoint mount.
"""

import os
from pathlib import Path

# --- paths (override via env) ---
CKPT_DIR = Path(
    os.environ.get(
        "NEXRT_DSV4_CKPT_DIR",
        os.environ.get("NEXRT_MODEL_DIR", "/path/to/DeepSeek-V4-Flash-0731"),
    )
)
NLAYERS = int(os.environ.get("NEXRT_DSV4_NLAYERS", "43"))

# --- model geometry (DeepSeek-V4-Flash) ---
HID = 4096  # hidden_size
VOCAB = 129280
N_TRUNK_LAYERS = 43  # target decoder layers only; DSpark draft stages are separate
HC_MULT = 4  # hyper-connection residual copies
HC_MIX = (2 + HC_MULT) * HC_MULT  # 24 mixes per hc_pre: 4 pre, 4 post, 16 comb
HC_SINKHORN_ITERS = 20
HC_EPS = 1e-6
EPS = 1e-6  # rms_norm_eps
M = 8  # physical storage/tensor-core tile rows; logical rows are per instance
TP = 8

# attention (MQA latent)
N_HEADS, HEAD_DIM, ROPE_DIM = 64, 512, 64
NOPE_DIM = HEAD_DIM - ROPE_DIM  # 448
Q_LORA, O_LORA, O_GROUPS = 1024, 1024, 8
WINDOW = 128
INDEX_HEADS, INDEX_DIM, INDEX_TOPK = 64, 128, 512
N_HEADS_LOCAL = N_HEADS // TP  # 8
O_GROUPS_LOCAL = O_GROUPS // TP  # 1
# First two target layers use SWA; remaining layers alternate CSA4 / HCA128.
COMPRESS_RATIOS = [0, 0] + [4 if i % 2 == 0 else 128 for i in range(41)]
ROPE_THETA, COMPRESS_ROPE_THETA = 10000.0, 160000.0
ROPE_FACTOR, ORIG_SEQ_LEN, BETA_FAST, BETA_SLOW = 16.0, 65536, 32, 1

# MoE
N_EXP, TOPK, INTER = 256, 6, 2048
RINTER = INTER // TP  # 256: this rank's intermediate slice (intermediate-parallel TP)
SLOTS = TOPK + 1  # 6 routed + shared (LAST)
N_HASH_LAYERS = 3  # layers 0..2 route by tid2eid[token], no bias
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0  # Flash applies this to routed AND shared experts
FP4_BLOCK = 32  # one e8m0 scale per 32 K-elements (routed experts)
FP8_BLOCK = 128  # 128x128 e8m0 blocks (everything else fp8)
MAX_DESC = M * TOPK + 1  # 49: at most 48 unique routed experts + shared

# quantization storage facts (checkpoint headers)
FP4_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]  # e2m1 nibble -> value (bit 3 = sign)


def layer_prefix(layer):
    if not 0 <= layer < N_TRUNK_LAYERS + 3:
        raise ValueError("invalid target/draft layer")
    return (
        f"layers.{layer}."
        if layer < N_TRUNK_LAYERS
        else f"mtp.{layer - N_TRUNK_LAYERS}."
    )


def layer_ratio(L):
    layer_prefix(L)
    return COMPRESS_RATIOS[L] if L < N_TRUNK_LAYERS else 0


def is_hash_layer(L):
    return L < N_HASH_LAYERS


def layers():
    """Decoder layers active at this runtime depth (a contiguous prefix, so hash-SWA 0/1,
    hash-CSA 2 and the alternating CSA/HCA pattern are all exercised)."""
    assert 1 <= NLAYERS <= N_TRUNK_LAYERS, NLAYERS
    return list(range(NLAYERS))
