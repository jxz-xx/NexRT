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

"""Canonical DeepSeek-V4.1-Flash-1017 architectural constants for TP=8 on 8xH200."""

import os
from pathlib import Path

CKPT_DIR = Path(
    os.environ.get(
        "NEXRT_DSV41_CKPT_DIR",
        os.environ.get("NEXRT_MODEL_DIR", "/path/to/DeepSeek-V4.1-Flash-1017"),
    )
)

# Core trunk geometry
TP_SIZE = 8
VOCAB = 129280
SHARD_VOCAB = VOCAB // TP_SIZE  # 16160
HID = 5120
HC_MULT = 4
HC_DIM = HID * HC_MULT  # 20480
LAYERS = 40
DRAFT_LAYERS = 3
TOTAL_LAYERS = LAYERS + DRAFT_LAYERS  # 43

# Norms & mHC
RMS_EPS = 1e-20
HC_EPS = 1e-6
HC_SINKHORN_ITERS = 20

# Attention geometry
HEADS = 64
LOCAL_HEADS = HEADS // TP_SIZE  # 8
HEAD_DIM = 512
ROPE_DIM = 64
NOPE_DIM = HEAD_DIM - ROPE_DIM  # 448
QLORA = 1280
OLORA = 1024
O_GROUPS = 8
LOCAL_O_GROUPS = O_GROUPS // TP_SIZE  # 1
WINDOW = 128
SPEC_WINDOW_SLOTS = 144  # >= 128 + max_M (zero-copy speculative SWA ring!)
ROPE_THETA = 10000.0
COMPRESS_ROPE_THETA = 160000.0
YARN_FACTOR = 16.0
YARN_BETA_FAST = 32.0
YARN_BETA_SLOW = 1.0
YARN_ORIG_MAX_POS = 65536
MAX_POS = 1048576

# Compressed attention & shared KV/index/candidate schedule
COMPRESS_RATIOS = tuple([0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0])
KV_SOURCES = (2, 8, 14, 20)
INDEX_SOURCES = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE = 20
CANDIDATE_TOPK_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_TOPK = 512

# MoE geometry
EXPERTS = 384
TOPK = 6
SLOTS = TOPK + 1  # 7 (6 routed + 1 shared)
DRAFT_EXPERTS = 128
DRAFT_TOPK = 3
DRAFT_SLOTS = DRAFT_TOPK + 1  # 4 (3 routed + 1 shared)
INTER = 2304
RINTER = INTER // TP_SIZE  # 288
W13_ROWS = RINTER * 2  # 576 (= 9 * 64)
ROUTE_SCALE = 1.5
SWIGLU_LIMIT = 10.0

# Quantization block sizes
FP8_BLOCK = 32
FP4_INDEX_BLOCK = 32
FP4_KV_BLOCK = 16

# Engram geometry
ENGRAM_LAYERS = (1, 14)
ENGRAM_NUM_EMBEDDINGS = (384006168, 384016682)
ENGRAM_MAX_NGRAM = 4
ENGRAM_VOCAB_SIZE = 16000000
ENGRAM_HEADS = 8
ENGRAM_HEAD_DIM = 256
ENGRAM_HASH_COLS = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_HEADS  # 24
ENGRAM_WKV_IN = ENGRAM_HASH_COLS * ENGRAM_HEAD_DIM  # 6144
ENGRAM_WKV_OUT = (HC_MULT + 1) * HID  # 25600
ENGRAM_LOCAL_WKV_OUT = ENGRAM_WKV_OUT // TP_SIZE  # 3200 (= 5 * 640)
ENGRAM_LOCAL_HID = HID // TP_SIZE  # 640
ENGRAM_PAD_ID = 2
ENGRAM_COMPRESSED_VOCAB = 99092

# DSpark speculative draft geometry
DSPARK_BLOCK_SIZE = 5  # native M = 6 (1 anchor + 5 proposals)
DSPARK_NOISE_ID = 128799
DSPARK_TARGET_LAYERS = (37, 38, 39)
MARKOV_RANK = 256
CONFIDENCE_DIM = HID + MARKOV_RANK  # 5376
BOS_ID = 0
EOS_ID = 1
PAD_ID = 2
IMAGE_TOKEN_ID = 129264


def kv_source_for(layer_id: int) -> int:
    """Return the KV source layer owning compressed KV / index K for `layer_id`, or -1."""
    if layer_id < 2 or layer_id >= LAYERS:
        return -1
    src = -1
    for s in KV_SOURCES:
        if s <= layer_id:
            src = s
    return src


def index_source_for(layer_id: int) -> int:
    """Return the index source layer owning top-512 selection for `layer_id`, or -1."""
    if layer_id < 2 or layer_id >= LAYERS:
        return -1
    src = -1
    for s in INDEX_SOURCES:
        if s <= layer_id:
            src = s
    return src


def moe_params_for(layer_id: int) -> tuple[int, int, int]:
    """Return (n_experts, topk, slots) for target or draft layer."""
    if layer_id < LAYERS:
        return EXPERTS, TOPK, SLOTS
    return DRAFT_EXPERTS, DRAFT_TOPK, DRAFT_SLOTS
