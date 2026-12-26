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

"""Configuration for nexrt's qwen3_5_35b_a3b backend: the BF16 checkpoint (Qwen3.5-35B-A3B) at TP=2.

Set this path for the local installation:
  NEXRT_MODEL_DIR   the BF16 checkpoint in Hugging Face layout (config.json, sharded safetensors with
                      model.safetensors.index.json). The loaders read each rank's slices directly from
                      it; no extraction or conversion step is needed.

The placeholder default is intentionally machine-independent; set the variable before running.
"""

import json
import os
from pathlib import Path

# --- paths (override via env) ---
MODEL_DIR = Path(os.environ.get("NEXRT_MODEL_DIR", "/path/to/Qwen3.5-35B-A3B"))


def check_checkpoint():
    """Reject a quantized checkpoint: this backend runs the BF16 weights as stored."""
    path = MODEL_DIR / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: set NEXRT_MODEL_DIR to the BF16 checkpoint")
    cfg = json.loads(path.read_text())
    if "quantization_config" in cfg or "quantization_config" in cfg.get("text_config", {}):
        raise ValueError(f"{MODEL_DIR} is a quantized checkpoint; this backend needs the BF16 one")


# --- model geometry (qwen3_5_35b_a3b; a hybrid GDN + full-attn MoE) ---
HID = 2048  # hidden size
HEAD_DIM = 256  # attention head dim
N_HEADS = 16  # query heads (global)
N_KV = 2  # KV heads (global; one per TP=2 rank)
VOCAB = 248320  # lm_head vocab
N_LAYERS = 40  # decoder layers (30 GDN linear-attn + 10 full-attn, all MoE)
FULL_ATTN_INTERVAL = 4  # layer L is full-attn iff (L+1) % FULL_ATTN_INTERVAL == 0, else GDN
EPS = 1e-6  # rms_norm_eps (input/post-attention/final norms and q/k norm)

# The runtime defaults to the complete model. A smaller prefix remains useful for focused tests.
ACTIVE_N_LAYERS = int(os.environ.get("NEXRT_NLAYERS", str(N_LAYERS)))
if not 1 <= ACTIVE_N_LAYERS <= N_LAYERS:
    raise ValueError(f"NEXRT_NLAYERS must be in [1, {N_LAYERS}], got {ACTIVE_N_LAYERS}")
LAYERS = tuple(range(ACTIVE_N_LAYERS))
LAYER_IS_LINEAR = {layer: (layer + 1) % FULL_ATTN_INTERVAL != 0 for layer in LAYERS}

# 1-batch step graph: programmatic dependent launch between consecutive block kernels, each one
# staging its static operands before its dependency wait (kernels/common/pdl.cuh).
# NEXRT_BS1_PDL=0 restores plain launches.
BS1_PDL = os.environ.get("NEXRT_BS1_PDL", "1") != "0"


def bs1_launch(lib, name):
    """Resolve a 1-batch kernel entry point: its PDL form (`...PdlLaunch`) when BS1_PDL is set."""
    return getattr(lib, name[: -len("Launch")] + "PdlLaunch" if BS1_PDL else name)
