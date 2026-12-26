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

"""Build the selected standalone DSV4 Flash SM90 CUDA source with a content-keyed cache."""

import fcntl
import hashlib
import json
import os
import subprocess
from pathlib import Path


def storage_rows(rows):
    """Physical activation rows in the SM90 tile. Semantic rows exclude padding."""
    return ((rows + 7) // 8) * 8


def build_library(source_name, rows=8, *, batch_size=1):
    if type(rows) is not int or rows not in (4, 6, 8, 12, 16, 18, 24):
        raise ValueError("compute rows must be 4, 6, 8, 12, 16, 18 or 24")
    if rows > 8 and source_name not in ("projection_m8.cu", "m8_ops.cu", "expert_mega.cu", "tp_ll_inbox.cu"):
        raise ValueError("multi-request compute width requires a projection, mHC, MoE or TP kernel")
    if type(batch_size) is not int or batch_size not in (1, 2, 3, 4) or (batch_size > 1 and
            (source_name not in ("attention_m8.cu", "dspark_m8.cu", "markov_m8.cu", "io_m8.cu", "dspark_sampling.cu")
             or (rows not in (4, 6, 8) if batch_size == 2 else rows not in (4, 6)))):
        raise ValueError("request-indexed batched kernels require M4/M6 (or BS2 M8) attention, control, Markov or sampling")
    source = Path(__file__).resolve().parent / "kernels" / source_name
    flags = [
        f"-DNEXRT_ROWS={rows}",
        f"-DNEXRT_BATCH_SIZE={batch_size}",
        "-include", str(source.parent / "shape.cuh"),
        "-O3",
        "-std=c++20",
        "--expt-relaxed-constexpr",
        "-gencode=arch=compute_90a,code=sm_90a",
        "-lineinfo",
        "-Xptxas=-v",
        "--compiler-options",
        "-fPIC",
        "-shared",
    ]
    version = subprocess.check_output(["nvcc", "--version"])
    identity = source.read_bytes()
    for header in sorted(source.parent.rglob("*.cuh")):
        identity += (
            str(header.relative_to(source.parent)).encode() + header.read_bytes()
        )
    key = hashlib.sha256(identity + version + repr(flags).encode()).hexdigest()
    directory = Path(os.environ.get("NEXRT_BUILD_DIR", source.parent / "build_ctypes"))
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / f"{source.stem}_{key}.so"
    with (directory / f"{key}.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists():
            temporary = library.with_suffix(f".{os.getpid()}.tmp.so")
            command = ["nvcc", *flags, str(source), "-o", str(temporary)]
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=180, check=False
            )
            library.with_suffix(".build.json").write_text(
                json.dumps(
                    {
                        "command": command,
                        "stdout": result.stdout,
                        "stderr": result.stderr,
                        "returncode": result.returncode,
                    },
                    indent=2,
                )
                + "\n"
            )
            if result.returncode:
                temporary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"DSV4 Flash SM90 CUDA build failed: {result.stderr}"
                )
            os.replace(temporary, library)
    return library
