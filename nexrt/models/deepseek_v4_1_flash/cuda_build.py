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

"""Content-addressed SM90a CUDA JIT compiler with zero-spill ptxas verification."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import re
import subprocess
from pathlib import Path

KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_LOADED: dict[str, ctypes.CDLL] = {}


def _build_root() -> Path:
    root = Path(os.environ.get("NEXRT_BUILD_DIR", "/tmp/dsv41-sm90a-build"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def _source_digest(source: Path, defines: tuple[tuple[str, str], ...]) -> str:
    h = hashlib.sha256()
    h.update(source.name.encode())
    h.update(repr(defines).encode())
    h.update(source.read_bytes())
    h.update(b"\0")
    # Hash all headers in KERNELS_DIR (plus vendor/) so header edits invalidate cache,
    # without invalidating unrelated .cu translation units.
    for p in sorted(KERNELS_DIR.rglob("*")):
        if p.is_file() and p.suffix in (".cuh", ".h"):
            h.update(str(p.relative_to(KERNELS_DIR)).encode())
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    return h.hexdigest()[:16]


def build_so(
    source_name: str,
    rows: int = 6,
    batch_size: int = 1,
    extra_defines: dict[str, str | int] | None = None,
    link_cuda: bool = False,
    allow_spills: bool = False,
) -> ctypes.CDLL:
    """Compile `kernels/<source_name>` for SM90a and return loaded CDLL."""
    src = KERNELS_DIR / source_name
    assert src.is_file(), f"Missing CUDA source: {src}"
    defs_dict: dict[str, str] = {
        "NEXRT_ROWS": str(rows),
        "NEXRT_BATCH_SIZE": str(batch_size),
    }
    if extra_defines:
        for k, v in extra_defines.items():
            defs_dict[str(k)] = str(v)
    defines = tuple(sorted(defs_dict.items()))
    digest = _source_digest(src, defines)
    tag = f"{src.stem}_r{rows}_b{batch_size}_{digest}"
    so_path = _build_root() / f"lib{tag}.so"

    if str(so_path) in _LOADED:
        return _LOADED[str(so_path)]

    if not so_path.exists():
        lock_path = _build_root() / f"lib{tag}.lock"
        with open(lock_path, "w") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            if not so_path.exists():
                tmp_path = _build_root() / f"lib{tag}.{os.getpid()}.tmp.so"
                cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
                nvcc = str(Path(cuda_home) / "bin" / "nvcc")
                if not os.path.exists(nvcc):
                    nvcc = "nvcc"
                cmd = [
                    nvcc,
                    "-O3",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    "-std=c++20",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "--use_fast_math",
                    "-Xptxas=-v",
                    "-I",
                    str(KERNELS_DIR),
                ]
                for k, v in defines:
                    cmd.append(f"-D{k}={v}")
                cmd.extend([str(src), "-o", str(tmp_path)])
                if link_cuda:
                    cmd.append("-lcuda")
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    tmp_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"nvcc failed for {source_name} (rows={rows}, bs={batch_size}):\n"
                        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                    )
                # Audit ptxas spills
                spills = re.findall(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", proc.stderr)
                nonzero = [(int(s), int(l)) for s, l in spills if int(s) > 0 or int(l) > 0]
                if nonzero and not allow_spills:
                    tmp_path.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"ptxas register spill detected in {source_name} (rows={rows}, bs={batch_size}): {nonzero}\n"
                        f"{proc.stderr}"
                    )
                ptx_log = _build_root() / f"lib{tag}.ptxas.log"
                ptx_log.write_text(proc.stderr)
                os.replace(tmp_path, so_path)

    lib = ctypes.CDLL(str(so_path))
    _LOADED[str(so_path)] = lib
    return lib
