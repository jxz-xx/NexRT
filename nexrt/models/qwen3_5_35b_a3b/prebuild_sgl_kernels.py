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

"""Build every CUDA library the SGLang-pool engines load (sgl_engine, sgl_mtp, sgl_b2, sgl_b3, sgl_b4
and the blocks they use), with the flags their `_lib(...)` calls ask for, into build/sm90a/ -- for an
image that runs with NEXRT_KERNELS_PREBUILT=1 (no nvcc at serving time). Needs nvcc (CUDA 13, sm90a),
no GPU.

  python -m nexrt.models.qwen3_5_35b_a3b.prebuild_sgl_kernels           # build what is stale, list the libraries
  python -m nexrt.models.qwen3_5_35b_a3b.prebuild_sgl_kernels --check   # only verify every library is present
"""

import argparse
import ast
import sys
import time
from pathlib import Path

from nexrt.models.qwen3_5_35b_a3b.kernel_build import KERNEL_ROOT, _kernel_paths, build_kernel

SOURCES = ("sgl_engine.py", "sgl_mtp.py", "sgl_b2.py", "sgl_b3.py", "sgl_b4.py", "bf16_blocks.py")
# Libraries loaded through build_kernel directly (not _lib): (component, name, hopper, link_cuda).
DIRECT = (("util", "qwen3_5_35b_a3b_ctl_mirror_ctypes", False, False),)  # ctl_mirror.py


def kernel_calls():
    """(component, name, hopper, link_cuda) of every _lib(...) call with literal arguments."""
    here = Path(__file__).resolve().parent
    found = set()
    for src in SOURCES:
        for node in ast.walk(ast.parse((here / src).read_text())):
            if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_lib"):
                continue
            if len(node.args) != 2 or not all(isinstance(a, ast.Constant) for a in node.args):
                raise SystemExit(f"{src}:{node.lineno}: _lib call without literal arguments")
            kw = {k.arg: k.value.value for k in node.keywords if isinstance(k.value, ast.Constant)}
            found.add(
                (
                    node.args[0].value,
                    node.args[1].value,
                    bool(kw.get("hopper", False)),
                    bool(kw.get("link_cuda", False)),
                )
            )
    return sorted(found | set(DIRECT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify only (no nvcc)")
    args = ap.parse_args()
    calls = kernel_calls()
    missing = []
    t0 = time.time()
    for comp, name, hopper, link_cuda in calls:
        if args.check:
            so = _kernel_paths(KERNEL_ROOT / comp, name)[1]
            ok = so.is_file() and so.read_bytes()[:4] == b"\x7fELF"
            if not ok:
                missing.append(str(so))
        else:
            so = build_kernel(KERNEL_ROOT / comp, name, hopper=hopper, link_cuda=link_cuda)
        print(
            f"{'ok ' if not args.check or so.is_file() else 'MISSING'} {comp}/{name}.so"
            f"{' (hopper)' if hopper else ''}{' (-lcuda)' if link_cuda else ''}",
            flush=True,
        )
    print(
        f"{len(calls)} libraries {'checked' if args.check else 'built'} in {time.time() - t0:.0f} s",
        flush=True,
    )
    if missing:
        print("missing:\n  " + "\n  ".join(missing), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
