#!/usr/bin/env python3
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

"""Zero-dependency hardware and software probe for NexRT model eligibility.

Inspects visible NVIDIA GPUs via ``nvidia-smi``, CUDA toolkit via ``nvcc``,
and installed Python packages via ``importlib.metadata`` (without importing
Torch or initializing CUDA), then matches the host against
``docs/support-matrix.json``.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
MATRIX_PATH = REPO_ROOT / "docs" / "support-matrix.json"


def _run(cmd: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        return 1, str(exc)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_gpus() -> list[dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    rc, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        return []
    gpus: list[dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            mem_mib = float(parts[3])
        except ValueError:
            mem_mib = 0.0
        gpus.append(
            {
                "index": parts[0],
                "name": parts[1],
                "compute_cap": parts[2],
                "memory_gib": round(mem_mib / 1024.0, 1),
                "driver_version": parts[4],
            }
        )
    # Respect CUDA_VISIBLE_DEVICES when numeric ordinals are provided.
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        if cvd in ("-1", "none", "NoDevFiles"):
            return []
        tokens = [t.strip() for t in cvd.split(",") if t.strip()]
        if all(t.isdigit() for t in tokens):
            by_idx = {g["index"]: g for g in gpus}
            gpus = [by_idx[t] for t in tokens if t in by_idx]
    return gpus


def _probe_nvcc() -> dict[str, Any]:
    path = shutil.which("nvcc")
    if not path:
        return {"found": False, "path": None, "version": None}
    rc, out = _run([path, "--version"])
    version = None
    if rc == 0:
        match = re.search(r"release\s+([0-9]+\.[0-9]+)", out)
        if match:
            version = match.group(1)
    return {"found": True, "path": path, "version": version}


def _probe_ib() -> list[str]:
    ib_root = Path("/sys/class/infiniband")
    if not ib_root.is_dir():
        return []
    return sorted(p.name for p in ib_root.iterdir())


def _evaluate_model(model: dict[str, Any], gpus: list[dict[str, Any]], nvcc: dict[str, Any]) -> dict[str, Any]:
    hw = model["hardware"]
    reasons: list[str] = []
    if len(gpus) < hw["min_gpus"]:
        reasons.append(f"need {hw['min_gpus']} GPUs, found {len(gpus)}")
    if gpus:
        caps = {g["compute_cap"] for g in gpus}
        if not caps.issubset(set(hw["compute_capabilities"])):
            reasons.append(
                f"need compute_cap in {hw['compute_capabilities']}, found {sorted(caps)}"
            )
        min_vram = min(g["memory_gib"] for g in gpus)
        if min_vram < hw["min_vram_gib_per_gpu"]:
            reasons.append(
                f"need >= {hw['min_vram_gib_per_gpu']} GiB/GPU, found {min_vram} GiB"
            )
    if not nvcc["found"]:
        reasons.append("nvcc not found on PATH")
    elif nvcc["version"]:
        major_minor = tuple(int(x) for x in nvcc["version"].split(".")[:2])
        if major_minor < (12, 9):
            reasons.append(f"CUDA Toolkit >= 12.9 recommended, found {nvcc['version']}")

    return {
        "slug": model["slug"],
        "display_name": model["display_name"],
        "eligible": len(reasons) == 0,
        "reasons": reasons,
        "readme": model["readme"],
        "runbook": model["runbook"],
        "checkpoint_env": model["checkpoint_env"],
        "sglang_requirement": model["serving"]["sglang_requirement"],
    }


def collect_report() -> dict[str, Any]:
    matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
    gpus = _probe_gpus()
    nvcc = _probe_nvcc()
    packages = {
        pkg: _pkg_version(pkg)
        for pkg in (
            "torch",
            "safetensors",
            "sglang",
            "transformers",
            "tokenizers",
            "numpy",
            "flashinfer-python",
            "humming-kernels",
            "sglang-kernel",
            "mooncake-transfer-engine",
            "sglang-router",
            "pytest",
            "ruff",
        )
    }
    models = [_evaluate_model(m, gpus, nvcc) for m in matrix["models"]]
    return {
        "host": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "nvcc": nvcc,
        "gpus": gpus,
        "infiniband_devices": _probe_ib(),
        "packages": packages,
        "models": models,
    }


def _print_text(report: dict[str, Any]) -> None:
    host = report["host"]
    print(f"Host:   {host['os']} {host['arch']} | Python {host['python']} ({host['python_executable']})")
    nvcc = report["nvcc"]
    print(f"NVCC:   {nvcc['version']} ({nvcc['path']})" if nvcc["found"] else "NVCC:   NOT FOUND")
    gpus = report["gpus"]
    if not gpus:
        print("GPUs:   none detected (CPU-only host or nvidia-smi unavailable)")
    else:
        print(f"GPUs:   {len(gpus)} visible")
        for g in gpus:
            print(
                f"  [{g['index']}] {g['name']} | sm_{g['compute_cap'].replace('.', '')} "
                f"| {g['memory_gib']} GiB | driver {g['driver_version']}"
            )
    ib = report["infiniband_devices"]
    print(f"IB:     {len(ib)} device(s): {', '.join(ib)}" if ib else "IB:     none detected")
    installed = [f"{k}={v}" for k, v in report["packages"].items() if v]
    print("Pkgs:   " + (", ".join(installed) if installed else "none of the tracked optional packages"))
    print("\nModel eligibility:")
    for m in report["models"]:
        status = "READY" if m["eligible"] else "SKIP "
        detail = "" if m["eligible"] else " (" + "; ".join(m["reasons"]) + ")"
        print(f"  [{status}] {m['slug']:22s} ({m['display_name']}){detail}")
        print(f"          guide: {m['readme']} | runbook: {m['runbook']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args()
    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_text(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
