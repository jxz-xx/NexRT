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

"""Open-source repository hygiene and structural integrity checks for NexRT.

Checks performed:
  1. English-only policy: zero raw CJK characters in repository text files.
  2. No internal paths, private registries, internal fork names, or job IDs.
  3. No locally configured private project names.
  4. No leaked credentials or private keys.
  5. Apache-2.0 license header present on all first-party ``.py``, ``.cu``,
     ``.cuh``, and ``.sh`` files (excluding ``vendor/`` directories).
  6. No stray compiled/checkpoint/archive binaries or oversized files (>2 MiB
     outside ``assets/``).
  7. Every local ``#include "..."`` in first-party CUDA files resolves on disk.
  8. Every ``nexrt.*`` Python import resolves to an existing module/package.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
SELF_REL = "tools/check_repo_hygiene.py"

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3000-\u303f\uff00-\uffef]")
INTERNAL_RE = re.compile(
    r"(/(?:gpfs|Users|home)/[\w.-]+/|\b[\w.-]+\.(?:svc\.cluster\.local|internal)\b|"
    r"\b(?:j-\d{9,}-\d+|job-[a-f0-9]{12}-\d{14})\b)",
    re.IGNORECASE,
)
# Supply site-specific names as a comma-separated list outside the repository.
PRIVATE_NAMES = tuple(
    item.strip().casefold()
    for item in os.environ.get("NEXRT_PRIVATE_NAMES", "").split(",")
    if item.strip()
)
SECRET_RE = re.compile(
    r"(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----)"
)
LOCAL_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)

FORBIDDEN_EXTS = {
    ".so",
    ".o",
    ".a",
    ".cubin",
    ".fatbin",
    ".pt",
    ".pth",
    ".safetensors",
    ".bin",
    ".zip",
    ".tar",
    ".whl",
    ".pyc",
    ".pyo",
    ".ncu-rep",
    ".nsys-rep",
    ".sqlite",
}
BINARY_EXTS = {".png", ".gif", ".jpg", ".jpeg", ".webp", ".ico", ".gz", ".pdf"}
HEADER_EXTS = {".py", ".cu", ".cuh", ".sh"}
MAX_NON_ASSET_BYTES = 2 * 1024 * 1024


def _iter_repo_files() -> list[Path]:
    proc = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-co", "--exclude-standard"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        files = []
        for line in proc.stdout.splitlines():
            p = REPO_ROOT / line
            if p.is_file():
                files.append(p)
        return sorted(files)
    return sorted(
        p for p in REPO_ROOT.rglob("*") if p.is_file() and ".git" not in p.parts
    )


def _is_vendor(rel: str) -> bool:
    return "/vendor/" in f"/{rel}"


def _module_exists(mod: str) -> bool:
    parts = mod.split(".")
    base = REPO_ROOT.joinpath(*parts)
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def main() -> int:
    errors: list[str] = []
    files = _iter_repo_files()

    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        ext = path.suffix.lower()
        size = path.stat().st_size

        if ext in FORBIDDEN_EXTS:
            errors.append(f"[binary] forbidden artifact tracked/present: {rel}")
            continue

        if not rel.startswith("assets/") and size > MAX_NON_ASSET_BYTES:
            errors.append(f"[size] file exceeds 2 MiB ({size} bytes): {rel}")

        if ext in BINARY_EXTS:
            continue

        raw = path.read_bytes()
        if b"\x00" in raw[:4096]:
            errors.append(f"[binary] unexpected binary content: {rel}")
            continue

        text = raw.decode("utf-8", errors="replace")

        if rel != SELF_REL:
            for idx, line in enumerate(text.splitlines(), 1):
                if CJK_RE.search(line):
                    errors.append(f"[english-only] CJK character at {rel}:{idx}: {line.strip()[:80]}")
                    break
                if INTERNAL_RE.search(line):
                    errors.append(f"[internal-ref] internal token at {rel}:{idx}: {line.strip()[:80]}")
                    break
                if PRIVATE_NAMES and any(name in line.casefold() for name in PRIVATE_NAMES):
                    errors.append(f"[branding] private name at {rel}:{idx}: {line.strip()[:80]}")
                    break
                if SECRET_RE.search(line):
                    errors.append(f"[secret] potential credential at {rel}:{idx}")
                    break

        if ext in HEADER_EXTS and not _is_vendor(rel):
            if "Apache License, Version 2.0" not in text[:700]:
                errors.append(f"[license] missing Apache-2.0 header: {rel}")

        # Verify local CUDA #include "..." targets exist
        if ext in {".cu", ".cuh"} and not _is_vendor(rel):
            # Include search paths: current dir, model's kernels/ dir, model root
            parts = path.relative_to(REPO_ROOT).parts
            search_dirs = [path.parent]
            if len(parts) >= 4 and parts[0] == "nexrt" and parts[1] == "models":
                model_root = REPO_ROOT / parts[0] / parts[1] / parts[2]
                search_dirs.extend([model_root / "kernels", model_root])
            for inc in LOCAL_INCLUDE_RE.findall(text):
                if not any((d / inc).is_file() for d in search_dirs):
                    errors.append(f"[cuda-include] unresolved include {inc!r} in {rel}")

        # Verify Python syntax and local nexrt.* imports
        if ext == ".py":
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError as exc:
                errors.append(f"[syntax] {rel}:{exc.lineno}: {exc.msg}")
                continue
            pkg_parts = list(path.relative_to(REPO_ROOT).with_suffix("").parts)[:-1]
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "nexrt" or alias.name.startswith("nexrt."):
                            if not _module_exists(alias.name):
                                errors.append(f"[import] {rel}:{node.lineno}: missing module {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        if node.level > len(pkg_parts):
                            continue
                        base_parts = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                        if node.module:
                            target = ".".join(base_parts + node.module.split("."))
                            if target.startswith("nexrt.") and not _module_exists(target):
                                errors.append(f"[import] {rel}:{node.lineno}: missing relative module {target}")
                    elif node.module and (node.module == "nexrt" or node.module.startswith("nexrt.")):
                        if not _module_exists(node.module):
                            errors.append(f"[import] {rel}:{node.lineno}: missing module {node.module}")

    if errors:
        print(f"FAIL: {len(errors)} hygiene issue(s) found:", file=sys.stderr)
        for item in errors:
            print(" ", item, file=sys.stderr)
        return 1

    print(f"PASS: checked {len(files)} files with 0 hygiene or structural issues.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
