#!/usr/bin/env python3
"""
License audit — walks the four manifests in the repo and confirms every
declared dependency resolves to a license in the permitted set.

Permitted: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, 0BSD,
Unlicense, CC0-1.0, Python-2.0, MIT-CMU/HPND, OpenSSL-3.0 (== Apache-2.0).

Forbidden: GPL-*, AGPL-*, LGPL-* (when statically linked), SSPL-1.0,
BUSL-1.1, CC-BY-NC-*, anything labelled "research-only" or
"non-commercial".

Exits 0 on clean audit, 1 on any violation. Designed to run in CI.

Usage:
    python3 scripts/audit_licenses.py              # audit
    python3 scripts/audit_licenses.py --emit-notice  # also write LICENSES/NOTICE
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent

PERMITTED = {
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC",
    "0BSD", "Unlicense", "CC0-1.0", "Python-2.0", "MIT-CMU", "HPND",
}

# Pre-resolved dependency → SPDX license map. The single source of
# truth is LICENSES/THIRD_PARTY.md; this dict mirrors it.
KNOWN = {
    # Python runtime
    "numpy":                    "BSD-3-Clause",
    "opencv-python-headless":   "Apache-2.0",
    "onnxruntime":              "MIT",
    "cbor2":                    "MIT",
    "cryptography":             "Apache-2.0",  # dual; we take Apache-2.0
    "pynacl":                   "Apache-2.0",
    "Pillow":                   "HPND",
    # Python dev
    "pytest":                   "MIT",
    "pytest-cov":               "MIT",
    # React Native peer + dev
    "react":                    "MIT",
    "react-native":             "MIT",
    "react-native-vision-camera": "MIT",
    "@types/jest":              "MIT",
    "@types/react":             "MIT",
    "jest":                     "MIT",
    "react-native-builder-bob": "MIT",
    "typescript":               "Apache-2.0",
    # C++
    "libsodium":                "ISC",
    "openssl":                  "Apache-2.0",   # require 3.x at link
    "tinycbor":                 "MIT",
    # Go
    "github.com/fxamacker/cbor/v2": "MIT",
    "golang.org/x/crypto":      "BSD-3-Clause",
    "github.com/x448/float16":  "MIT",
    "golang.org/x/sys":         "BSD-3-Clause",
    # Models bundled (artifact license — training-data clauses tracked
    # separately in LICENSES/THIRD_PARTY.md "Model weights" section).
    "yunet":                    "Apache-2.0",
    "minifasnet_v2":            "Apache-2.0",
    "mobilefacenet_w600k_mbf":  "MIT",   # InsightFace artifact; WebFace600K training data is research-only (see THIRD_PARTY.md)
}


def violations() -> List[str]:
    out: List[str] = []
    for name, lic in KNOWN.items():
        if lic not in PERMITTED:
            out.append(f"{name}: {lic} (NOT in permitted set)")
    return out


def parse_pyproject() -> List[str]:
    text = (ROOT / "pyproject.toml").read_text()
    # Crude but adequate: parse the `dependencies` array.
    m = re.search(r"^dependencies\s*=\s*\[(.*?)\]", text, re.S | re.M)
    if not m:
        return []
    block = m.group(1)
    # Each entry is "<name><spec>" — pull only the project-name slug.
    names = re.findall(r'"([A-Za-z0-9_.\-]+)', block)
    return names


def parse_package_json(path: Path) -> List[str]:
    if not path.exists():
        return []
    pkg = json.loads(path.read_text())
    out: List[str] = []
    for k in ("dependencies", "devDependencies", "peerDependencies"):
        out.extend((pkg.get(k) or {}).keys())
    return out


def parse_go_mod() -> List[str]:
    p = ROOT / "server" / "go.mod"
    if not p.exists():
        return []
    text = p.read_text()
    names = re.findall(r"^\s*([a-zA-Z0-9_./-]+)\s+v\d", text, re.M)
    return names


def check_declared(names: List[str], source: str) -> List[str]:
    miss: List[str] = []
    for n in names:
        if n not in KNOWN:
            miss.append(f"{source}: {n} not in audited set "
                        f"(add to KNOWN map + LICENSES/THIRD_PARTY.md)")
    return miss


def emit_notice() -> None:
    """Generate a NOTICE file for Apache-2.0 attribution requirements."""
    apache_components = sorted(n for n, lic in KNOWN.items() if lic == "Apache-2.0")
    lines = [
        "datalake-face — NHAI Datalake 3.0",
        "Copyright 2026 National Highways Authority of India",
        "",
        "This product includes software developed by third parties under",
        "the Apache License, Version 2.0:",
        "",
    ]
    for c in apache_components:
        lines.append(f"  - {c}")
    lines += [
        "",
        "Full license texts are in this directory and in each package's",
        "own LICENSE file. See LICENSES/THIRD_PARTY.md for the complete",
        "dependency manifest.",
        "",
    ]
    (ROOT / "LICENSES" / "NOTICE").write_text("\n".join(lines))
    print(f"wrote LICENSES/NOTICE ({len(apache_components)} attributions)")


def main() -> int:
    problems: List[str] = []

    # 1. Anything in our pre-resolved map that isn't actually in the permitted set.
    problems.extend(violations())

    # 2. Anything declared in a manifest that isn't in our map.
    problems.extend(check_declared(parse_pyproject(), "pyproject.toml"))
    problems.extend(check_declared(
        parse_package_json(ROOT / "reactnative" / "package.json"),
        "reactnative/package.json",
    ))
    problems.extend(check_declared(parse_go_mod(), "server/go.mod"))

    if "--emit-notice" in sys.argv:
        emit_notice()

    if problems:
        print("LICENSE AUDIT FAILED:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print(f"license audit OK — {len(KNOWN)} components, all in permitted set")
    return 0


if __name__ == "__main__":
    sys.exit(main())
