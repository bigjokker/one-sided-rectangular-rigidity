"""Verify SHA-256 digests listed in SHA256SUMS next to this script.

Python 3.10+, standard library only, no network, no file writes.
Format: "<64 lowercase/uppercase hex digits>  <relative path with />" per line.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import sys
import re

if not __debug__:
    raise RuntimeError("Assertions are required; run without -O or -OO.")
if sys.version_info < (3, 10):
    raise RuntimeError(f"Python 3.10+ required; found {sys.version_info[0]}.{sys.version_info[1]}")


# Keep the inventory independent of the checksum file. Local notes and
# build products outside this set are ignored.
REQUIRED = {
    ".gitattributes",
    ".gitignore",
    "CITATION.cff",
    "LICENSE.md",
    "LICENSES/CC-BY-4.0.txt",
    "LICENSES/MIT.txt",
    "README.md",
    "VERIFY.md",
    "check.py",
    "expected_output.txt",
    "integrity.py",
    "paper.pdf",
    "paper.tex",
}


def main() -> int:
    root = Path(__file__).resolve().parent
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        print("FAIL integrity: SHA256SUMS not found", file=sys.stderr)
        return 1
    checked = 0
    errors = []
    seen = set()
    for lineno, line in enumerate(sums_path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", line)
        if match is None:
            errors.append(f"line {lineno}: malformed entry")
            continue
        digest, rel = match.groups()
        if rel not in REQUIRED or rel in seen:
            errors.append(f"line {lineno}: unexpected or repeated path {rel!r}")
            continue
        seen.add(rel)
        expected = digest.lower()
        target = (root / rel).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError:
            errors.append(f"line {lineno}: path escapes root {rel!r}")
            continue
        if not target.is_file():
            errors.append(f"line {lineno}: missing file {rel}")
            continue
        actual = sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"line {lineno}: digest mismatch for {rel} ({actual} != {expected})")
            continue
        checked += 1
    errors.extend(f"omitted entry: {name}" for name in sorted(REQUIRED - seen))
    if errors:
        for err in errors:
            print(f"FAIL integrity: {err}", file=sys.stderr)
        return 1
    print(f"PASS integrity: {checked} files verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
