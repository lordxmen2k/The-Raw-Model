#!/usr/bin/env python3
"""Check that the toolchain the listings need is present and pinned.

The listing gate re-runs every listing, so a missing dependency shows up
as a failure, but it shows up as a failure that looks like a changed
output, which is a confusing way to learn that torch is not installed.

This script says so plainly instead.

Usage:
    python3 build/check_env.py
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REQ = ROOT / "requirements.txt"

WANTED = {}
for line in REQ.read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if line and not line.startswith("#") and "==" in line:
        name, version = line.split("==", 1)
        WANTED[name.strip()] = version.strip()


def main():
    missing = []
    wrong = []
    for name, version in sorted(WANTED.items()):
        try:
            mod = __import__(name)
        except Exception:
            missing.append(name)
            continue
        got = getattr(mod, "__version__", None)
        if got and version not in got and got not in version:
            wrong.append("%s (want %s, have %s)" % (name, version, got))
    if missing:
        print("MISSING: %s" % ", ".join(missing))
        print()
        print("The listings cannot run without them. Install with:")
        print("  pip install torch --index-url https://download.pytorch.org/whl/cpu")
        print("  pip install -r requirements.txt")
        return 1
    if wrong:
        print("VERSION MISMATCH: %s" % "; ".join(wrong))
        print()
        print("A different version may change the output in the last place.")
        print("Re-record deliberately and read the diff:")
        print("  python3 build/check_listings.py --write")
        return 1
    print("toolchain ok: %s" % ", ".join(sorted(WANTED)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
