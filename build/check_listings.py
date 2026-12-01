#!/usr/bin/env python3
"""
Run every listing in the book and check that it still prints what the book
says it prints.

Every listing printed in the book is a file under code/. The book includes
the file itself rather than a transcription of it, so a listing cannot drift
from what ran. This script executes each file and compares its standard
output with the expected output recorded next to it in code/expected/.

A mismatch is a build failure. That is the whole point: the book asserts
what the code prints, so if the output moves, the book has moved out of
date and the build must say so rather than let a stale number survive.

Usage:
    python3 build/check_listings.py            # run every listing
    python3 build/check_listings.py --write    # record expected output
    python3 build/check_listings.py ch03       # run one part's listings

The reference machine is two CPU cores and 3 GB of RAM. Every listing in
the book is expected to run there, in the time its "What this costs" box
promises.
"""
import argparse
import difflib
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ROOT / "code"
EXPECTED = CODE / "expected"

DEFAULT_TIMEOUT = 1800


def listings(part=None):
    """Every runnable listing, in book order."""
    out = []
    for path in sorted(CODE.rglob("*.py")):
        if path.name.startswith("_"):
            continue
        rel = path.relative_to(CODE)
        if part and not rel.parts[0].startswith(part):
            continue
        out.append(rel)
    return out


def expected_path(rel):
    return EXPECTED / (rel.with_suffix("").as_posix().replace("/", "_") + ".txt")


def run(rel, timeout):
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "2")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "2")
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
    started = time.time()
    proc = subprocess.run(
        [sys.executable, "-u", str(CODE / rel)],
        cwd=str(CODE / rel.parent),
        capture_output=True, text=True, timeout=timeout, env=env,
    )
    return proc, time.time() - started


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", nargs="?", default=None)
    ap.add_argument("--write", action="store_true",
                    help="record the current output as expected")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    args = ap.parse_args()

    EXPECTED.mkdir(parents=True, exist_ok=True)
    todo = listings(args.part)
    if not todo:
        print("no listings found")
        return 0

    failures = []
    print("running %d listing(s) on %d core(s)"
          % (len(todo), os.cpu_count() or 1))
    for rel in todo:
        label = rel.as_posix()
        # One retry. A listing that has genuinely changed will fail
        # twice, so the retry costs nothing in strictness; it only stops
        # a transient machine hiccup from failing the whole build.
        proc = None
        for attempt in range(2):
            try:
                proc, secs = run(rel, args.timeout)
                break
            except subprocess.TimeoutExpired:
                if attempt == 1:
                    failures.append((label, "TIMEOUT after %ds" % args.timeout))
                    print("  TIMEOUT  %-52s" % label)
        if proc is None:
            continue

        got = proc.stdout
        exp_file = expected_path(rel)

        if args.write:
            exp_file.write_text(got, encoding="utf-8")
            print("  recorded %-52s %6.1fs" % (label, secs))
            continue

        if proc.returncode != 0:
            tail = (proc.stderr or "").strip().splitlines()[-4:]
            failures.append((label, "exit %d: %s" % (proc.returncode,
                                                    " / ".join(tail))))
            print("  FAILED   %-52s exit %d" % (label, proc.returncode))
            continue

        if not exp_file.exists():
            failures.append((label, "no expected output recorded"))
            print("  NOEXPECT %-52s" % label)
            continue

        want = exp_file.read_text(encoding="utf-8")
        if want != got:
            diff = list(difflib.unified_diff(
                want.splitlines(), got.splitlines(),
                fromfile="expected", tofile="got", lineterm="", n=1))
            failures.append((label, "output differs\n" + "\n".join(diff[:24])))
            print("  DIFFERS  %-52s %6.1fs" % (label, secs))
            continue

        print("  ok       %-52s %6.1fs" % (label, secs))

    if args.write:
        print("recorded expected output for %d listing(s)" % len(todo))
        return 0

    if failures:
        print()
        print("=" * 70)
        for label, why in failures:
            print("FAIL %s" % label)
            for line in why.splitlines():
                print("    " + line)
        print("=" * 70)
        print("%d listing(s) failed" % len(failures))
        return 1

    print()
    print("all %d listing(s) ran and printed exactly what the book says" % len(todo))
    return 0


if __name__ == "__main__":
    sys.exit(main())
