#!/usr/bin/env python3
"""Downloads the 61 benchmark programs into src/ (they are not kept in this repository).

    fetch.py [--out src]

From test/tacas10-bitvectors/ of https://github.com/mmjb/T2 at the commit below, the names
taken from labels.tsv, each file checked against the SHA-256 recorded in sources.sha256.
"""
import argparse
import hashlib
import os
import urllib.request

COMMIT = "10f137385078750799e28bbb441d2cdca00cb40e"
BASE = f"https://raw.githubusercontent.com/mmjb/T2/{COMMIT}/test/tacas10-bitvectors/"


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(here, "src"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    expected = {}
    with open(os.path.join(here, "sources.sha256")) as f:
        for line in f:
            digest, name = line.split()
            expected[name] = digest
    bad = 0
    for name in sorted(expected):
        data = urllib.request.urlopen(BASE + name, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != expected[name]:
            print("digest differs:", name)
            bad += 1
            continue
        with open(os.path.join(a.out, name), "wb") as f:
            f.write(data)
    print(f"{len(expected) - bad} of {len(expected)} files written to {a.out}")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
