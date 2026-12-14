#!/usr/bin/env python3
"""Holds the certificates that the driver gives for nonunit_probes.mlir to the exhaustive
oracle (test/fuzz/termination_exhaustive.py, run_batch): every entry is executed, every
invariant of a certificate must hold at each visit of its cut and every rank must fall.
The driver is run by the oracle with the environment of this process, so

  GG_TERM_INV_CEGIS=1 python3 oracle_inv_cegis.py --driver <termination-report>

checks the certificates that hold a synthesized invariant. Exit 1 on a disagreement.
"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))
import termination_exhaustive as te
ap = argparse.ArgumentParser()
ap.add_argument("--driver", required=True)
a = ap.parse_args()
text = open(os.path.join(HERE, "nonunit_probes.mlir")).read()
tally, failed = te.run_batch((a.driver, text, 8, None, te.INDEX_BITS))
print("GG_TERM_INV_CEGIS =", os.environ.get("GG_TERM_INV_CEGIS"))
print(dict(sorted(tally.items())))
for failure in failed:
    print("DISAGREEMENT", failure)
print(len(failed), "disagreements")
sys.exit(1 if failed else 0)
