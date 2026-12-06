"""Run the real HazardWise pipeline on the labelled addresses and save each report as a fixture.

Run this on the machine that has the HazardWise data cache:

    set HW_HAZARDWISE=C:\\path\\to\\hazardwise        (Windows; use export on Linux/macOS)
    python scripts/make_fixtures.py                  # all addresses in evals/labels.csv
    python scripts/make_fixtures.py --only "Connaught Drive, Jasper, AB"

Each report is written to fixtures/reports/<slug>.json. Commit those files: they let the
tests, the evals, Docker and CI run anywhere without the data cache.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hwagent.backends import AddressNotFound, LiveBackend  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", help="address to run (repeatable)")
    ap.add_argument("--labels", default=ROOT / "evals" / "labels.csv")
    ap.add_argument("--out", default=ROOT / "fixtures" / "reports")
    a = ap.parse_args()
    hw = os.getenv("HW_HAZARDWISE")
    if not hw:
        print("Set HW_HAZARDWISE to the folder of your hazardwise repo first.")
        return 2
    backend = LiveBackend(hw, save_to=a.out)
    addrs = a.only or [r["address"] for r in csv.DictReader(open(a.labels, encoding="utf-8"))]
    ok = 0
    for addr in addrs:
        t0 = time.perf_counter()
        try:
            rep = backend.get_report(addr)
            ok += 1
            print(f"OK   {addr:<50} flood={rep.get('risk_class')} fire={rep['fire']['risk_class']} "
                  f"({time.perf_counter() - t0:.0f}s)")
        except AddressNotFound as exc:
            print(f"FAIL {addr:<50} {exc}")
    print(f"\n{ok}/{len(addrs)} saved to {a.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
