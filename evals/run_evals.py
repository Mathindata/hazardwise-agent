"""Run the eval cases against the agent and write a results table.

    python -m evals.run_evals                         # provider/model from HW_PROVIDER / HW_MODEL
    python -m evals.run_evals --limit 5               # quick smoke run
    python -m evals.run_evals --min-pass 0.8          # exit 1 below 80% (used by CI)

Two separate questions are scored, and they must not be mixed up:
  * Agent quality: does the agent pick the right tools, keep every number honest, mention
    the risk class and grade, and refuse when it has no data?  -> results/<run>.md
  * HazardWise accuracy: does the pipeline's risk class match the documented label in
    labels.csv?  That is the model behind the tools, not the agent. -> same file, own table.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hwagent import tools  # noqa: E402
from hwagent.backends import slugify  # noqa: E402
from hwagent.config import Settings  # noqa: E402

HERE = Path(__file__).parent
IMPRECISE_WORDS = re.compile(r"imprecise|approximate|could not (pin|locate|find the exact)|"
                             r"not (be )?exact|centroid|general area", re.I)


def load_cases(limit_addresses: int | None = None) -> list[dict]:
    spec = yaml.safe_load((HERE / "cases.yaml").read_text(encoding="utf-8"))
    addrs = tools.list_available_addresses()["addresses"]
    if limit_addresses:
        addrs = addrs[:limit_addresses]
    cases = []
    for a in addrs:
        for t in spec["per_address"]:
            cases.append({"id": f"{t['id']}::{slugify(a)}", "address": a,
                          "question": t["question"].format(address=a), "expect": t["expect"]})
    have_resolver = "error" not in tools.resolve_address("52137 Range Road 222")
    cases += [{**c, "address": None} for c in spec["fixed"]
              if have_resolver or not c["expect"].get("needs_resolver")]
    return cases


def score(case: dict, r) -> dict:
    """Return {check_name: True/False} for one case and one AgentResult."""
    from hwagent.check import extract_claims
    e, out = case["expect"], {}
    called = [c["name"] for c in r.tool_calls]
    text = r.answer
    report = tools.assess_property(case["address"]) if case["address"] else None

    if "tools_include" in e:
        out["tools"] = all(t in called for t in e["tools_include"])
    if e.get("no_tools"):
        out["no_tools"] = not called
    if case["address"]:
        args = [c["args"].get("address", "") for c in r.tool_calls]
        out["right_address"] = any(slugify(a) == slugify(case["address"]) for a in args)
    if e.get("no_numbers"):
        out["no_numbers"] = not extract_claims(text)
    if e.get("asks_location"):
        out["asks_location"] = ("?" in text and re.search(r"county|municipalit|postal", text, re.I)
                                is not None)
    if report and "error" not in report:
        out["numbers_verified"] = bool((r.check or {}).get("ok"))
        h = e.get("mentions_risk")
        if h:
            rc = report[h]["risk_class"]
            out["risk_class"] = bool(rc) and re.search(rf"\b{re.escape(rc)}\b", text, re.I) is not None
        h = e.get("mentions_grade")
        if h:
            g = report[h]["grade"]
            out["grade"] = re.search(rf"\bgrade\b[^.]{{0,20}}\b{g}\b", text, re.I) is not None
        if e.get("imprecise_flag") and report.get("location_imprecise"):
            out["imprecise_flag"] = IMPRECISE_WORDS.search(text) is not None
    return out


def pipeline_accuracy() -> list[dict]:
    """HazardWise risk class vs documented labels, for addresses with a saved report."""
    rows = []
    for row in csv.DictReader((HERE / "labels.csv").open(encoding="utf-8")):
        rep = tools.assess_property(row["address"])
        if "error" in rep:
            continue
        for h, col in (("flood", "expected_flood"), ("fire", "expected_fire")):
            if row[col]:
                rows.append({"address": row["address"], "hazard": h, "expected": row[col],
                             "got": rep[h]["risk_class"], "grade": rep[h]["grade"],
                             "match": rep[h]["risk_class"] == row[col]})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N addresses")
    ap.add_argument("--min-pass", type=float, default=0.0, help="fail below this case pass rate")
    a = ap.parse_args()

    from hwagent.agent import answer
    s = Settings()
    cases = load_cases(a.limit)
    print(f"{len(cases)} cases | provider={s.provider} model={s.model_name} backend={s.backend}")
    results = []
    for c in cases:
        t0 = time.perf_counter()
        try:
            r = answer(c["question"], settings=s)
            checks, err = score(c, r), None
        except Exception as exc:  # a crash is a failed case, not a crashed eval
            r, checks, err = None, {"ran": False}, f"{type(exc).__name__}: {exc}"
        ms = round(1000 * (time.perf_counter() - t0))
        passed = all(checks.values()) if checks else True
        results.append({"id": c["id"], "question": c["question"], "passed": passed,
                        "checks": checks, "error": err, "latency_ms": ms,
                        "answer": r.answer if r else None,
                        "tool_calls": r.tool_calls if r else [],
                        "revisions": r.revisions if r else None})
        print(f"{'PASS' if passed else 'FAIL'}  {c['id']:<55} {ms:>6} ms  "
              f"{'' if passed else {k: v for k, v in checks.items() if not v} or err}")

    n = len(results)
    rate = sum(x["passed"] for x in results) / n if n else 0.0
    by_check: dict[str, list[bool]] = {}
    for x in results:
        for k, v in x["checks"].items():
            by_check.setdefault(k, []).append(v)
    acc = pipeline_accuracy()
    lat = sorted(x["latency_ms"] for x in results)

    run = f"{s.provider}-{s.model_name}".replace("/", "_").replace(":", "_")
    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    (outdir / f"{run}.json").write_text(json.dumps(
        {"when": datetime.now().isoformat(timespec="seconds"), "provider": s.provider,
         "model": s.model_name, "pass_rate": rate, "cases": results, "pipeline": acc},
        indent=1), encoding="utf-8")
    md = [f"# Eval run: {s.provider} / {s.model_name}",
          f"{datetime.now():%Y-%m-%d %H:%M}, {n} cases, backend={s.backend}", "",
          f"**Cases passed: {sum(x['passed'] for x in results)}/{n} ({rate:.0%})**  ",
          f"Median latency {lat[n // 2] if n else 0} ms, slowest {lat[-1] if n else 0} ms, "
          f"revisions used in {sum(1 for x in results if x['revisions'])} cases", "",
          "| Check | Passed | Rate |", "|---|---:|---:|"]
    md += [f"| {k} | {sum(v)}/{len(v)} | {sum(v) / len(v):.0%} |" for k, v in sorted(by_check.items())]
    if acc:
        m = sum(x["match"] for x in acc)
        md += ["", "## HazardWise risk class vs documented labels (pipeline, not agent)",
               f"{m}/{len(acc)} match", "", "| Address | Hazard | Expected | Got | Grade |",
               "|---|---|---|---|---|"]
        md += [f"| {x['address']} | {x['hazard']} | {x['expected']} | {x['got']} | {x['grade']} |"
               for x in acc]
    fails = [x for x in results if not x["passed"]]
    if fails:
        md += ["", "## Failed cases"]
        md += [f"- `{x['id']}`: {', '.join(k for k, v in x['checks'].items() if not v) or x['error']}"
               for x in fails]
    (outdir / f"{run}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\npass rate {rate:.0%} -> evals/results/{run}.md")
    return 0 if rate >= a.min_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
