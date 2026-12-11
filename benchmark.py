"""Reproducible benchmark: does the gate certify the right answer, and does it refuse the wrong ones?

Arms on the same items:

  containment   the common industry rule: if the answer text appears in the evidence, accept it.
  first_span    the cheap deterministic baseline: return the first candidate of the required type.
  gate          this package.

The metric that matters is CERTIFIED PRECISION over gold answers AND decoys: of everything the gate
accepts, what fraction is right. Reporting "of the answers I accepted, how many did I accept" would be
arithmetic theatre, and this project has already been burned by exactly that once.

    python benchmark.py
    python benchmark.py --json
    python benchmark.py --require-floor 90

Exit codes: 0 pass, 1 the precision floor was not met, 2 the data is missing.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aii_verifier.gate import (canon, candidates, judge, norm_number,  # noqa: E402
                               required_type)

DATA = os.path.join(HERE, "data", "benchmark.jsonl")


def load(path):
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def arm_containment(item):
    """Industry default: accept when the answer text appears in the evidence."""
    return canon(item["gold"]) in canon(item["note"])


def arm_first_span(item):
    """Cheap deterministic rule: the first candidate of the required type."""
    cs = candidates(item["note"], required_type(item["question"]))
    return cs[0]["text"] if cs else None


def run(items):
    rows = []
    for it in items:
        v = judge(it["question"], it["note"], it["gold"])
        first = arm_first_span(it)
        rows.append({
            "gold": it["gold"],
            "gate": v.status,
            "gate_ok": v.ok,
            "containment_accepts": arm_containment(it),
            "first_span": first,
            "first_span_correct": (first is not None
                                   and norm_number(first) == norm_number(it["gold"])),
            "decoys": it.get("wrong", []),
        })
    return rows


def certified_decoys(items):
    """Wrong-but-in-evidence answers the gate certified. This is the lethal list."""
    out = []
    for it in items:
        for w in it.get("wrong", []):
            if judge(it["question"], it["note"], w).ok:
                out.append({"question": it["question"], "decoy": w, "gold": it["gold"]})
    return out


def summarise(rows, items):
    n = len(rows)
    certified = [r for r in rows if r["gate_ok"]]
    decoys = certified_decoys(items)
    cert_gold, cert_decoy = len(certified), len(decoys)
    total_cert = cert_gold + cert_decoy

    decoy_trials = sum(len(r["decoys"]) for r in rows)
    status = {}
    for r in rows:
        status[r["gate"]] = status.get(r["gate"], 0) + 1

    return {
        "items": n,
        "decoy_trials": decoy_trials,
        "certified_gold": cert_gold,
        "certified_decoy": cert_decoy,
        "certified_total": total_cert,
        "precision_pct": round(100.0 * cert_gold / total_cert, 1) if total_cert else None,
        "coverage_pct": round(100.0 * cert_gold / n, 1) if n else None,
        "decoy_rejection_pct": (round(100.0 * (1 - cert_decoy / decoy_trials), 1)
                                if decoy_trials else None),
        "containment_accepts_pct": round(100.0 * sum(1 for r in rows if r["containment_accepts"]) / n, 1),
        "first_span_correct_pct": round(100.0 * sum(1 for r in rows if r["first_span_correct"]) / n, 1),
        "status_counts": status,
        "failures": decoys,
    }


def main():
    ap = argparse.ArgumentParser(description="benchmark the aii_verifier gate")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--require-floor", type=float, default=None,
                    help="exit 1 if certified precision falls below this percentage")
    a = ap.parse_args()

    if not os.path.exists(a.data):
        print("data file missing: %s" % a.data)
        return 2

    items = load(a.data)
    s = summarise(run(items), items)

    if a.json:
        print(json.dumps(s, indent=2))
    else:
        print("=" * 76)
        print("aii_verifier benchmark   items: %d   decoys: %d" % (s["items"], s["decoy_trials"]))
        print("=" * 76)
        print()
        print("  %-40s %s%%   (%d of %d certified were right)"
              % ("certified precision, gold + decoys", s["precision_pct"],
                 s["certified_gold"], s["certified_total"]))
        print("  %-40s %s%%   (%d of %d gold answers certified)"
              % ("coverage of gold answers", s["coverage_pct"], s["certified_gold"], s["items"]))
        print("  %-40s %s%%" % ("decoys rejected (wrong numeral, in-note)", s["decoy_rejection_pct"]))
        print()
        print("  %-40s %s%%" % ("containment accepts (industry default)",
                                 s["containment_accepts_pct"]))
        print("  %-40s %s%%" % ("first-span baseline correct", s["first_span_correct_pct"]))
        print()
        print("  verdict distribution:",
              ", ".join("%s=%d" % (k, v) for k, v in sorted(s["status_counts"].items())))
        if s["failures"]:
            print()
            print("  WRONG answers this gate certified (the failures that matter):")
            for d in s["failures"]:
                print("    gold=%-8s decoy=%-8s q=%s" % (d["gold"], d["decoy"], d["question"][:56]))
        print()
        print("  Containment accepts an answer whenever its text appears in the evidence, so its")
        print("  precision is bounded by one over the number of candidates present. That bound is")
        print("  the reason this package exists.")

    floor = s["precision_pct"] or 0.0
    if a.require_floor is not None and floor < a.require_floor:
        print()
        print("FLOOR FAILED: certified precision %s%% < required %s%%" % (floor, a.require_floor))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
