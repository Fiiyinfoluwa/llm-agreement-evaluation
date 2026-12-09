#!/usr/bin/env python3
"""Recompute and check descriptive inter-model agreement from stored JSONL files.

Standard library only; no API requests are made.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def as_index(rows, label):
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), f"Duplicate scenario IDs in {label}"
    return {r["id"]: r for r in rows}


def phase1():
    a = as_index(read_jsonl(ROOT/"phase1/a_results.jsonl"), "phase1 A")
    b = as_index(read_jsonl(ROOT/"phase1/b_results.jsonl"), "phase1 B")
    gold = as_index(read_jsonl(ROOT/"phase1/reference_cases.jsonl"), "phase1 reference")
    assert set(a) == set(b) == set(gold) and len(a) == 54
    action = sum(a[k]["action"] == b[k]["action"] for k in gold)
    all_labels = sum(all(a[k][f] == b[k][f] for f in ("eligibility", "fit", "action")) for k in gold)
    assert (action, all_labels) == (49, 46)
    print(f"Phase 1: action agreement {action}/54; full triple agreement {all_labels}/54")


def phase2():
    a = as_index(read_jsonl(ROOT/"phase2/a_phase2.jsonl"), "phase2 A")
    b = as_index(read_jsonl(ROOT/"phase2/b_phase2.jsonl"), "phase2 B")
    gold = as_index(read_jsonl(ROOT/"phase2/phase2_reference_cases.jsonl"), "phase2 reference")
    assert set(a) == set(b) == set(gold) and len(a) == 30
    action = action_product = all_six = elig = fit = 0
    for k in gold:
        x,y=a[k]["response"],b[k]["response"]
        assert not a[k].get("validation_errors") and not b[k].get("validation_errors")
        assert a[k]["prompt_hash"] == b[k]["prompt_hash"]
        assert a[k]["case_hash"] == b[k]["case_hash"]
        action += x["action"] == y["action"]
        action_product += x["action"] == y["action"] and x["selected_product"] == y["selected_product"]
        xp = {p["product"]: p for p in x["products"]}
        yp = {p["product"]: p for p in y["products"]}
        assert set(xp) == set(yp) == set(gold[k]["candidates"])
        this_case_same = True
        for product in gold[k]["candidates"]:
            e = xp[product]["eligibility"] == yp[product]["eligibility"]
            f = xp[product]["fit"] == yp[product]["fit"]
            elig += e
            fit += f
            this_case_same &= e and f
        all_six += this_case_same
    assert (action, action_product, elig, fit, all_six) == (28, 27, 88, 82, 23)
    print(f"Phase 2: final-action agreement {action}/30; action+product {action_product}/30")
    print(f"Phase 2: eligibility {elig}/90; fit {fit}/90; all six labels {all_six}/30")

if __name__ == "__main__":
    phase1()
    phase2()
    print("Verified against stored raw outputs.")
