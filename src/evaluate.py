#!/usr/bin/env python3
"""Evaluate NyayaLM (or any model) on nepal_legal_bench.jsonl.

Usage:
  1. Generate predictions: one JSONL with {"id": ..., "prediction": "<model output text>"}
     Prompt the model with:  instruction + "\\n\\n" + input  (exactly as in the file).
  2. Score:
       python evaluate.py --gold nepal_legal_bench.jsonl --pred predictions.jsonl [--out results.json]

Scoring (deterministic, no LLM judge):
  * Choice tasks (mcqa / reading_comprehension / act_identification /
    section_matching / terminology, plus the 20-task additions
    statutory_interpretation_mcq / penalty_range_mcq /
    jurisdiction_identification / fundamental_right_identification /
    remedy_identification / legal_translation_in_context /
    judgement_outcome_prediction / judgement_subject_identification /
    judgement_bench_identification / writ_type_identification): first
    A-E letter in the prediction.
    Also accepts the exact option text as the first line.
  * true_false: first occurrence of True/False (case-insensitive).
  * legal_nli / clause_classification: first occurrence of a label.
  * short_answer_qa: normalised exact match against `label` or any
    `acceptable_answers` (lowercase, strip punctuation/articles, Devanagari
    digits normalised to ASCII digits).
Reports overall accuracy, per-task, per-domain, per-language accuracy, and
the random-guessing baseline (1/n_options, 50% for TF, 1/3 NLI, 1/5 clause).
This is evaluation only — never train on this file.
"""
import argparse, json, re, collections, unicodedata

DEV2ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
def norm_text(s):
    s = (s or "").translate(DEV2ASCII).lower()
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(the|a|an)\s+", "", s)
    return s

LETTERS = ["A", "B", "C", "D", "E"]
CHOICE = {"mcqa", "reading_comprehension", "act_identification", "section_matching", "terminology",
          "statutory_interpretation_mcq", "penalty_range_mcq", "jurisdiction_identification",
          "fundamental_right_identification", "remedy_identification", "legal_translation_in_context",
          "judgement_outcome_prediction", "judgement_subject_identification",
          "judgement_bench_identification", "writ_type_identification"}
SHORT = {"short_answer_qa", "limitation_period_qa"}

def score_one(row, pred):
    p = pred or ""
    task = row["task"]
    if task in CHOICE:
        m = re.search(r"\b([A-E])\b", p)
        if m:
            return m.group(1) == row["correct_answer"]
        # fallback: exact option text on first line
        first = norm_text(p.splitlines()[0] if p.splitlines() else "")
        return first == norm_text(row["label"])
    if task == "true_false":
        m = re.search(r"\b(true|false)\b", p, re.IGNORECASE)
        return bool(m) and m.group(1).lower() == row["label"].lower()
    if task in ("legal_nli", "clause_classification"):
        pn = norm_text(p)
        for lab in row["options"]:
            if norm_text(lab) in pn.split() or norm_text(lab) == pn.split()[0] if pn.split() else False:
                return lab == row["label"]
        # substring fallback on first 60 chars
        head = pn[:60]
        for lab in row["options"]:
            if norm_text(lab) in head:
                return lab == row["label"]
        return False
    if task in SHORT:
        pn = norm_text(p.splitlines()[0] if p.splitlines() else p)
        golds = [row["label"]] + list(row.get("acceptable_answers") or [])
        return any(pn == norm_text(g) for g in golds)
    raise ValueError(task)

def random_baseline(row):
    if row["task"] == "true_false": return 0.5
    if row["task"] == "legal_nli": return 1/3
    if row["task"] == "clause_classification": return 0.2
    if row["task"] in SHORT: return 0.0
    return 1/len(row["options"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="nepal_legal_bench.jsonl",
                    help="A JSONL file, or a directory of shard JSONL files (e.g. data/).")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    gold = {}
    import os
    from pathlib import Path
    gold_paths = sorted(Path(a.gold).glob("*.jsonl")) if os.path.isdir(a.gold) else [a.gold]
    for gp in gold_paths:
        for line in open(gp, encoding="utf-8"):
            r = json.loads(line)
            gold[r["id"]] = r
    preds = [json.loads(l) for l in open(a.pred, encoding="utf-8")]
    pred_map = {p["id"]: p.get("prediction", "") for p in preds}
    missing = [i for i in gold if i not in pred_map]
    if missing:
        print(f"WARNING: {len(missing)} gold ids have no prediction (scored as wrong).")
    by_task, by_domain, by_lang = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    base_sum, total, correct = 0.0, 0, 0
    per_id = {}
    for gid, row in gold.items():
        ok = score_one(row, pred_map.get(gid, ""))
        correct += ok; total += 1; base_sum += random_baseline(row)
        by_task[row["task"]].append(ok); by_domain[row["domain"]].append(ok); by_lang[row["language"]].append(ok)
        per_id[gid] = ok
    def agg(d): return {k: {"n": len(v), "accuracy": round(sum(v)/len(v), 4)} for k, v in sorted(d.items())}
    report = {"n": total, "overall_accuracy": round(correct/total, 4) if total else 0,
              "random_baseline": round(base_sum/total, 4) if total else 0,
              "by_task": agg(by_task), "by_domain": agg(by_domain), "by_language": agg(by_lang)}
    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
