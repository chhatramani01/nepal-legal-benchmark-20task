#!/usr/bin/env python3
"""Decontaminate an SFT dataset against the held-out Nepal Legal Benchmark.

Checks every SFT example against all 1,000 benchmark items for:
  1. Exact match (normalised) on question/input/output text.
  2. Shared 8-gram overlap (word 8-grams) between SFT text and benchmark
     input/output text -- the check recommended in BUILD_REPORT.md §4.

Corpus-level source sharing is expected; item-level overlap is leakage.
Flagged SFT examples should be dropped before training NyayaLM.

Usage:
  python decontaminate.py --sft sft.jsonl
  python decontaminate.py --sft sft.jsonl --bench nepal_legal_bench.jsonl \
      --out decontamination_report.json --write-cleaned sft_clean.jsonl

SFT input: JSONL (one JSON object per line) or a .json list, or .parquet
(if pyarrow/datasets is installed). Each record may use any of these
fields; all present text fields are concatenated for the check:
  instruction, input, question, prompt, text, output, answer, response,
  completion, label, correct_answer
Records keep their original fields; flagged ids are reported by the
record's `id` field when present, otherwise by line number.

Output: a JSON report with counts, the flagged records (with the
benchmark id(s) they overlap and an example shared 8-gram), and, with
--write-cleaned, a copy of the SFT file with flagged records removed.

This script never trains on, modifies, or uploads the benchmark file.
"""
import argparse
import collections
import json
import re
import unicodedata

DEV2ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
NGRAM = 8

TEXT_FIELDS = ("instruction", "input", "question", "prompt", "text",
               "output", "answer", "response", "completion")


def norm_text(s):
    s = (s or "").translate(DEV2ASCII).lower()
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def ngrams(tokens, n=NGRAM):
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def record_text(rec):
    parts = []
    for f in TEXT_FIELDS:
        v = rec.get(f)
        if isinstance(v, str) and v.strip():
            parts.append(v)
        elif isinstance(v, list):
            parts.extend(str(x) for x in v if str(x).strip())
    # Also catch a messages-style chat record.
    msgs = rec.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                parts.append(m["content"])
    return " ".join(parts)


def load_records(path):
    if path.endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
            return pq.read_table(path).to_pylist()
        except ImportError:
            from datasets import load_dataset
            ds = load_dataset("parquet", data_files=path, split="train")
            return list(ds)
    with open(path, encoding="utf-8") as fh:
        text = fh.read().strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sft", required=True, help="SFT file: .jsonl, .json or .parquet")
    ap.add_argument("--bench", default="nepal_legal_bench.jsonl",
                    help="Benchmark JSONL (default: nepal_legal_bench.jsonl)")
    ap.add_argument("--out", default="decontamination_report.json")
    ap.add_argument("--write-cleaned", default=None,
                    help="Optional path to write the SFT file with flagged records removed")
    ap.add_argument("--min-shared-ngrams", type=int, default=1,
                    help="Shared 8-grams needed to flag a record (default 1)")
    args = ap.parse_args()

    bench = load_records(args.bench)
    bench_norm = {}
    bench_grams = {}  # 8-gram -> set of benchmark ids
    for row in bench:
        bid = str(row.get("id", ""))
        text = norm_text(record_text(row))
        bench_norm[bid] = text
        for g in ngrams(text.split()):
            bench_grams.setdefault(g, set()).add(bid)

    sft = load_records(args.sft)
    flagged = []
    by_reason = collections.Counter()
    for idx, rec in enumerate(sft):
        rid = str(rec.get("id", idx))
        text = norm_text(record_text(rec))
        if not text:
            continue
        reasons = []
        exact_hits = [bid for bid, btext in bench_norm.items()
                      if text and (text == btext or text in btext or btext in text)]
        if exact_hits:
            reasons.append("exact_or_substring_match")
        grams = ngrams(text.split())
        hit_ids = collections.Counter()
        example_gram = None
        for g in grams:
            for bid in bench_grams.get(g, ()):
                hit_ids[bid] += 1
                if example_gram is None:
                    example_gram = g
        shared = {bid: c for bid, c in hit_ids.items() if c >= args.min_shared_ngrams}
        if shared:
            reasons.append("shared_8gram")
        if reasons:
            for r in reasons:
                by_reason[r] += 1
            flagged.append({
                "sft_id": rid, "sft_index": idx,
                "reasons": reasons,
                "exact_benchmark_ids": exact_hits[:5],
                "shared_8gram_benchmark_ids": dict(list(shared.items())[:5]),
                "example_shared_8gram": example_gram,
            })

    flagged_idx = {f["sft_index"] for f in flagged}
    report = {
        "benchmark_file": args.bench, "benchmark_n": len(bench),
        "sft_file": args.sft, "sft_n": len(sft),
        "flagged_n": len(flagged),
        "flagged_by_reason": dict(by_reason),
        "verdict": ("LEAKED: drop flagged records before training"
                    if flagged else "CLEAN: no exact or 8-gram overlap found"),
        "flagged": flagged,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    if args.write_cleaned:
        kept = [rec for i, rec in enumerate(sft) if i not in flagged_idx]
        with open(args.write_cleaned, "w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Wrote cleaned SFT: {len(kept)}/{len(sft)} records -> {args.write_cleaned}")

    print(f"Benchmark: {len(bench)} items | SFT: {len(sft)} records | "
          f"Flagged: {len(flagged)} ({dict(by_reason)})")
    print(report["verdict"])
    print(f"Report: {args.out}")
    return 0 if not flagged else 0  # exit 0 either way; the report carries the verdict


if __name__ == "__main__":
    raise SystemExit(main())
