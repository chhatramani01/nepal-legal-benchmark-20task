#!/usr/bin/env python3
"""Run a Hugging Face causal language model on the Nepal Legal Benchmark
(20 tasks) and score it with the deterministic scorer in src/evaluate.py.

Prompt format (exactly as scored):  instruction + "\\n\\n" + input
Generation is greedy (temperature 0) and short: the model only needs to
emit the option letter / label / short answer. Raw generations are saved
to predictions.jsonl, so scoring is reproducible without re-running the
model.

Usage (local / server, GPU recommended for models > 1B):
    pip install -r requirements.txt
    python src/run_evaluation.py --model chhatramani/nyayalm-200m \
        --output-dir results/nyayalm-200m

    # quick smoke test, no model download:
    python src/run_evaluation.py --baseline random --max-examples 100 \
        --data data/nepal_legal_bench_20task.jsonl --output-dir results/smoke

    # evaluate a local checkpoint directory:
    python src/run_evaluation.py --model ./checkpoints/nyayalm-step-10000 \
        --output-dir results/local

    # evaluate only one task / language:
    python src/run_evaluation.py --model <HF_ID> --task mcqa --language en

The benchmark is HELD OUT. Never train on data/nepal_legal_bench_20task.jsonl
or on predictions derived from it. See README.md and src/decontaminate.py.
"""
import argparse, collections, importlib.util, json, os, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DATASET = "chhatramani/nepal-legal-benchmark-20task"


def load_scorer():
    """Import score_one / random_baseline from src/evaluate.py without
    requiring the repo layout on sys.path."""
    spec = importlib.util.spec_from_file_location("bench_evaluate", HERE / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_rows(args):
    if args.data:
        from pathlib import Path as _P
        if _P(args.data).is_dir():
            rows = []
            for _f in sorted(_P(args.data).glob("*.jsonl")):
                rows += [json.loads(l) for l in open(_f, encoding="utf-8")]
        else:
            rows = [json.loads(l) for l in open(args.data, encoding="utf-8")]
    else:
        from datasets import load_dataset
        ds = load_dataset(args.dataset, split=args.split)
        rows = [dict(r) for r in ds]
    if args.task:
        rows = [r for r in rows if r["task"] == args.task]
    if args.language:
        rows = [r for r in rows if r["language"] == args.language]
    if args.domain:
        rows = [r for r in rows if r["domain"] == args.domain]
    if args.max_examples:
        rows = rows[: args.max_examples]
    if not rows:
        raise SystemExit("No benchmark rows selected. Check --task/--language/--domain filters.")
    return rows


def baseline_predictions(rows, kind, seed=0):
    rng = random.Random(seed)
    out = []
    for r in rows:
        if kind == "gold":
            pred = f"{r['correct_answer']}. {r['label']}" if r["options"] else r["label"]
        elif kind == "first":
            pred = "A" if r["options"] else r["label"]
        elif kind == "random":
            pred = rng.choice(r["options"]) if r["options"] else "zzz"
            if r["task"] == "true_false":
                pred = rng.choice(["True", "False"])
        else:
            raise ValueError(kind)
        out.append({"id": r["id"], "prediction": pred})
    return out


def model_predictions(rows, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32}[args.dtype]
    print(f"Loading model {args.model} (dtype={args.dtype}, device_map={args.device_map}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=args.trust_remote_code,
        device_map=args.device_map, low_cpu_mem_usage=True,
    )
    model.eval()
    device = next(model.parameters()).device
    print(f"Model on {device}. Generating for {len(rows)} rows, "
          f"batch={args.batch_size}, max_new_tokens={args.max_new_tokens}.", flush=True)

    preds = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        prompts = []
        for r in batch:
            prompt = r["instruction"] + "\n\n" + r["input"]
            if args.chat_template:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True)
            prompts.append(prompt)
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_length).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
            )
        for r, seq in zip(batch, out):
            gen = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            preds.append({"id": r["id"], "prediction": gen.strip()})
        print(f"  {min(start + args.batch_size, len(rows))}/{len(rows)}", flush=True)
    return preds


def score(rows, preds, scorer):
    pred_map = {p["id"]: p.get("prediction", "") for p in preds}
    by_task = collections.defaultdict(list)
    by_domain = collections.defaultdict(list)
    by_lang = collections.defaultdict(list)
    base_sum, correct = 0.0, 0
    for r in rows:
        ok = scorer.score_one(r, pred_map.get(r["id"], ""))
        correct += ok
        base_sum += scorer.random_baseline(r)
        by_task[r["task"]].append(ok)
        by_domain[r["domain"]].append(ok)
        by_lang[r["language"]].append(ok)

    def agg(d):
        return {k: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
                for k, v in sorted(d.items())}

    return {"n": len(rows), "overall_accuracy": round(correct / len(rows), 4),
            "random_baseline": round(base_sum / len(rows), 4),
            "by_task": agg(by_task), "by_domain": agg(by_domain),
            "by_language": agg(by_lang)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=None,
                    help="Hugging Face model id or local checkpoint path. "
                         "Not needed with --baseline.")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--split", default="test")
    ap.add_argument("--data", default=None,
                    help="Local JSONL file, or a directory of shard JSONL files, "
                         "instead of the Hugging Face dataset (default: the data/ directory).")
    ap.add_argument("--max-examples", type=int, default=None)
    ap.add_argument("--task", default=None, help="Evaluate only one task, e.g. mcqa.")
    ap.add_argument("--language", default=None, help="Filter: en / ne / ne-en.")
    ap.add_argument("--domain", default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--chat-template", action="store_true",
                    help="Wrap the prompt in the tokenizer chat template "
                         "(for instruction-tuned chat models only).")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--baseline", default=None, choices=["random", "first", "gold"],
                    help="Skip model loading; emit baseline predictions (smoke test).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default="results")
    args = ap.parse_args()

    if args.data is None and (ROOT / "data" / "nepal_legal_bench_20task.jsonl").exists():
        args.data = str(ROOT / "data" / "nepal_legal_bench_20task.jsonl")
    elif args.data is None and (ROOT / "data").is_dir():
        args.data = str(ROOT / "data")
    if args.baseline is None and not args.model:
        ap.error("--model is required unless --baseline is given")

    rows = load_rows(args)
    print(f"Evaluating {len(rows)} rows from "
          f"{args.data or args.dataset + ':' + args.split}.", flush=True)
    scorer = load_scorer()
    if args.baseline:
        preds = baseline_predictions(rows, args.baseline, seed=args.seed)
    else:
        preds = model_predictions(rows, args)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    report = score(rows, preds, scorer)
    report["model"] = args.model or f"baseline:{args.baseline}"
    report["dataset"] = args.data or args.dataset
    report["prompt"] = 'instruction + "\\n\\n" + input'
    with open(out_dir / "results.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved predictions to {out_dir / 'predictions.jsonl'} "
          f"and results to {out_dir / 'results.json'}.")


if __name__ == "__main__":
    main()
