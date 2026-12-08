# 🇳🇵 Nepal Legal Benchmark — 20 Tasks

[![Hugging Face dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-dataset-yellow)](https://huggingface.co/datasets/chhatramani/nepal-legal-benchmark-20task)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chhatramani01/nepal-legal-benchmark-20task/blob/main/notebooks/evaluate_in_colab.ipynb)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

A bilingual (Nepali–English) **held-out evaluation benchmark** for Nepal legal
language models — **2,100 items, 20 tasks** — built for **NyayaLM**, a 200M
small bilingual legal model built from scratch. This repo holds the benchmark
file plus everything needed to test and score a model on it: a deterministic
scorer, a Hugging Face model runner, and a Google Colab notebook.

> ⚠️ **Held out — do not train on this data.** Use it only to measure a
> model. See [Decontamination](#decontamination--read-before-training-nyayalm)
> before any training run.

## Quickstart

**In Google Colab (no setup, GPU included):** open the notebook below,
set `MODEL_ID`, and run all cells.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chhatramani01/nepal-legal-benchmark-20task/blob/main/notebooks/evaluate_in_colab.ipynb)

**Locally / on a server:**

```bash
git clone https://github.com/chhatramani01/nepal-legal-benchmark-20task.git
cd nepal-legal-benchmark-20task
pip install -r requirements.txt

# Evaluate a Hugging Face model (replace with your model id):
python src/run_evaluation.py --model chhatramani/nyayalm-200m --output-dir results/nyayalm-200m

# Smoke test without downloading a model (checks the scorer end to end):
python src/run_evaluation.py --baseline random --max-examples 100 \
    --data data/ --output-dir results/smoke

# Score predictions you generated yourself:
python src/evaluate.py --gold data/ --pred predictions.jsonl
```

Prompt format (must match the scorer): `instruction + "\n\n" + input`.
Generation is greedy; the model only needs to emit the option letter, label,
or short answer. Results land in `<output-dir>/results.json` with per-task,
per-domain and per-language accuracy, plus `predictions.jsonl` for audit.

## Repo layout

```
nepal-legal-benchmark-20task/
├── data/
│   ├── nepal_legal_bench_20task-part-*.jsonl  # 2,100 items in 4 shards (see data/README.md)
│   └── README.md                            # shard notes + reconstruction
├── src/
│   ├── evaluate.py                      # deterministic scorer (stdlib only)
│   ├── run_evaluation.py                # download an HF model + generate + score
│   └── decontaminate.py                 # check SFT data against the benchmark
├── notebooks/
│   └── evaluate_in_colab.ipynb          # Colab: download an HF model, evaluate, show results
├── .github/workflows/ci.yml             # scorer smoke test + dataset validation
├── requirements.txt
├── LICENSE                              # CC-BY-4.0
└── CITATION.cff
```

The dataset is also published on Hugging Face
([`chhatramani/nepal-legal-benchmark-20task`](https://huggingface.co/datasets/chhatramani/nepal-legal-benchmark-20task),
single `test` split) — the canonical copy for `load_dataset`. The file here
is identical.

---

## Dataset card

A bilingual (Nepali–English) **held-out evaluation benchmark** for Nepal legal
language models, built for **NyayaLM**, a 200M small bilingual legal model
built from scratch. It is **not** training data: do not fine-tune on it.
Use it only to measure a model, with `evaluate.py`.

This is the expanded successor to
[`chhatramani/nepal-legal-benchmark`](https://huggingface.co/datasets/chhatramani/nepal-legal-benchmark)
(1,000 items, 9 tasks). The original 1,000 items are included **verbatim**
with their original ids (`nyayalm-bench-0001` … `nyayalm-bench-1000`), plus
1,100 new items (`nyayalm-bench-1001` … `nyayalm-bench-2100`) covering
11 additional tasks, including four Supreme Court judgement tasks. The
9-task repo stays live for comparability; use this repo for the full
20-task evaluation.

Format follows the reference benchmark
[`chhatramani/nepal-legal-qa-benchmark_v1`](https://huggingface.co/datasets/chhatramani/nepal-legal-qa-benchmark_v1)
(`instruction` / `input` / `output` / `law_name` / `language`), extended with
the fields a deterministic benchmark needs: `task`, `correct_answer`, `label`,
`options` and provenance/explanation fields. `instruction` is the task
instruction, `input` carries the question (+ passage and options), and
`output` is the scored answer only.

## Dataset format

One JSONL row per item (2,100 rows, single `test` split). Fields are exactly
as in the 9-task benchmark card: `instruction`, `input`, `output`, `task`,
`correct_answer`, `label`, `options`, `law_name`, `law_name_en`, `language`,
`domain`, `source_section`, `section_title`, `context`, `explanation`,
`difficulty`, `acceptable_answers`, `id`, `source`. Prompt the model with
`instruction + "\n\n" + input` and score with `evaluate.py` (extended for
the 20 tasks: gold predictions score 1.0, random baseline ≈ 25.3%).

Languages: Nepali 1,129 · English 770 · Nepali–English 201.
Closed-book rows (empty `context`): 600. Open-book rows: 1,500.

## Tasks (20) — what each one measures

Original 9 tasks:

| Task | n | Format | What it tests |
|---|---|---|---|
| `mcqa` | 200 | 4-option MCQ, closed-book | Statutory knowledge: Constitution, Penal/Civil Codes, Labour, Company, Tax, courts, citizenship/land |
| `reading_comprehension` | 180 | 4-option MCQ + passage | Reading a real section (header/title blanked) and identifying its subject |
| `act_identification` | 120 | 4-option MCQ + passage | Identifying which Act/Regulation a passage comes from |
| `true_false` | 150 | True/False, 75 minimal pairs | Factual precision: each fact once true, once with one key fact flipped |
| `section_matching` | 99 | 4-option MCQ, closed-book | Section-number ↔ section-title mapping for a named Act |
| `legal_nli` | 60 | 3-way | Inference from a stated rule only — no outside knowledge |
| `clause_classification` | 40 | 5-way | Legal function: definition / obligation / prohibition / penalty / procedure |
| `short_answer_qa` | 50 | Short answer + aliases | Exact recall: article/section numbers, limits, institutions |
| `terminology` | 101 | 4-option MCQ, both directions | Bilingual legal glossary: Nepali ↔ English terms |

New in this expansion (11 tasks × 100):

| Task | n | Format | What it tests | Source |
|---|---|---|---|---|
| `judgement_outcome_prediction` | 100 | 4-option MCQ + facts | Predict the Supreme Court's operative outcome (upheld / quashed / dismissed / order issued) from the facts section only; 25 per class | Supreme Court judgements |
| `judgement_subject_identification` | 100 | 4-option MCQ + facts | Identify the case subject/type from the facts | Supreme Court judgements |
| `judgement_bench_identification` | 100 | 3-option MCQ + header | Identify the bench (Joint / Full / Special) from the judgement header, bench phrase blanked | Supreme Court judgements |
| `writ_type_identification` | 100 | 5-option MCQ + facts | Identify the writ type (certiorari / mandamus / habeas corpus / prohibition / not a writ), writ words blanked in facts; 20 per class | Supreme Court judgements |
| `statutory_interpretation_mcq` | 100 | 4-option MCQ + passage | Choose the statement supported by the passage (distractors are claims from other provisions) | Acts corpus |
| `penalty_range_mcq` | 100 | 4-option MCQ + passage | Choose the punishment sentence the provision prescribes (quantity-bearing sentences only) | Acts corpus |
| `limitation_period_qa` | 100 | Short answer + aliases | The deadline period stated in the provision (deadline sentences only; punishment durations excluded) | Acts corpus |
| `jurisdiction_identification` | 100 | 4-option MCQ + passage | Identify the court/authority with jurisdiction under the provision (jurisdictional sentences only) | Acts corpus |
| `fundamental_right_identification` | 100 | 4-option MCQ + passage | Identify the fundamental right protected by a constitutional provision | Constitution of Nepal |
| `remedy_identification` | 100 | 4-option MCQ + passage | Identify the remedy/consequence (compensation / fine / imprisonment / protection-or-relief / annulment) | Acts corpus |
| `legal_translation_in_context` | 100 | 4-option MCQ + passage | English equivalent of a Nepali legal term as used in the passage | Acts corpus + glossary |

## Coverage

- **472 distinct `law_name` values** in provenance fields. The 700 new
  corpus items use (law, section) pairs that appear in **neither** the
  original benchmark **nor** the 5,000-item NyayaLM SFT dataset — verified
  0 section-key overlap — so SFT training on
  `chhatramani/nepal_legal_sft_5k` does not teach these items. The 400
  judgement items use a source the SFT data never touched.
- Domains: courts_procedure 577 · general_administrative 386 ·
  constitutional 212 · criminal 214 · civil_family 133 · tax_finance 121 ·
  labour 112 · social_rights 109 · commercial 110 · land_environment 74 ·
  citizenship_immigration 53. (Courts_procedure is largest because all 400
  judgement items sit there.)
- Supreme Court source: `chhatramani/nepali-supremecourt-judgement-cleaned`
  (55,832 chunks, 10,407 judgements across both shards; judgement text in
  Nepali). Outcome labels were extracted only from strict operative
  sentences ("… हुने ठहर्छ") in the final 30% of each judgement, excluding
  quoted lower-court holdings, and judgements with more than one operative
  label were dropped. Facts contexts had operative sentences removed.
- Core curated facts (original 1,000) were verified as in the 9-task card:
  Constitution of Nepal 2015 (Part 3), National Penal (Code) Act 2074
  ss. 40–42, Labour Act 2074, Companies Act 2063, Domestic Violence Act
  2066, and `gahann/Nepali_law_articles_corpus` (topic coverage only).

## Usage

```python
from datasets import load_dataset
ds = load_dataset("chhatramani/nepal-legal-benchmark-20task", split="test")
row = ds[0]
prompt = row["instruction"] + "\n\n" + row["input"]
# Score with evaluate.py: predictions JSONL {"id": ..., "prediction": "..."}
#   python src/evaluate.py --gold data/ --pred predictions.jsonl
```

Filter by `task`, `domain`, or `language` for breakdowns. Filter on empty
`context` for the closed-book subset.

## Decontamination — read before training NyayaLM

This file must stay held out. Before training or SFT:

1. Never include this file (or its `input`/`output` pairs) in pretraining or SFT data.
2. Run exact + 8-gram overlap checks of SFT pairs against `input`/`output`;
   drop any SFT pair sharing a question stem or a context+question pair.
   Corpus-level source sharing (same Acts) is expected; item-level overlap is
   the leakage to remove.
3. The 11 new tasks were built disjoint from the existing SFT dataset by
   section key (corpus items) and by source (judgement items), but re-run
   the check if the SFT data changes — especially for the judgement tasks,
   whose facts text also exists in the public judgement dataset.
4. Report benchmark scores only on the untouched file, with the prompt format
   above and `evaluate.py` scoring, so runs are comparable.

## Limitations (expert review still required)

- Outcome labels for judgement tasks are pattern-extracted, not
  human-adjudicated. The strict operative-sentence rule is conservative
  (multi-label judgements dropped), but a Nepal advocate should spot-check
  the 100 outcome items before citing outcome-prediction accuracy.
- Curated gold answers encode the law as summarised in the sources above;
  a small number of section numbers (notably Penal Code offence numbering,
  where secondary summaries differ) should be re-checked by a Nepal advocate
  against the Law Commission text. Section numbers for corpus-derived items
  come directly from the source dataset and are the most reliable rows.
- No amendment-tracking, no long-document or multi-hop reasoning.
  `difficulty` is author-assigned, not calibrated by model performance.
- Amendments after the source snapshots (e.g. 2082 BS) are not reflected.
- This benchmark is **not legal advice**. Gold answers summarise statutes
  and judgements; they do not apply law to any person's facts.

## Sources & licence

- `chhatramani/Nepal_Legal_Acts_Regulation_Corpus_Structured` (CC-BY-4.0) —
  statutory excerpts used as `context`, with attribution in `source`.
- `chhatramani/nepali-supremecourt-judgement-cleaned` — judgement facts,
  headers and operative sentences used as `context`/`explanation`, with
  attribution in `source`.
- `gahann/Nepali_law_articles_corpus` (research-use-only) — topic coverage only.
- This benchmark is released under **CC-BY-4.0**. Attribute the source
  datasets above when redistributing.

## Citation

```bibtex
@dataset{nyayalm_bench_20task_2026,
  title  = {Nepal Legal Benchmark (NyayaLM Bench): 2,100-item bilingual evaluation set, 20 tasks},
  author = {NyayaLM team},
  year   = {2026},
  note   = {instruction/input/output format; single test split; CC-BY-4.0}
}
```
