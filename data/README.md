# Data

The benchmark (2,100 items, 20 tasks, single held-out `test` split) is
stored here as four shards, because a single 8 MB file exceeds the
per-request size limit of some Git hosting APIs:

- `nepal_legal_bench_20task-part-00.jsonl` … `-part-03.jsonl` (525 rows each)

Concatenating the shards in order reproduces the single file byte-for-byte:

```bash
cat data/nepal_legal_bench_20task-part-*.jsonl > nepal_legal_bench_20task.jsonl
```

The scoring tools in `src/` also accept the `data/` directory directly
(`--gold data/` / `--data data/`). The single-file copy is published on
Hugging Face:

https://huggingface.co/datasets/chhatramani/nepal-legal-benchmark-20task

The Hugging Face copy is the canonical one for `load_dataset`. Do not train
on this data.
