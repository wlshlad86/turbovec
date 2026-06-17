# turbovec + MLX on Apple Silicon

Three runnable patterns pairing turbovec (quantized vector search on the CPU's
NEON units) with [MLX](https://github.com/ml-explore/mlx) (matmuls on the
Apple-Silicon GPU). The two run on different compute units sharing one pool of
unified memory — so they compose instead of competing.

## Setup

```bash
python3.13 -m venv .venv-mlx
.venv-mlx/bin/pip install turbovec mlx mlx-embeddings numpy h5py
```

## Pattern 1 — MLX embeds on the GPU, turbovec searches on the CPU

```bash
.venv-mlx/bin/python examples/mlx/pattern1_rag_pipeline.py
```

A fully local RAG pipeline over turbovec's own docs: chunk → embed on the GPU
(bge-small via mlx-embeddings) → index in a 4-bit `IdMapIndex` → query.
Also times **ingest overlap**: `mx.async_eval` dispatches embedding of batch
N+1 to the GPU while the CPU indexes batch N.

## Pattern 2 — turbovec coarse top-R, exact GPU rescore

```bash
python3 benchmarks/download_data.py glove   # one-time, 918 MB
.venv-mlx/bin/python examples/mlx/pattern2_coarse_rescore.py
```

On GloVe-200 (1.18M vectors, exact ground truth): a 2-bit index scans
everything, MLX rescores the top-100 candidates with exact fp16 inner
products on the GPU and re-sorts to top-10. The rescore repairs the recall
lost to 16× quantization for a fraction of a millisecond per query.

## Pattern 3 — turbovec vs exact GPU brute force (crossover)

```bash
.venv-mlx/bin/python examples/mlx/pattern3_crossover.py
```

d=1536, corpus sizes 10K → 1M: exact fp16 matmul top-k on the GPU vs
turbovec 2/4-bit on the CPU. Reports latency (batch + single query), resident
memory per arm, and turbovec recall against the GPU arm as oracle. Shows
where each arm wins — and that the GPU arm's memory bill is what caps it on a
16 GB machine.

Results land in `examples/mlx/results/*.json`.

## `local_search.py` — the patterns as a usable tool

The three patterns above are benchmarks. `local_search.py` wires the best of
them (GPU embed → turbovec index → GPU rescore) into one offline tool that
indexes a folder of your own `.md` / `.txt` / `.pdf` files and answers
questions against it — no cloud, no API key.

```bash
.venv-mlx/bin/pip install pypdf   # only needed for PDF files

# build an index from a folder, then query it
.venv-mlx/bin/python examples/mlx/local_search.py index ~/Notes --db mynotes
.venv-mlx/bin/python examples/mlx/local_search.py search "what did I decide about pricing" --db mynotes -k 5
```

`index` writes `<db>.tv` (the compressed index) plus two sidecars: the chunk
text (turbovec stores only vectors) and an fp16 copy used for the exact GPU
rescore. Re-run `index` when the files change; `search` loads the saved index
and never re-reads the source files.

## Measured results (Mac mini M4, 16 GB, macOS 15 / Darwin 25.6, turbovec 0.8.0, mlx 0.31.2)

The committed JSONs in `results/` are one full run on the machine above.

**Pattern 1** — 143 doc passages embedded on the GPU in 3.6 s (39 passages/s),
indexed on the CPU in 79 ms. Search 0.02–1.6 ms/query. The async-overlap
ingest gains only 1.01×: turbovec indexing (~2 ms/batch) is so much cheaper
than embedding (~1.4 s/batch) that ingest is entirely embedding-bound —
indexing is effectively free in this pipeline.

**Pattern 2** — GloVe-200 angular, 1.18M vectors, recall@10 over 1,000
queries vs exact ground truth (fp16 GPU oracle itself scores 0.9990 vs GT):

| arm | index size | compression | direct | + top-100 GPU rescore | total ms/q |
|---|---|---|---|---|---|
| 2-bit | 64 MB | 14.8× | 0.6246 | **0.9745** | 0.48 |
| 4-bit | 123 MB | 7.7× | 0.8749 | **0.9994** | 0.66 |

The rescore stage adds ~0.07 ms/query of GPU time and repairs nearly all
quantization loss — 4-bit + rescore is indistinguishable from exact search.
Index build: ~2.5 s for all 1.18M vectors (no train phase).

**Pattern 3** — d=1536, fp16 GPU oracle validated 1.0000 vs fp32 at 10K.
At n=1M:

| arm | memory | batch ms/q | single-query ms |
|---|---|---|---|
| GPU fp16 exact | 3,072 MB | 2.89 | 41.8 |
| turbovec 2-bit | 388 MB | **1.70** | **11.8** |
| turbovec 4-bit | 772 MB | 3.29 | 22.4 |

turbovec 2-bit beats the exact GPU matmul on both latency axes from 50K
vectors up, at 8× less resident memory; single-query (interactive) latency
favors the CPU 2–4× at every size because the GPU pays dispatch overhead plus
a full corpus sweep per query. (Recall in this pattern is a synthetic-Gaussian
floor — see pattern 2 for recall on a real distribution.)

**Takeaway:** the recommended stack on a 16 GB Apple-Silicon machine is
MLX embedder (GPU) → turbovec 4-bit index (CPU) → MLX top-R rescore (GPU):
near-exact recall, sub-millisecond queries at 1M docs, and the entire
retrieval side fits in well under 1 GB — leaving unified memory for an LLM.
