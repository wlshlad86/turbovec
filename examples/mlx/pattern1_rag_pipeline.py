"""Pattern 1 — MLX embeds on the M4 GPU, turbovec searches on the CPU.

A fully local RAG pipeline over turbovec's own documentation:

  1. Chunk the repo's markdown docs into passages.
  2. Embed every passage on the GPU with an MLX embedding model (bge-small, d=384).
  3. Index the embeddings in a 4-bit turbovec IdMapIndex on the CPU.
  4. Answer real questions against the index.

It also demonstrates ingest overlap: because MLX evaluation is async
(`mx.async_eval`), the GPU can embed batch N+1 while the CPU indexes batch N.
The script times sequential vs overlapped ingest on a replicated corpus.

Run:  .venv-mlx/bin/python examples/mlx/pattern1_rag_pipeline.py
"""

import glob
import json
import os
import time

import mlx.core as mx
import numpy as np
from mlx_embeddings.utils import generate, load

from turbovec import IdMapIndex

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL = "mlx-community/bge-small-en-v1.5-bf16"
# bge models want this prefix on queries (not passages) for retrieval.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH = 64
RESULTS = os.path.join(os.path.dirname(__file__), "results", "pattern1.json")


def chunk_markdown(max_chars: int = 700, min_chars: int = 40):
    """Split the repo's markdown docs into paragraph-merged chunks."""
    paths = sorted(
        glob.glob(os.path.join(REPO, "*.md"))
        + glob.glob(os.path.join(REPO, "docs", "**", "*.md"), recursive=True)
    )
    chunks = []  # (text, source_file, line_no)
    for path in paths:
        rel = os.path.relpath(path, REPO)
        with open(path) as f:
            lines = f.read().splitlines()
        buf, buf_start = [], 1
        para, para_start = [], 1
        paragraphs = []
        for i, line in enumerate(lines, 1):
            if line.strip():
                if not para:
                    para_start = i
                para.append(line)
            elif para:
                paragraphs.append(("\n".join(para), para_start))
                para = []
        if para:
            paragraphs.append(("\n".join(para), para_start))

        for text, start in paragraphs:
            if buf and sum(len(t) for t, _ in buf) + len(text) > max_chars:
                merged = "\n\n".join(t for t, _ in buf)
                if len(merged) >= min_chars:
                    chunks.append((merged, rel, buf[0][1]))
                buf = []
            buf.append((text, start))
        if buf:
            merged = "\n\n".join(t for t, _ in buf)
            if len(merged) >= min_chars:
                chunks.append((merged, rel, buf[0][1]))
    return chunks


def embed_batches(model, processor, texts, batch=BATCH):
    """Embed texts on the GPU, returning a float32 numpy array."""
    out = []
    for i in range(0, len(texts), batch):
        emb = generate(model, processor, texts=texts[i : i + batch]).text_embeds
        out.append(np.array(emb, dtype=np.float32))
    return np.concatenate(out) if out else np.empty((0, 384), np.float32)


def ingest_sequential(model, processor, texts, dim, batch=BATCH):
    """Embed and index strictly in turn: GPU finishes before CPU starts."""
    index = IdMapIndex(dim=dim, bit_width=4)
    next_id = 0
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch):
        emb = generate(model, processor, texts=texts[i : i + batch]).text_embeds
        mx.eval(emb)  # block until the GPU is done
        vecs = np.array(emb, dtype=np.float32)
        ids = np.arange(next_id, next_id + len(vecs), dtype=np.uint64)
        index.add_with_ids(vecs, ids)
        next_id += len(vecs)
    return time.perf_counter() - t0, index


def ingest_overlapped(model, processor, texts, dim, batch=BATCH):
    """Dispatch GPU embedding async, index the previous batch on CPU meanwhile."""
    index = IdMapIndex(dim=dim, bit_width=4)
    next_id = 0
    pending = None  # mx.array still being evaluated on the GPU
    t0 = time.perf_counter()
    for i in range(0, len(texts), batch):
        emb = generate(model, processor, texts=texts[i : i + batch]).text_embeds
        mx.async_eval(emb)  # GPU starts on batch i, returns immediately
        if pending is not None:
            vecs = np.array(pending, dtype=np.float32)  # syncs batch i-1
            ids = np.arange(next_id, next_id + len(vecs), dtype=np.uint64)
            index.add_with_ids(vecs, ids)  # CPU indexes while GPU embeds
            next_id += len(vecs)
        pending = emb
    vecs = np.array(pending, dtype=np.float32)
    ids = np.arange(next_id, next_id + len(vecs), dtype=np.uint64)
    index.add_with_ids(vecs, ids)
    return time.perf_counter() - t0, index


def main():
    print(f"loading {MODEL} ...")
    t0 = time.perf_counter()
    model, processor = load(MODEL)
    # warm up at the production batch size: Metal compiles per (op, shape),
    # so a batch-64 warmup keeps kernel compile out of the timed sections
    mx.eval(generate(model, processor, texts=["warmup"] * BATCH).text_embeds)
    print(f"  model ready in {time.perf_counter() - t0:.1f}s")

    chunks = chunk_markdown()
    texts = [c[0] for c in chunks]
    print(f"chunked repo docs: {len(chunks)} passages from markdown files")

    # --- ingest: embed on GPU, index on CPU -------------------------------
    t0 = time.perf_counter()
    vecs = embed_batches(model, processor, texts)
    t_embed = time.perf_counter() - t0
    dim = vecs.shape[1]

    index = IdMapIndex(dim=dim, bit_width=4)
    t0 = time.perf_counter()
    index.add_with_ids(vecs, np.arange(len(vecs), dtype=np.uint64))
    index.prepare()
    t_index = time.perf_counter() - t0
    print(
        f"embedded {len(texts)} passages on GPU in {t_embed:.2f}s "
        f"({len(texts) / t_embed:.0f} passages/s), indexed on CPU in {t_index * 1e3:.1f}ms"
    )
    fp32_bytes = vecs.nbytes
    idx_bytes = (dim // 8 * 4 + 4 + 8) * len(vecs)  # codes + norm + id per vector
    print(
        f"memory: fp32 corpus {fp32_bytes / 1e6:.2f} MB -> 4-bit index ~{idx_bytes / 1e6:.2f} MB "
        f"({fp32_bytes / idx_bytes:.1f}x smaller)"
    )

    # --- query -------------------------------------------------------------
    queries = [
        "How do I restrict search results to an allowlist of ids?",
        "What file format does the index use on disk?",
        "How does turbovec compare to FAISS on search speed?",
        "How do I delete a vector from the index?",
        "Does adding vectors require a training step?",
    ]
    print("\n--- queries (embedded on GPU, searched on CPU) ---")
    q_emb = embed_batches(model, processor, [QUERY_PREFIX + q for q in queries])
    qa = []
    for qi, q in enumerate(queries):
        t0 = time.perf_counter()
        scores, ids = index.search(q_emb[qi : qi + 1], k=3)
        dt = (time.perf_counter() - t0) * 1e3
        print(f"\nQ: {q}   ({dt:.2f}ms search)")
        hits = []
        for s, i in zip(scores[0], ids[0]):
            text, src, line = chunks[int(i)]
            first = text.replace("\n", " ")[:110]
            print(f"  {s:+.3f}  {src}:{line}  {first}")
            hits.append({"score": float(s), "source": f"{src}:{line}"})
        qa.append({"query": q, "hits": hits})

    # --- ingest overlap: GPU embeds batch N+1 while CPU indexes batch N ----
    print("\n--- ingest overlap (async GPU dispatch vs strict turns) ---")
    big = (texts * max(1, 2048 // len(texts) + 1))[:2048]
    for fn in (ingest_sequential, ingest_overlapped):  # warmup ordering bias: run twice
        fn(model, processor, big[:256], dim)
    t_seq, _ = ingest_sequential(model, processor, big, dim)
    t_ovl, _ = ingest_overlapped(model, processor, big, dim)
    print(f"sequential ingest of {len(big)} passages: {t_seq:.2f}s")
    print(f"overlapped ingest of {len(big)} passages: {t_ovl:.2f}s ({t_seq / t_ovl:.2f}x)")

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump(
            {
                "passages": len(texts),
                "dim": dim,
                "embed_s": t_embed,
                "index_ms": t_index * 1e3,
                "fp32_mb": fp32_bytes / 1e6,
                "index_mb": idx_bytes / 1e6,
                "queries": qa,
                "overlap": {"n": len(big), "sequential_s": t_seq, "overlapped_s": t_ovl},
            },
            f,
            indent=2,
        )
    print(f"\nresults -> {RESULTS}")


if __name__ == "__main__":
    main()
