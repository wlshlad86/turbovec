"""local_search.py — a real, reusable local semantic-search tool for the M4.

Point it at a folder of your own .md / .txt / .pdf files; it builds a compressed
turbovec index (on the CPU) using MLX embeddings (on the GPU), saves it to
disk, and answers questions against it — fully offline, no cloud, no API key.

PDF support needs pypdf:  .venv-mlx/bin/pip install pypdf

This is patterns 1 + 2 from this directory wired into one usable command:

  GPU embeds your text  ->  turbovec stores it tiny + searches  ->  GPU
  rescores the top candidates exactly so the answers stay near-perfect.

Usage:
  # 1. Build an index from a folder (writes mydocs.tv + sidecars):
  .venv-mlx/bin/python examples/mlx/local_search.py index ~/Notes --db mydocs

  # 2. Ask it questions:
  .venv-mlx/bin/python examples/mlx/local_search.py search "how do I renew my passport" --db mydocs
  .venv-mlx/bin/python examples/mlx/local_search.py search "what did I decide about pricing" --db mydocs -k 5
"""

import argparse
import glob
import json
import os

import mlx.core as mx
import numpy as np
from mlx_embeddings.utils import generate, load

from turbovec import TurboQuantIndex

MODEL = "mlx-community/bge-small-en-v1.5-bf16"
DIM = 384
# bge models want this prefix on the *query* (not the stored passages).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
BATCH = 64
RESCORE_R = 50  # candidates pulled from the coarse index before the GPU rescore


def read_pdf_lines(path):
    """Extract a PDF's text as lines (page breaks become blank-line separators)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        raise SystemExit(
            f"{path} is a PDF — install the reader first: .venv-mlx/bin/pip install pypdf"
        )
    lines = []
    for page in PdfReader(path).pages:
        lines.extend((page.extract_text() or "").splitlines())
        lines.append("")  # blank line ends the paragraph at each page boundary
    return lines


def collect_chunks(folder, max_chars=700, min_chars=40):
    """Split every .md/.txt/.pdf file under `folder` into paragraph-merged chunks."""
    paths = sorted(
        glob.glob(os.path.join(folder, "**", "*.md"), recursive=True)
        + glob.glob(os.path.join(folder, "**", "*.txt"), recursive=True)
        + glob.glob(os.path.join(folder, "**", "*.pdf"), recursive=True)
    )
    chunks = []  # (text, source_file, line_no)
    for path in paths:
        rel = os.path.relpath(path, folder)
        if path.lower().endswith(".pdf"):
            lines = read_pdf_lines(path)
        else:
            with open(path, errors="ignore") as f:
                lines = f.read().splitlines()
        paragraphs, para, para_start = [], [], 1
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

        buf = []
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


def embed(model, processor, texts, batch=BATCH):
    """Embed texts on the GPU -> float32 numpy array (rows are L2-normalized)."""
    out = []
    for i in range(0, len(texts), batch):
        emb = generate(model, processor, texts=texts[i : i + batch]).text_embeds
        out.append(np.array(emb, dtype=np.float32))
    return np.concatenate(out) if out else np.empty((0, DIM), np.float32)


def cmd_index(args):
    print(f"loading {MODEL} ...")
    model, processor = load(MODEL)

    chunks = collect_chunks(args.folder)
    if not chunks:
        raise SystemExit(f"no .md/.txt files found under {args.folder}")
    texts = [c[0] for c in chunks]
    print(f"chunked {args.folder}: {len(chunks)} passages")

    vecs = embed(model, processor, texts)

    index = TurboQuantIndex(dim=DIM, bit_width=4)
    index.add(vecs)
    index.prepare()
    index.write(args.db + ".tv")

    # sidecars: the text (turbovec only stores vectors) and an fp16 copy so
    # search can rescore exactly. At a few-thousand chunks both are tiny.
    np.save(args.db + ".fp16.npy", vecs.astype(np.float16))
    with open(args.db + ".chunks.jsonl", "w") as f:
        for text, src, line in chunks:
            f.write(json.dumps({"text": text, "source": src, "line": line}) + "\n")

    idx_mb = os.path.getsize(args.db + ".tv") / 1e6
    print(f"saved -> {args.db}.tv ({idx_mb:.1f} MB) + .fp16.npy + .chunks.jsonl")


def cmd_search(args):
    if not os.path.exists(args.db + ".tv"):
        raise SystemExit(f"no index at {args.db}.tv — run: local_search.py index <folder> --db {args.db}")

    index = TurboQuantIndex.load(args.db + ".tv")
    corpus_fp16 = mx.array(np.load(args.db + ".fp16.npy"))
    with open(args.db + ".chunks.jsonl") as f:
        chunks = [json.loads(line) for line in f]

    model, processor = load(MODEL)
    q = embed(model, processor, [QUERY_PREFIX + args.query])  # (1, DIM)
    q_mx = mx.array(q)

    # stage 1: coarse top-R from the compressed index (CPU, NEON)
    _, cand = index.search(q, k=min(RESCORE_R, len(chunks)))  # (1, R)

    # stage 2: exact fp16 rescore of those R candidates on the GPU, re-sort
    cand_mx = mx.array(cand.astype(np.int64))
    gathered = corpus_fp16[cand_mx]  # (1, R, DIM)
    exact = (gathered.astype(mx.float32) * q_mx[:, None, :].astype(mx.float32)).sum(axis=-1)
    order = mx.argsort(-exact, axis=1)[:, : args.k]
    final = np.array(mx.take_along_axis(cand_mx, order, axis=1))[0]
    scores = np.array(mx.take_along_axis(exact, order, axis=1))[0]

    print(f'\nQ: "{args.query}"\n')
    for rank, (cid, score) in enumerate(zip(final, scores), 1):
        c = chunks[int(cid)]
        snippet = c["text"].replace("\n", " ")[:200]
        print(f"{rank}. [{score:+.3f}] {c['source']}:{c['line']}")
        print(f"   {snippet}\n")


def main():
    p = argparse.ArgumentParser(description="local semantic search on Apple Silicon (turbovec + MLX)")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="build an index from a folder of .md/.txt files")
    pi.add_argument("folder")
    pi.add_argument("--db", default="mydocs", help="output name prefix (default: mydocs)")
    pi.set_defaults(func=cmd_index)

    ps = sub.add_parser("search", help="query an existing index")
    ps.add_argument("query")
    ps.add_argument("--db", default="mydocs", help="index name prefix (default: mydocs)")
    ps.add_argument("-k", type=int, default=5, help="number of results (default: 5)")
    ps.set_defaults(func=cmd_search)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
