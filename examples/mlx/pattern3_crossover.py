"""Pattern 3 — turbovec on CPU *against* MLX brute force on the M4 GPU.

Where does a quantized CPU scan beat an exact GPU matmul, and on what axis?
This benchmark times both arms over growing corpus sizes at d=1536
(OpenAI-embedding shaped) and reports latency + resident memory per arm:

  GPU arm: exact fp16 inner-product top-k via one matmul (MLX, Metal)
  CPU arm: turbovec 2-bit and 4-bit quantized scan (NEON)

Two query regimes: batch (100 queries amortize GPU launch overhead) and
single query (interactive latency, where launch overhead dominates).

The GPU arm doubles as the recall oracle: turbovec recall@10 is measured
against exact search on the same vectors. Synthetic Gaussian vectors are a
pessimistic recall regime (neighbors are barely separated), so read the
recall column as a floor — pattern 2 measures recall on a real distribution.

Sizes are capped so the fp16 corpus + fp32 staging fits a 16 GB machine.

Run:  .venv-mlx/bin/python examples/mlx/pattern3_crossover.py
"""

import gc
import json
import os
import time

import mlx.core as mx
import numpy as np

from turbovec import TurboQuantIndex

DIM = 1536
SIZES = [10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000]
N_BATCH_Q = 100
K = 10
REPS = 9  # median of REPS timed runs
CHUNK = 100_000
RESULTS = os.path.join(os.path.dirname(__file__), "results", "pattern3.json")


def median_time(fn, reps=REPS, warmup=3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def gpu_topk(corpus, q, k):
    # MLX matmul accumulates in fp32 even for fp16 inputs (Metal steel kernels),
    # so this stays numerically trustworthy as an oracle at d=1536.
    scores = q @ corpus.T
    idx = mx.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    part = mx.take_along_axis(scores, idx, axis=1)
    order = mx.argsort(-part, axis=1)
    out = mx.take_along_axis(idx, order, axis=1)
    mx.eval(out)
    return out


def recall_at_k(found, truth, k):
    hits = 0
    for f, g in zip(found, truth):
        hits += len(set(f[:k].tolist()) & set(g[:k].tolist()))
    return hits / (k * len(found))


def main():
    rng = np.random.default_rng(42)
    n_max = SIZES[-1]

    # fp16 master corpus, filled in chunks to keep the fp32 staging footprint
    # at one chunk (~600 MB) instead of the whole corpus (~6 GB).
    print(f"generating {n_max} x {DIM} normalized Gaussian vectors (chunked)...")
    corpus_np16 = np.empty((n_max, DIM), dtype=np.float16)
    for lo in range(0, n_max, CHUNK):
        hi = min(lo + CHUNK, n_max)
        chunk = rng.standard_normal((hi - lo, DIM), dtype=np.float32)
        chunk /= np.linalg.norm(chunk, axis=1, keepdims=True)
        corpus_np16[lo:hi] = chunk
    queries = rng.standard_normal((N_BATCH_Q, DIM), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    q_gpu = mx.array(queries, dtype=mx.float16)
    mx.eval(q_gpu)

    rows = []
    oracle_selfcheck = None
    for n in SIZES:
        print(f"\n=== n = {n:,} ===")
        row = {"n": n, "dim": DIM, "k": K, "arms": {}}

        # ---------- GPU arm: exact fp16 brute force ----------
        corpus_gpu = mx.array(corpus_np16[:n])
        mx.eval(corpus_gpu)
        mx.synchronize()
        # warmup=3 in median_time absorbs Metal kernel compile for each new
        # (n, nq) shape — don't lower it, or compile time leaks into timings.
        t_batch = median_time(lambda: gpu_topk(corpus_gpu, q_gpu, K))
        t_single = median_time(lambda: gpu_topk(corpus_gpu, q_gpu[:1], K))
        truth = np.array(gpu_topk(corpus_gpu, q_gpu, K))
        if n == SIZES[0]:
            # one-time honesty check: how soft is the fp16 oracle vs fp32 exact?
            c32 = corpus_gpu.astype(mx.float32)
            q32 = q_gpu.astype(mx.float32)
            truth32 = np.array(gpu_topk(c32, q32, K))
            oracle_selfcheck = recall_at_k(truth, truth32, K)
            print(f"fp16 oracle vs fp32 exact @ n={n}: recall@{K} = {oracle_selfcheck:.4f}")
            del c32, q32
        gpu_mb = n * DIM * 2 / 1e6
        row["arms"]["gpu_fp16_exact"] = {
            "mem_mb": gpu_mb,
            "batch_ms_per_q": t_batch / N_BATCH_Q * 1e3,
            "single_q_ms": t_single * 1e3,
        }
        print(
            f"GPU fp16 exact:    {gpu_mb:8.0f} MB   "
            f"batch {t_batch / N_BATCH_Q * 1e3:7.3f} ms/q   single {t_single * 1e3:7.3f} ms"
        )
        # free the GPU corpus before the CPU arms: at n=1M it is 3 GB of the
        # 16 GB unified pool, and memory pressure would pollute CPU timings
        del corpus_gpu
        gc.collect()
        mx.clear_cache()

        # ---------- CPU arms: turbovec 2-bit / 4-bit ----------
        for bw in (2, 4):
            index = TurboQuantIndex(dim=DIM, bit_width=bw)
            for lo in range(0, n, CHUNK):
                hi = min(lo + CHUNK, n)
                index.add(np.ascontiguousarray(corpus_np16[lo:hi], dtype=np.float32))
            index.prepare()
            t_batch = median_time(lambda: index.search(queries, k=K))
            t_single = median_time(lambda: index.search(queries[:1], k=K))
            _, found = index.search(queries, k=K)
            rec = recall_at_k(found, truth, K)
            tv_mb = (DIM // 8 * bw + 4) * n / 1e6
            row["arms"][f"turbovec_{bw}bit"] = {
                "mem_mb": tv_mb,
                "batch_ms_per_q": t_batch / N_BATCH_Q * 1e3,
                "single_q_ms": t_single * 1e3,
                "recall_vs_exact": rec,
            }
            print(
                f"turbovec {bw}-bit:    {tv_mb:8.0f} MB   "
                f"batch {t_batch / N_BATCH_Q * 1e3:7.3f} ms/q   single {t_single * 1e3:7.3f} ms   "
                f"recall@{K} {rec:.3f} (synthetic floor)"
            )
            del index
            gc.collect()

        rows.append(row)

    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump(
            {
                "sizes": SIZES,
                "n_batch_queries": N_BATCH_Q,
                "fp16_oracle_recall_vs_fp32": oracle_selfcheck,
                "rows": rows,
            },
            f,
            indent=2,
        )
    print(f"\nresults -> {RESULTS}")


if __name__ == "__main__":
    main()
