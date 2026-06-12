"""Pattern 2 — turbovec coarse search on CPU, exact rescore on the M4 GPU.

The two-stage trick: a 2-bit turbovec index scans the whole corpus fast and
cheap, then MLX rescores just the top-R candidates with exact fp16 inner
products on the GPU and re-sorts. The rescore stage repairs almost all of the
recall lost to aggressive quantization, so you keep 16x compression AND
near-exact recall.

Dataset: GloVe-200 angular from ann-benchmarks (1.18M vectors), which ships
exact ground-truth neighbors — the hardest public dataset in turbovec's own
recall benchmarks. Vectors are L2-normalized so inner product == cosine,
matching the ground truth.

Run:  .venv-mlx/bin/python examples/mlx/pattern2_coarse_rescore.py
Data: python3 benchmarks/download_data.py glove
"""

import json
import os
import time

import h5py
import mlx.core as mx
import numpy as np

from turbovec import TurboQuantIndex

GLOVE = os.path.expanduser("~/data/py-turboquant/glove-200-angular.hdf5")
N_QUERIES = 1000
K = 10  # final top-k
RESCORE_R = 100  # candidates fetched from the coarse stage
RESULTS = os.path.join(os.path.dirname(__file__), "results", "pattern2.json")


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def recall_at_k(found_ids, gt_ids, k):
    """Mean |top-k found ∩ top-k true| / k."""
    hits = 0
    for f, g in zip(found_ids, gt_ids):
        hits += len(set(f[:k].tolist()) & set(g[:k].tolist()))
    return hits / (k * len(found_ids))


def main():
    if not os.path.exists(GLOVE):
        raise SystemExit(f"missing {GLOVE} — run: python3 benchmarks/download_data.py glove")

    with h5py.File(GLOVE, "r") as f:
        train = normalize(f["train"][:].astype(np.float32))
        test = normalize(f["test"][:N_QUERIES].astype(np.float32))
        gt = f["neighbors"][:N_QUERIES].astype(np.int64)
    n, dim = train.shape
    print(f"GloVe-200 angular: {n} vectors, d={dim}, {len(test)} queries, exact GT loaded")

    # fp16 copy on the GPU for the rescore stage (and the brute-force oracle)
    corpus_fp16 = mx.array(train, dtype=mx.float16)
    mx.eval(corpus_fp16)
    queries_fp16 = mx.array(test, dtype=mx.float16)
    mx.eval(queries_fp16)

    # --- sanity: MLX fp16 brute force should agree with the dataset GT -----
    # (validates the oracle we rely on in pattern 3, where there is no GT)
    nv = 100
    scores = queries_fp16[:nv] @ corpus_fp16.T
    oracle = mx.argpartition(-scores, kth=K - 1, axis=1)[:, :K]
    mx.eval(oracle)
    oracle_recall = recall_at_k(np.array(oracle), gt[:nv], K)
    print(f"MLX fp16 brute-force oracle vs dataset GT: recall@{K} = {oracle_recall:.4f}")

    # warm the rescore kernels (gather + multiply + reduce) at the real shapes,
    # so the first timed arm doesn't pay Metal kernel compile time
    _warm = corpus_fp16[mx.array(np.zeros((N_QUERIES, RESCORE_R), dtype=np.int64))]
    mx.eval(
        (_warm.astype(mx.float32) * queries_fp16[:, None, :].astype(mx.float32)).sum(axis=-1)
    )
    del _warm

    fp32_mb = train.nbytes / 1e6
    fp16_mb = train.nbytes / 2 / 1e6
    report = {
        "dataset": "glove-200-angular",
        "n": int(n),
        "dim": int(dim),
        "n_queries": N_QUERIES,
        "k": K,
        "rescore_r": RESCORE_R,
        "oracle_recall_vs_gt": oracle_recall,
        "fp32_mb": fp32_mb,
        "arms": [],
    }

    for bit_width in (2, 4):
        print(f"\n=== turbovec {bit_width}-bit ===")
        index = TurboQuantIndex(dim=dim, bit_width=bit_width)
        t0 = time.perf_counter()
        index.add(train)
        index.prepare()
        t_build = time.perf_counter() - t0
        idx_mb = (dim // 8 * bit_width + 4) * n / 1e6
        print(f"built in {t_build:.1f}s, ~{idx_mb:.0f} MB ({fp32_mb / idx_mb:.1f}x smaller than fp32)")

        # stage 1 only: quantized top-K straight out of the index
        t0 = time.perf_counter()
        _, ids_direct = index.search(test, k=K)
        t_direct = time.perf_counter() - t0
        r_direct = recall_at_k(ids_direct, gt, K)

        # stage 1: quantized top-R candidates
        t0 = time.perf_counter()
        _, cand = index.search(test, k=RESCORE_R)
        t_coarse = time.perf_counter() - t0

        # stage 2: exact fp16 rescore of the R candidates on the GPU
        t0 = time.perf_counter()
        cand_mx = mx.array(cand.astype(np.int64))  # (nq, R)
        gathered = corpus_fp16[cand_mx]  # (nq, R, d)
        # cast before the reduction: elementwise-sum accumulates in fp16 otherwise
        exact = (gathered.astype(mx.float32) * queries_fp16[:, None, :].astype(mx.float32)).sum(
            axis=-1
        )  # (nq, R)
        order = mx.argsort(-exact, axis=1)[:, :K]
        reranked = mx.take_along_axis(cand_mx, order, axis=1)
        mx.eval(reranked)
        t_rescore = time.perf_counter() - t0
        r_rescored = recall_at_k(np.array(reranked), gt, K)

        per_q_direct = t_direct / N_QUERIES * 1e3
        per_q_two_stage = (t_coarse + t_rescore) / N_QUERIES * 1e3
        print(f"direct  top-{K}:                recall@{K} = {r_direct:.4f}   ({per_q_direct:.2f} ms/q)")
        print(
            f"coarse top-{RESCORE_R} + GPU rescore: recall@{K} = {r_rescored:.4f}   "
            f"({per_q_two_stage:.2f} ms/q, rescore adds {t_rescore / N_QUERIES * 1e3:.2f} ms/q)"
        )
        report["arms"].append(
            {
                "bit_width": bit_width,
                "index_mb": idx_mb,
                "build_s": t_build,
                "recall_direct": r_direct,
                "recall_rescored": r_rescored,
                "ms_per_query_direct": per_q_direct,
                "ms_per_query_two_stage": per_q_two_stage,
            }
        )
        del index

    print(
        f"\nfp16 rescore corpus on GPU: {fp16_mb:.0f} MB "
        "(memory-map from disk instead if RAM is tight; only gathered rows are touched)"
    )
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    with open(RESULTS, "w") as f:
        json.dump(report, f, indent=2)
    print(f"results -> {RESULTS}")


if __name__ == "__main__":
    main()
