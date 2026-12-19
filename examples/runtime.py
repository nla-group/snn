"""Time index construction and queries separately, with data conversion excluded."""

import os
from statistics import median
from time import perf_counter

import numpy as np

import snnpy
from snnpy import build_snn_model


def benchmark(label, build, query, repeats=3):
    start = perf_counter()
    model = build()
    print(f"{label} index time: {perf_counter() - start:.6f} s")

    query(model)  # Warm up the query path before timing it.
    timings = []
    for _ in range(repeats):
        start = perf_counter()
        result = query(model)
        timings.append(perf_counter() - start)
        last = result[-1]
        del result
    print(f"{label} query time (median): {median(timings):.6f} s")
    print("Last query indices:", last)


def main():
    data = np.random.RandomState(0).random_sample((100_000, 100))
    queries = data[1050:2050]
    radius = 2

    # All four cases return indices only.
    benchmark(
        "Python single queries (float64)",
        lambda: build_snn_model(data),
        lambda model: [model.query_radius(q, radius) for q in queries],
    )
    benchmark(
        "Python batch (float64)",
        lambda: build_snn_model(data),
        lambda model: model.batch_query_radius(queries, radius),
    )
    snnomp = getattr(snnpy, "snnomp", None)
    if snnomp is None:
        print("Skipping OpenMP benchmarks (optional extension unavailable).")
        return

    threads = int(os.environ.get("OMP_NUM_THREADS", "4").split(",")[0])
    for dtype, cls in ((np.float32, snnomp.SNN_FLOAT), (np.float64, snnomp.SNN_DOUBLE)):
        x = data.astype(dtype, copy=False)
        q = x[1050:2050]
        benchmark(
            f"OpenMP batch ({dtype.__name__})",
            lambda: cls(x, num_threads=threads),
            lambda model: model.query_radius_batch(q, radius),
        )


if __name__ == "__main__":
    main()
