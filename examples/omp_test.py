"""Exercise both precisions when the optional native backend is installed."""

import numpy as np

import snnpy


def main():
    snnomp = getattr(snnpy, "snnomp", None)
    if snnomp is None:
        print("Skipping OpenMP example (optional extension unavailable).")
        return

    data = np.array(
        [
            [1.2, 2.0, 3.0],
            [2.0, 2.4, 2.0],
            [2.0, 1.0, 2.0],
            [2.0, 3.2, 1.2],
            [2.0, 3.1, 2.0],
            [2.0, 2.2, 1.0],
            [2.0, 2.1, 1.0],
        ],
        dtype=np.float32,
    )

    for dtype, cls in ((np.float32, snnomp.SNN_FLOAT), (np.float64, snnomp.SNN_DOUBLE)):
        print(f"Testing {cls.__name__} ({dtype.__name__}):")
        model = cls(data.astype(dtype, copy=False), num_threads=4)
        queries = np.array(
            [[2.3, 3.2, 1.0], [1.5, 2.5, 2.5], [2.1, 1.8, 1.2]],
            dtype=dtype,
        )
        print("Single query indices:", model.query_radius(queries[0], 2.0))
        print("Multiple query indices:")
        for j, indices in enumerate(model.query_radius_batch(queries, 2.0)):
            print(f"Query {j}: {indices}")
        print("Mean:", model.mean)
        print("First PC:", model.first_pc)


if __name__ == "__main__":
    main()
