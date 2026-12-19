"""Run with python -m unittest discover -s tests after installing snnpy."""

import unittest

import numpy as np

import snnpy
from snnpy import build_snn_model


class QueryTests(unittest.TestCase):
    def check_array(self, actual, expected):
        self.assertIs(type(actual), np.ndarray)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_python_batch_preserves_per_row_arithmetic(self):
        rng = np.random.RandomState(7)
        for dtype in (np.float32, np.float64):
            x = rng.randn(201, 17).astype(dtype)
            model = build_snn_model(x)
            q = rng.randn(65, 17).astype(dtype)
            for queries in (q, np.asfortranarray(q), q[::-2], q[:0]):
                queries.setflags(write=False)
                for radius in (0.0, 5.5, 100.0):
                    ids, distances = model.batch_query_radius(queries, radius, True)
                    only_ids = model.batch_query_radius(queries, radius)
                    for result in (ids, distances, only_ids):
                        self.assertIs(type(result), list)
                        self.assertEqual(len(result), len(queries))
                    centered = queries - model.mu
                    projections = centered @ model.v
                    lo = np.searchsorted(model.sort_vals, projections - radius)
                    hi = np.searchsorted(model.sort_vals, projections + radius)
                    for i, row in enumerate(centered):
                        window = slice(lo[i], hi[i])
                        dist2 = (
                            model.xxt[window]
                            + np.sum(row**2)
                            - 2 * (model.data[window] @ row)
                        )
                        mask = dist2 <= radius**2
                        expected = model.sort_id[window][mask]
                        self.check_array(ids[i], expected)
                        self.check_array(only_ids[i], expected)
                        self.check_array(distances[i], np.sqrt(dist2[mask]))

    def test_python_single_distance_dtype_and_bounds(self):
        for dtype in (np.float32, np.float64):
            x = np.array([[-1, 0], [0, 0], [1, 0]], dtype=dtype)
            model = build_snn_model(x)
            # Query on the projection axis. The right endpoint is excluded.
            ids, distances = model.query_radius(x[1], 1, True)
            self.check_array(ids, model.sort_id[:2])
            self.check_array(distances, np.array([1.0, 0.0]))
            self.check_array(model.query_radius(x[1], 0), model.sort_id[:0])

    def test_star_import(self):
        names = {}
        exec("from snnpy import *", names)
        self.assertIs(names["build_snn_model"], build_snn_model)
        for name in ("SNN_DOUBLE", "SNN_FLOAT"):
            if hasattr(snnpy, "snnomp"):
                self.assertIs(names[name], getattr(snnpy.snnomp, name))
            else:
                self.assertNotIn(name, names)

    @unittest.skipUnless(hasattr(snnpy, "snnomp"), "OpenMP extension unavailable")
    def test_cpp_shared_partial_and_disjoint_windows(self):
        # Integers with zero mean make every squared distance exact. Obtain
        # the index's own ordering so the random sign of the PC is irrelevant.
        for cls, dtype in (
            (snnpy.SNN_FLOAT, np.float32),
            (snnpy.SNN_DOUBLE, np.float64),
        ):
            x = np.arange(-260, 261, dtype=dtype).reshape(-1, 1)
            model = cls(x, num_threads=4)
            order = model.query_radius(x[260], 1000)
            self.assertEqual(sorted(order), list(range(len(x))))
            queries = np.resize(np.array([-9, 0, 11, 2], dtype=dtype), (131, 1))
            queries[-1] = 2000
            queries.setflags(write=False)
            for radius in (0, 2, 16, 600):
                expected = [
                    [i for i in order if abs(x[i, 0] - q[0]) <= radius] for q in queries
                ]
                self.assertEqual(model.query_radius_batch(queries, radius), expected)
                for j in (0, 1, -1):
                    self.assertEqual(
                        model.query_radius(queries[j], radius), expected[j]
                    )
            self.assertEqual(model.query_radius_batch(queries[:0], 1), [])
            self.assertEqual(model.query_radius_batch(queries[-1:], 1), [[]])
