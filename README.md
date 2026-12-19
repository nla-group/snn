# SNN · Fixed-radius neighbor search

[![PyPI version](https://img.shields.io/pypi/v/snnpy?style=flat&logo=pypi&logoColor=white&label=PyPI&labelColor=253449&color=2878BA)](https://pypi.org/project/snnpy/) [![Python with NumPy and SciPy](https://img.shields.io/badge/Python-NumPy_%2B_SciPy-3677A8?style=flat&logo=python&logoColor=white&labelColor=253449)](#quick-start) [![Optional OpenMP backend](https://img.shields.io/badge/OpenMP-optional-087F78?style=flat&logo=cplusplus&logoColor=white&labelColor=253449)](#openmp) [![PeerJ Computer Science paper](https://img.shields.io/badge/PeerJ_CS-e1929-6554B5?style=flat&logo=doi&logoColor=white&labelColor=253449)](https://doi.org/10.7717/peerj-cs.1929) [![Zenodo archive](https://img.shields.io/badge/Zenodo-DOI-126B9E?style=flat&logo=zenodo&logoColor=white&labelColor=253449)](https://doi.org/10.5281/zenodo.10275013) [![MIT license](https://img.shields.io/badge/License-MIT-27804B?style=flat&logo=opensourceinitiative&logoColor=white&labelColor=253449)](https://github.com/nla-group/snn/blob/master/LICENSE)

**SNN** (`snnpy`) is a Python library for fixed-radius neighbor search in multidimensional data. The clustering algorithm DBSCAN, for example, needs to find all points within a given Euclidean distance of each point it visits. For 100,000 points, checking every pair would take nearly five billion distance calculations.

To reduce that cost, SNN sorts the points once along the first principal component. The Python implementation uses the resulting index to narrow each search to a range of candidates, then computes their distances in the original space. Users can query the index one point at a time or in batches. An optional C++ backend parallelizes batch queries with OpenMP.

<details>
<summary><strong>Contents</strong></summary>

- [Install SNN and run your first query](#quick-start)
- [Query multiple points at once](#batch-queries)
- [Enable the OpenMP backend](#openmp)
- [Benchmark SNN and compare with KDTree](#benchmarks)
- [Cite the paper](#citation)

</details>

## Quick start

Install or upgrade `snnpy` from [PyPI](https://pypi.org/project/snnpy/). The Python API uses NumPy and SciPy and works without a C++ compiler.

```sh
python -m pip install --upgrade snnpy
```

Upgrading from 0.0.8? Version [0.0.9](https://pypi.org/project/snnpy/0.0.9/) fixes the missing `snnpy.snnomp` import.

### Find nearby points

Which points are within 2.5 units of `(0, 2)`? Each row of `X` is one point.

```python
import numpy as np
from snnpy import build_snn_model

X = np.array([[0., 0.], [4., 0.], [0., 3.], [4., 4.]])
index = build_snn_model(X)

q = np.array([0., 2.])
ids = index.query_radius(q, r=2.5)
print(np.sort(ids))  # [0 2]
```

The indices refer to the original rows of `X`. Use `X[ids]` to retrieve their coordinates.

### Get distances and sort by proximity

Row 2 is one unit from the query. Row 0 is two units away. To get the nearest point first, sort both arrays with the same permutation.

```python
ids, distances = index.query_radius(q, r=2.5, return_distance=True)
order = np.argsort(distances)

print(ids[order])        # [2 0]
print(distances[order])  # [1. 2.]
```

## Batch queries

Reuse the same index for three queries. The last query has no neighbors.

```python
Q = np.array([[0., 2.], [4., 1.], [9., 9.]])
groups = index.batch_query_radius(Q, r=2.5)

print([np.sort(ids).tolist() for ids in groups])
# [[0, 2], [1], []]
```

For `X` of shape `(n, d)`, use a vector of shape `(d,)` for one query and a matrix of shape `(m, d)` for a batch. The current Python index requires at least two features.

| Python call | Default result | With `return_distance=True` |
| --- | --- | --- |
| `index.query_radius(q, r)` | One index array | `(indices, distances)` |
| `index.batch_query_radius(Q, r)` | One index array per query in a list | Two lists, `(index_groups, distance_groups)` |

Results follow the index's projection order. Each distance corresponds to the index at the same position. Batch results preserve the input query order.

## OpenMP

The optional C++ backend returns Python lists of indices. Use `SNN_DOUBLE` for `float64` and `SNN_FLOAT` for `float32`. Pass C-contiguous arrays of the matching dtype. The native batch method is called **`query_radius_batch`**.

```python
import snnpy

if hasattr(snnpy, "snnomp"):
    native = snnpy.SNN_DOUBLE(np.ascontiguousarray(X), num_threads=4)
    groups = native.query_radius_batch(np.ascontiguousarray(Q), 2.5)
    print([sorted(ids) for ids in groups])  # [[0, 2], [1], []]
```

See the [OpenMP example](https://github.com/nla-group/snn/blob/master/examples/omp_test.py) for single and batch queries in both precisions.

<details>
<summary><strong>Choose a backend when building from source</strong></summary>

From the repository root, choose one of the commands below. The default build tries to compile the extension with C++17, OpenMP and BLAS, including `cblas.h`. If compilation or linking fails, the Python API remains available. These settings only apply when building from source.

| `SNNPY_OPENMP` | Behavior | Example on Linux or macOS |
| --- | --- | --- |
| `auto` | Try OpenMP and allow fallback | `python -m pip install .` |
| `0` | Skip compilation | `SNNPY_OPENMP=0 python -m pip install .` |
| `1` | Require a successful native build | `SNNPY_OPENMP=1 python -m pip install .` |

To check the installed package, run the following command outside the repository.

```sh
python -c "import snnpy; print(hasattr(snnpy, 'snnomp'))"
```

</details>

## Benchmarks

SNN sorts points by their projection onto the first principal component. The Python implementation uses binary search to narrow the candidate range before computing Euclidean distances. The smaller the range, the more work this step saves.

- [Time index construction and queries](https://github.com/nla-group/snn/blob/master/examples/runtime.py) on 100,000 points in 100 dimensions.
- [Reproduce the paper's experiments](https://github.com/nla-group/snn/blob/master/exp/README.md) on synthetic and real datasets.

For large native batches, budget for a temporary matrix of `n × m` dot products. With 100,000 points and 1,000 queries, the matrix alone takes about 763 MiB in double precision. Use smaller batches if memory is limited.


<details>
<summary><strong>Check all 550 neighbors against scikit-learn's KDTree</strong></summary>

Install scikit-learn with `python -m pip install scikit-learn` to run this standalone check. It compares all matching row indices regardless of return order.

```python
import numpy as np
from sklearn.neighbors import KDTree
from snnpy import build_snn_model

X = np.random.RandomState(0).random_sample((100_000, 100))
r = 3.5
ids = build_snn_model(X).query_radius(X[0], r)
reference = KDTree(X).query_radius(X[:1], r)[0]

np.testing.assert_array_equal(np.sort(ids), np.sort(reference))
print(len(ids))  # 550
```

</details>

<details>
<summary><strong>What happens at the radius boundary?</strong></summary>

The Python projection window excludes its upper endpoint. A point exactly on that endpoint can be omitted, and a zero-radius query returns an empty array. The native backend includes both projection endpoints. Floating-point rounding can also affect matches very close to the cutoff.

</details>

## Citation

Xinye Chen and Stefan Güttel (2024). [Fast and exact fixed-radius neighbor search based on sorting](https://doi.org/10.7717/peerj-cs.1929). *PeerJ Computer Science*, 10, e1929.

[MIT license](https://github.com/nla-group/snn/blob/master/LICENSE) · [Archived software on Zenodo](https://doi.org/10.5281/zenodo.10275013)
