/*
MIT License

Copyright (c) 2022 Stefan Güttel, Xinye Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include <memory>
#include <utility>
#include <vector>
#include <cstring>
#include <cblas.h>
#include <cmath>
#include <random>
#include <algorithm>
#include <tuple>
#include <omp.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <iostream>
namespace py = pybind11;

template<typename T>
class SNN {
private:
    int n;
    int d;
    std::vector<T> data;
    std::vector<std::tuple<T, int, T>> sorted_proj_idx;

    // Both query paths use the same closed interval in projection space.
    std::pair<int, int> candidate_range(T q, T radius) const {
        const auto begin = sorted_proj_idx.begin();
        const auto end = sorted_proj_idx.end();
        const auto lo = std::lower_bound(begin, end, q - radius,
            [](const auto& p, T val) { return std::get<0>(p) < val; });
        const auto hi = std::upper_bound(begin, end, q + radius,
            [](T val, const auto& p) { return val < std::get<0>(p); });
        return {static_cast<int>(lo - begin), static_cast<int>(hi - begin)};
    }

    void compute_projections_and_norms(std::vector<T>& projections) {
        if constexpr (std::is_same_v<T, float>) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, n, d, 1.0f, data.data(), d,
                        first_pc.data(), 1, 0.0f, projections.data(), 1);
        } else if constexpr (std::is_same_v<T, double>) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, n, d, 1.0, data.data(), d,
                        first_pc.data(), 1, 0.0, projections.data(), 1);
        }

        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            T norm_sq;
            if constexpr (std::is_same_v<T, float>) {
                norm_sq = cblas_sdot(d, &data[i * d], 1, &data[i * d], 1);
            } else if constexpr (std::is_same_v<T, double>) {
                norm_sq = cblas_ddot(d, &data[i * d], 1, &data[i * d], 1);
            }
            sorted_proj_idx[i] = std::make_tuple(projections[i], i, norm_sq);
        }
    }

public:
    std::vector<T> mean;
    std::vector<T> first_pc;

    SNN(py::array_t<T> input_data, int num_threads = 4) {
        omp_set_num_threads(num_threads);
        
        auto buf = input_data.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D array");
        n = buf.shape[0];
        d = buf.shape[1];
        data.resize(n * d);
        mean.resize(d);
        first_pc.resize(d);
        sorted_proj_idx.resize(n);

        memcpy(data.data(), buf.ptr, n * d * sizeof(T));
        compute_first_pc();
    }

    void compute_first_pc() {
        std::fill(mean.begin(), mean.end(), T(0));

        std::vector<T> temp_mean(d, T(0));
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < d; j++) {
            T sum = T(0);
            for (int i = 0; i < n; i++) {
                sum += data[i * d + j];
            }
            temp_mean[j] = sum / n;
        }
        for (int j = 0; j < d; j++) {
            mean[j] = temp_mean[j];
        }

        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < d; j++) {
                data[i * d + j] -= mean[j];
            }
        }

        std::mt19937 gen(std::random_device{}());
        std::uniform_real_distribution<T> dis(-1.0, 1.0);
        for (int i = 0; i < d; i++) {
            first_pc[i] = dis(gen);
        }

        std::vector<T> temp(n);
        const int max_iter = 100;

        for (int iter = 0; iter < max_iter; iter++) {
            if constexpr (std::is_same_v<T, float>) {
                cblas_sgemv(CblasRowMajor, CblasNoTrans, n, d, 1.0f, data.data(), d,
                            first_pc.data(), 1, 0.0f, temp.data(), 1);
                cblas_sgemv(CblasRowMajor, CblasTrans, n, d, 1.0f, data.data(), d,
                            temp.data(), 1, 0.0f, first_pc.data(), 1);
                T norm = cblas_snrm2(d, first_pc.data(), 1);
                if (norm < 1e-6f) {  // Adjusted tolerance for float
                    std::cerr << "Zero norm encountered\n";
                    break;
                }
                cblas_sscal(d, 1.0f / norm, first_pc.data(), 1);
            } else if constexpr (std::is_same_v<T, double>) {
                cblas_dgemv(CblasRowMajor, CblasNoTrans, n, d, 1.0, data.data(), d,
                            first_pc.data(), 1, 0.0, temp.data(), 1);
                cblas_dgemv(CblasRowMajor, CblasTrans, n, d, 1.0, data.data(), d,
                            temp.data(), 1, 0.0, first_pc.data(), 1);
                T norm = cblas_dnrm2(d, first_pc.data(), 1);
                if (norm < 1e-10) {  // Adjusted tolerance for double
                    std::cerr << "Zero norm encountered\n";
                    break;
                }
                cblas_dscal(d, 1.0 / norm, first_pc.data(), 1);
            }
        }

        std::vector<T> projections(n);
        compute_projections_and_norms(projections);

        std::sort(sorted_proj_idx.begin(), sorted_proj_idx.end(),
                  [](const auto& a, const auto& b) { return std::get<0>(a) < std::get<0>(b); });
    }

    std::vector<int> query_radius(py::array_t<T> new_data, T R) const {
        auto buf = new_data.request();
        if (buf.ndim != 1 || buf.shape[0] != d) throw std::runtime_error("New data must be 1D array of length d");

        T R_sq = R * R;
        std::vector<T> centered(d);
        #pragma omp parallel for if(d > 100) schedule(static)
        for (int j = 0; j < d; j++) {
            centered[j] = static_cast<T*>(buf.ptr)[j] - mean[j];
        }
        T q;
        if constexpr (std::is_same_v<T, float>) {
            q = cblas_sdot(d, first_pc.data(), 1, centered.data(), 1);
        } else if constexpr (std::is_same_v<T, double>) {
            q = cblas_ddot(d, first_pc.data(), 1, centered.data(), 1);
        }
        const auto [lo, hi] = candidate_range(q, R);
        if (lo == hi) return {};

        T new_norm_sq;
        if constexpr (std::is_same_v<T, float>) {
            new_norm_sq = cblas_sdot(d, centered.data(), 1, centered.data(), 1);
        } else if constexpr (std::is_same_v<T, double>) {
            new_norm_sq = cblas_ddot(d, centered.data(), 1, centered.data(), 1);
        }

        std::vector<T> dot_products(n);
        if constexpr (std::is_same_v<T, float>) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, n, d, 1.0f, data.data(), d,
                        centered.data(), 1, 0.0f, dot_products.data(), 1);
        } else if constexpr (std::is_same_v<T, double>) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, n, d, 1.0, data.data(), d,
                        centered.data(), 1, 0.0, dot_products.data(), 1);
        }

        std::vector<int> indices;
        indices.reserve(std::min(hi - lo, 256));
        for (int k = lo; k < hi; ++k) {
            const auto& p = sorted_proj_idx[k];
            int idx = std::get<1>(p);
            T dot_xy = dot_products[idx];
            T norm_sq = std::get<2>(p);
            T dist_sq = norm_sq + new_norm_sq - T(2.0) * dot_xy; // Consistent type for 2.0
            if (dist_sq <= R_sq) indices.push_back(idx);
        }
        return indices;
    }

    std::vector<std::vector<int>> query_radius_batch(py::array_t<T> new_data, T R) const {
        auto buf = new_data.request();
        if (buf.ndim != 2 || buf.shape[1] != d) throw std::runtime_error("New data must be 2D array with columns = d");
        int m = buf.shape[0];
        if (m == 0) return {};

        T R_sq = R * R;
        std::vector<T> centered(static_cast<std::size_t>(m) * d);
        #pragma omp parallel for collapse(2) schedule(static)
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < d; j++) {
                const auto pos = static_cast<std::size_t>(i) * d + j;
                centered[pos] = static_cast<T*>(buf.ptr)[pos] - mean[j];
            }
        }

        std::vector<T> q_values(m);
        if constexpr (std::is_same_v<T, float>) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, m, d, 1.0f, centered.data(), d,
                        first_pc.data(), 1, 0.0f, q_values.data(), 1);
        } else if constexpr (std::is_same_v<T, double>) {
            cblas_dgemv(CblasRowMajor, CblasNoTrans, m, d, 1.0, centered.data(), d,
                        first_pc.data(), 1, 0.0, q_values.data(), 1);
        }

        std::vector<std::vector<int>> all_indices(m);
        std::vector<int> lo(m), hi(m);
        bool has_candidates = false;
        for (int j = 0; j < m; ++j) {
            std::tie(lo[j], hi[j]) = candidate_range(q_values[j], R);
            has_candidates |= lo[j] < hi[j];
            // The projection window may be much larger than the answer.
            all_indices[j].reserve(std::min(hi[j] - lo[j], 256));
        }
        if (!has_candidates) return all_indices;

        std::vector<T> new_norm_sq(m);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < m; i++) {
            const T* row = centered.data() + static_cast<std::size_t>(i) * d;
            if constexpr (std::is_same_v<T, float>) {
                new_norm_sq[i] = cblas_sdot(d, row, 1, row, 1);
            } else if constexpr (std::is_same_v<T, double>) {
                new_norm_sq[i] = cblas_ddot(d, row, 1, row, 1);
            }
        }

        // With beta = 0, GEMM overwrites the entire output buffer.
        const auto count = static_cast<std::size_t>(n) * m;
        std::unique_ptr<T[]> dot_products(new T[count]);
        if (d == 0) std::fill_n(dot_products.get(), count, T(0));
        if constexpr (std::is_same_v<T, float>) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, m, d, 1.0f,
                        data.data(), d, centered.data(), d, 0.0f, dot_products.get(), m);
        } else if constexpr (std::is_same_v<T, double>) {
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, m, d, 1.0,
                        data.data(), d, centered.data(), d, 0.0, dot_products.get(), m);
        }

        // Visit projection ranks in ascending order for each query. In a
        // shared window, read consecutive columns of a GEMM row together.
        const auto scan = [&](int first, int last, int start, int stop) {
            for (int k = first; k < last; ++k) {
                const auto& p = sorted_proj_idx[k];
                const int idx = std::get<1>(p);
                const T* row = dot_products.get() + static_cast<std::size_t>(idx) * m;
                for (int j = start; j < stop; ++j) {
                    const T dist_sq = std::get<2>(p) + new_norm_sq[j] - T(2.0) * row[j];
                    if (dist_sq <= R_sq) all_indices[j].push_back(idx);
                }
            }
        };

        // Give each block exclusive ownership of its output vectors.
        const int width = std::clamp(m / omp_get_max_threads(), 1, 32);
        const int blocks = 1 + (m - 1) / width;
        #pragma omp parallel for schedule(dynamic)
        for (int block = 0; block < blocks; ++block) {
            const int start = block * width;
            const int stop = start + std::min(width, m - start);
            const int left = *std::max_element(lo.begin() + start, lo.begin() + stop);
            const int right = *std::min_element(hi.begin() + start, hi.begin() + stop);
            if (left >= right) {
                for (int j = start; j < stop; ++j) scan(lo[j], hi[j], j, j + 1);
                continue;
            }
            for (int j = start; j < stop; ++j) scan(lo[j], left, j, j + 1);
            scan(left, right, start, stop);
            for (int j = start; j < stop; ++j) scan(right, hi[j], j, j + 1);
        }
        return all_indices;
    }

    void set_num_threads(int num_threads) {
        omp_set_num_threads(num_threads);
    }
};

using SNN_FLOAT = SNN<float>;
using SNN_DOUBLE = SNN<double>;

PYBIND11_MODULE(snnomp, m) {
    m.doc() = "SNN library with OpenMP optimization for float and double precision";

    py::class_<SNN_FLOAT>(m, "SNN_FLOAT")
        .def(py::init<py::array_t<float>, int>(), py::arg("input_data"), py::arg("num_threads") = 4)
        .def("query_radius", &SNN_FLOAT::query_radius)
        .def("query_radius_batch", &SNN_FLOAT::query_radius_batch)
        .def("set_num_threads", &SNN_FLOAT::set_num_threads)
        .def_readonly("mean", &SNN_FLOAT::mean)
        .def_readonly("first_pc", &SNN_FLOAT::first_pc);

    py::class_<SNN_DOUBLE>(m, "SNN_DOUBLE")
        .def(py::init<py::array_t<double>, int>(), py::arg("input_data"), py::arg("num_threads") = 4)
        .def("query_radius", &SNN_DOUBLE::query_radius)
        .def("query_radius_batch", &SNN_DOUBLE::query_radius_batch)
        .def("set_num_threads", &SNN_DOUBLE::set_num_threads)
        .def_readonly("mean", &SNN_DOUBLE::mean)
        .def_readonly("first_pc", &SNN_DOUBLE::first_pc);
}