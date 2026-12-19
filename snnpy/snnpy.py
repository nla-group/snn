
import numpy as np
from scipy.linalg import get_blas_funcs, eigh


class build_snn_model:
    def __init__( self, data, verbose=1):
        self.verbose = verbose
        
        self.mu = data.mean(axis=0)
        data = data - self.mu
        if data.shape[1]>1 and data.shape[1]<=2 :
            gemm = get_blas_funcs("gemm", [data.T, data])
            dTd = gemm(1, data.T, data)
            _, v = eigh(dTd, subset_by_index=[data.shape[1]-1, data.shape[1]-1])
            sort_vals = data@v.reshape(-1)
            
        elif data.shape[1]>2:
            dTd = np.dot(data.T, data)
            _, v = eigh(dTd, subset_by_index=[data.shape[1]-1, data.shape[1]-1])
            sort_vals = data@v.reshape(-1)
            
        else:
            sort_vals = data[:,0].reshape(-1)
        
        self.sort_id = np.argsort(sort_vals)
        self.sort_vals = sort_vals[self.sort_id]
        self.data = data[self.sort_id]
        self.v = v.reshape(-1)
        self.xxt = np.einsum('ij,ij->i', self.data, self.data) # np.linalg.norm(X, axis=1)**2
    
    
    def query_radius(self, query, r, return_distance=False):
        query = np.subtract(query, self.mu)
        sv_q = np.inner(query, self.v)
        left = self.sort_vals.searchsorted(sv_q - r)
        right = self.sort_vals.searchsorted(sv_q + r)
        dist_set = euclid(self.xxt[left:right], self.data[left:right], query)

        filter_r = dist_set <= r**2
        knn_ind = self.sort_id[left:right][filter_r]

        if return_distance:
            knn_dist = np.sqrt(dist_set[filter_r])
            return knn_ind, knn_dist
        else:
            return knn_ind
        
    
    def batch_query_radius(self, queries, r, return_distance=False):
        queries = queries - self.mu
        sv_q = queries @ self.v  
        r_sq = r ** 2

        left = self.sort_vals.searchsorted(sv_q - r)
        right = self.sort_vals.searchsorted(sv_q + r)

        results = []
        distances = []

        # Preserve the per-row reduction for strided input. Limit the size
        # of the temporary square array on the contiguous fast path.
        norms = None
        if (type(queries) is np.ndarray and queries.ndim == 2
                and queries.flags.c_contiguous and queries.dtype.kind == 'f'
                and len(queries) > 1):
            norms = np.empty(len(queries), dtype=queries.dtype)
            block = max(1, (1 << 20) // max(1, queries.strides[0]))
            for start in range(0, len(queries), block):
                rows = slice(start, start + block)
                norms[rows] = np.sum(queries[rows] ** 2, axis=1)

        for i in range(len(queries)):
            idx_range = slice(left[i], right[i])
            norm = norms[i] if norms is not None else np.sum(queries[i] ** 2)
            dist_sq = _dist_sq(
                self.xxt[idx_range] + norm, self.data[idx_range] @ queries[i]
            )

            mask = dist_sq <= r_sq
            results.append(self.sort_id[idx_range][mask])
            if return_distance:
                distances.append(np.sqrt(dist_sq[mask]))

        return (results, distances) if return_distance else results
    

def _dist_sq(norm_sum, dots):
    # Only mutate the fresh dot-product buffer, never a model or query view.
    if (type(dots) is np.ndarray and type(norm_sum) is np.ndarray
            and dots.dtype.kind == 'f'
            and dots.dtype == norm_sum.dtype and dots.shape == norm_sum.shape):
        dots *= 2
        return np.subtract(norm_sum, dots, out=dots)
    return norm_sum - 2 * dots


def euclid(xxt, X, v):
    dist_sq = _dist_sq(xxt + np.inner(v, v).ravel(), X.dot(v))
    return dist_sq.astype(float, copy=False)
