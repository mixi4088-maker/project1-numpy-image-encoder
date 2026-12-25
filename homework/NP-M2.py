import numpy as np

np.set_printoptions(precision=6, suppress=True)


def top_k_cosine(query, gallery, k):
    query = np.asarray(query, dtype=float)
    gallery = np.asarray(gallery, dtype=float)
    if query.ndim != 1 or gallery.ndim != 2 or query.shape[0] != gallery.shape[1]:
        raise ValueError('shape mismatch between query and gallery')
    q_norm = np.sqrt(np.sum(query * query))
    if q_norm == 0.0:
        raise ValueError('query must be nonzero')
    g_norms = np.sqrt(np.sum(gallery * gallery, axis=1))
    valid = np.flatnonzero(g_norms > 0)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k <= 0 or k > len(valid):
        raise ValueError('k must be a positive integer <= number of valid rows')
    scores = (gallery[valid] @ query) / (g_norms[valid] * q_norm)
    scores = np.clip(scores, -1.0, 1.0)
    order = np.argsort(-scores, kind='stable')[:k]
    return valid[order], scores[order]


query = np.array([0.60, -0.80, 0.00])
gallery = np.array([[0.60, -0.80, 0.00],
                    [0.30, -0.40, 0.00],
                    [0.80, 0.60, 0.00],
                    [-0.60, 0.80, 0.00],
                    [0.00, 0.00, 0.00]])
ids = np.array(['img_a', 'img_b', 'img_c', 'img_d', 'img_zero'])
idx, scores = top_k_cosine(query, gallery, 3)
print('[NP-M2] top-3 indices =', idx, 'scores =', scores)
print('  top-3 ids =', ids[idx])
assert len(idx) == 3 and 4 not in idx
