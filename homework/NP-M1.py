import numpy as np

np.set_printoptions(precision=6, suppress=True)


def angles_to(query, X):
    query = np.asarray(query, dtype=float)
    X = np.asarray(X, dtype=float)
    q_norm = np.sqrt(np.sum(query * query))
    if q_norm == 0.0:
        raise ValueError('query must be nonzero')
    x_norms = np.sqrt(np.sum(X * X, axis=-1))
    valid = x_norms > 0
    safe_norms = np.where(valid, x_norms, 1.0)
    cosine = (X @ query) / (safe_norms * q_norm)
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.where(valid, angles, np.nan)


query = np.array([0.60, -0.80, 0.00])
X = np.array([[0.30, -0.40, 0.00],
              [-0.60, 0.80, 0.00],
              [0.80, 0.60, 0.00],
              [0.00, 0.00, 0.00]])
result = angles_to(query, X)
print('[NP-M1] angles =', result, 'shape=', result.shape)
assert result.shape == (4,) and np.isnan(result[3])
