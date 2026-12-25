import numpy as np

np.set_printoptions(precision=6, suppress=True)


def angle_deg(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError('a and b must be 1-D arrays of the same length')
    na = np.sqrt(np.sum(a * a))
    nb = np.sqrt(np.sum(b * b))
    if na == 0.0 or nb == 0.0:
        raise ValueError('zero vector has no direction/angle')
    cosine = np.clip((a @ b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


a = np.array([1.00, -1.00])
b = np.array([1.00, 0.00])
print('[NP-E3] angle_deg(a, b) =', angle_deg(a, b))
try:
    angle_deg(np.zeros(2), b)
except ValueError as exc:
    print('  zero-vector guard:', exc)
