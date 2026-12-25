import numpy as np

np.set_printoptions(precision=6, suppress=True)


def unit_vector(a):
    a = np.asarray(a, dtype=float)
    length = np.sqrt(np.sum(a * a))
    if length == 0.0:
        raise ValueError('zero vector cannot be normalized')
    return a / length


a = np.array([-1.20, 0.40, 0.80])
u = unit_vector(a)
print('[NP-E5] unit_vector =', u, 'shape=', u.shape)
assert np.allclose(np.sqrt(np.sum(u * u)), 1.0)
