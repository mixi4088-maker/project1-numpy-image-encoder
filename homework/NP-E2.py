import numpy as np

np.set_printoptions(precision=6, suppress=True)

a = np.array([0.80, -0.60, 0.70])
b = np.array([-0.20, 0.90, 0.40])

elem = a * b
dot = a @ b
print('[NP-E2] a * b =', elem, 'shape=', elem.shape)
print('  a @ b =', dot, 'shape=', np.shape(dot))

len_a = np.sqrt(np.sum(a ** 2))
len_b = np.sqrt(np.sum(b ** 2))
print('  ||a|| =', len_a, ' ||b|| =', len_b)
np.testing.assert_allclose(len_a, np.linalg.norm(a), atol=1e-6)
np.testing.assert_allclose(len_b, np.linalg.norm(b), atol=1e-6)
