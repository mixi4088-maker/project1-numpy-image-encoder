import numpy as np

np.set_printoptions(precision=6, suppress=True)

A = np.array([[0.20, -0.50, 1.10, 0.40],
              [0.80, 0.30, -0.70, 0.60],
              [-0.40, 0.90, 0.10, -0.20]])

print('[NP-E1] ndim, shape, size =', A.ndim, A.shape, A.size)

row1 = A[1, :]
last2 = A[:, -2:]
print('  row 1:', row1, 'shape=', row1.shape)
print('  last 2 cols:\n', last2, 'shape=', last2.shape)

B = A.copy()
B[B < 0] = 0.0
print('  B (negatives -> 0):\n', B)
assert np.all(A[A < 0] < 0)
