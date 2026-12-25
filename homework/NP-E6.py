import numpy as np

np.set_printoptions(precision=6, suppress=True)

A = np.array([[0.20, -0.50, 1.10],
              [0.80, 0.40, -0.30]])

col_sum = A.sum(axis=0)
row_mean = A.mean(axis=1)
print('[NP-E6] sum(axis=0) =', col_sum, 'shape=', col_sum.shape)
print('  mean(axis=1) =', row_mean, 'shape=', row_mean.shape)
print('  max =', A.max(), 'at', np.unravel_index(A.argmax(), A.shape))
