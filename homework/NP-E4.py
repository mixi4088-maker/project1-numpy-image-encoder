import numpy as np

np.set_printoptions(precision=6, suppress=True)

p = np.array([-0.50, 1.20, 2.00])
q = np.array([0.80, -0.40, 1.10])

diff = p - q
euclidean = np.sqrt(np.sum(diff ** 2))
manhattan = np.sum(np.abs(diff))
print('[NP-E4] p - q =', diff, 'shape=', diff.shape)
print('  Euclidean =', euclidean, ' Manhattan =', manhattan)
