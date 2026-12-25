import numpy as np

np.set_printoptions(precision=6, suppress=True)

A = np.array([[0.20, -0.40],
              [0.80, 0.30],
              [-0.50, 0.70]])
B = np.array([[0.10, 0.20],
              [-0.60, -0.20]])

diff = A[:, None, :] - B[None, :, :]
D = np.sqrt(np.sum(diff * diff, axis=-1))
nearest = np.argmin(D, axis=1)
print('[NP-M3] diff shape =', diff.shape)
print('  distance matrix D =\n', D, 'shape=', D.shape)
print('  nearest B index per A row =', nearest)
