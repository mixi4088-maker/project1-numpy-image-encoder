import numpy as np

np.set_printoptions(precision=6, suppress=True)

X = np.array([[0.80, -0.60, 0.70],
              [-0.40, 0.50, 0.20]])
scale = np.array([1.50, 0.50, -1.00])
bias = np.array([-0.10, 0.20, 0.30])

Y = X * scale + bias
print('[NP-E7] Y =\n', Y, 'shape=', Y.shape)
