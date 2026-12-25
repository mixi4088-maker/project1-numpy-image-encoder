import numpy as np

np.set_printoptions(precision=6, suppress=True)

X = np.array([[0.80, -0.60, 0.70],
              [-0.40, -0.50, 0.90]])
W1 = np.array([[-0.10, 0.20, -0.80],
               [0.30, -0.50, 0.10]])
b1 = np.array([-0.15, 0.05])
W2 = np.array([[0.20, -0.60], [-0.80, 0.52]])
b2 = np.array([0.10, -0.20])

Z = X @ W1.T + b1
H = np.maximum(Z, 0.0)
Y = H @ W2.T + b2
print('[NP-M4] Z =\n', Z, 'shape=', Z.shape)
print('  H =\n', H, 'shape=', H.shape)
print('  Y =\n', Y, 'shape=', Y.shape)
