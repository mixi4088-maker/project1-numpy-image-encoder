import numpy as np

np.set_printoptions(precision=6, suppress=True)

a = np.array([[[0.20, -0.40], [0.70, 0.10]],
              [[0.30, 0.80], [-0.20, 0.50]],
              [[-0.10, 0.60], [0.40, -0.30]]])
b = a + 0.10
batch = np.stack([a, b], axis=0)
print('[NP-E8] batch shape =', batch.shape)
print('  blue channels (C=2):\n', batch[:, 2, :, :])
hwc = batch.transpose(0, 2, 3, 1)
print('  NHWC shape =', hwc.shape)
