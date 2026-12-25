"""NumPy 数值计算练习：8 道基础题 + 4 道中等题。

运行：python numpy_homework.py
每题均独立使用题目给定数组，保留完整计算精度；展示结果保留 6 位小数。
简答说明以注释形式写在对应题段。
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True)


# ---------------------------------------------------------------------------
# NP-E1 数组、形状与切片 [基础]
# ---------------------------------------------------------------------------
def np_e1():
    A = np.array([[0.20, -0.50, 1.10, 0.40],
                  [0.80, 0.30, -0.70, 0.60],
                  [-0.40, 0.90, 0.10, -0.20]])
    # 1) 二维数组的维数、形状与元素总数
    print('[NP-E1] ndim, shape, size =', A.ndim, A.shape, A.size)
    # 2) 第 2 行（下标 1）是 (4,) 一维数组；最后 2 列是 (3,2) 二维数组
    row1 = A[1, :]
    last2 = A[:, -2:]
    print('  row 1:', row1, 'shape=', row1.shape)
    print('  last 2 cols:\n', last2, 'shape=', last2.shape)
    # 3) 先复制（避免视图修改原数组），再用布尔掩码把负数置零
    B = A.copy()
    B[B < 0] = 0.0
    print('  B (negatives -> 0):\n', B)
    assert np.all(A[A < 0] < 0), 'A must stay unchanged'
    # 讲评：若 B = A 而非 A.copy()，布尔赋值只会修改 B 指向的同一块内存，A 会被污染。
    # 边界输入：全零或全正数组时 B 与 A 相同。


# ---------------------------------------------------------------------------
# NP-E2 逐元素乘法、点乘与长度 [基础]
# ---------------------------------------------------------------------------
def np_e2():
    a = np.array([0.80, -0.60, 0.70])
    b = np.array([-0.20, 0.90, 0.40])
    # a * b 是逐元素乘法，返回 (3,) 数组；a @ b 是点乘，返回 0 维标量
    elem = a * b
    dot = a @ b
    print('[NP-E2] a * b =', elem, 'shape=', elem.shape)
    print('  a @ b =', dot, 'shape=', np.shape(dot))
    # 平方、求和、开平方实现欧氏长度
    len_a = np.sqrt(np.sum(a ** 2))
    len_b = np.sqrt(np.sum(b ** 2))
    print('  ||a|| =', len_a, ' ||b|| =', len_b)
    np.testing.assert_allclose(len_a, np.linalg.norm(a), atol=1e-6)
    np.testing.assert_allclose(len_b, np.linalg.norm(b), atol=1e-6)
    # 讲评：一维向量 @ 一维向量不产生矩阵，而是标量；np.linalg.norm 等价校验。


# ---------------------------------------------------------------------------
# NP-E3 两个向量的夹角 [基础]
# ---------------------------------------------------------------------------
def angle_deg(a, b):
    """返回两个同维非零一维向量的夹角（角度制）。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or a.shape != b.shape:
        raise ValueError('a and b must be 1-D arrays of the same length')
    na = np.sqrt(np.sum(a * a))
    nb = np.sqrt(np.sum(b * b))
    if na == 0.0 or nb == 0.0:
        raise ValueError('zero vector has no direction/angle')
    # 浮点舍入可能让余弦略超 [-1, 1]，必须 clip 后再 arccos
    cosine = np.clip((a @ b) / (na * nb), -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def np_e3():
    a = np.array([1.00, -1.00])
    b = np.array([1.00, 0.00])
    print('[NP-E3] angle_deg(a, b) =', angle_deg(a, b))
    try:
        angle_deg(np.zeros(2), b)
    except ValueError as exc:
        print('  zero-vector guard:', exc)


# ---------------------------------------------------------------------------
# NP-E4 两个点的距离 [基础]
# ---------------------------------------------------------------------------
def np_e4():
    p = np.array([-0.50, 1.20, 2.00])
    q = np.array([0.80, -0.40, 1.10])
    diff = p - q
    euclidean = np.sqrt(np.sum(diff ** 2))
    manhattan = np.sum(np.abs(diff))
    print('[NP-E4] p - q =', diff, 'shape=', diff.shape)
    print('  Euclidean =', euclidean, ' Manhattan =', manhattan)
    # 讲评：差向量把“两点距离”转成“一个向量的长度/绝对值求和”。


# ---------------------------------------------------------------------------
# NP-E5 把向量变为单位长度 [基础]
# ---------------------------------------------------------------------------
def unit_vector(a):
    """返回与 a 同方向、长度为 1 的新数组；零向量抛 ValueError。"""
    a = np.asarray(a, dtype=float)
    length = np.sqrt(np.sum(a * a))
    if length == 0.0:
        raise ValueError('zero vector cannot be normalized')
    return a / length


def np_e5():
    a = np.array([-1.20, 0.40, 0.80])
    u = unit_vector(a)
    print('[NP-E5] unit_vector =', u, 'shape=', u.shape)
    assert np.allclose(np.sqrt(np.sum(u * u)), 1.0)
    # a / length 生成新数组，不修改原数组；这也是最终编码器最后一步的原理。


# ---------------------------------------------------------------------------
# NP-E6 沿不同 axis 汇总 [基础]
# ---------------------------------------------------------------------------
def np_e6():
    A = np.array([[0.20, -0.50, 1.10],
                  [0.80, 0.40, -0.30]])
    col_sum = A.sum(axis=0)   # 沿行方向压缩，按列求和 -> (3,)
    row_mean = A.mean(axis=1) # 沿列方向压缩，按行求均值 -> (2,)
    print('[NP-E6] sum(axis=0) =', col_sum, 'shape=', col_sum.shape)
    print('  mean(axis=1) =', row_mean, 'shape=', row_mean.shape)
    print('  max =', A.max(), 'at', np.unravel_index(A.argmax(), A.shape))
    # axis=0 对应“把第 0 轴（行）合并”，所以结果保留列轴；axis=1 反之。


# ---------------------------------------------------------------------------
# NP-E7 一次广播，处理所有行 [基础]
# ---------------------------------------------------------------------------
def np_e7():
    X = np.array([[0.80, -0.60, 0.70],
                  [-0.40, 0.50, 0.20]])
    scale = np.array([1.50, 0.50, -1.00])
    bias = np.array([-0.10, 0.20, 0.30])
    Y = X * scale + bias  # (2,3) * (3,) + (3,) -> (2,3)
    print('[NP-E7] Y =\n', Y, 'shape=', Y.shape)
    # 讲评：scale、bias 的 (3,) 在左侧补维度变成 (1,3)，再沿 batch/行轴广播到两行。


# ---------------------------------------------------------------------------
# NP-E8 把两张图像组成一个 batch [基础]
# ---------------------------------------------------------------------------
def np_e8():
    a = np.array([[[0.20, -0.40], [0.70, 0.10]],
                  [[0.30, 0.80], [-0.20, 0.50]],
                  [[-0.10, 0.60], [0.40, -0.30]]])
    b = a + 0.10
    batch = np.stack([a, b], axis=0)   # (2,3,2,2) = (B,C,H,W)
    print('[NP-E8] batch shape =', batch.shape)
    print('  blue channels (C=2):\n', batch[:, 2, :, :])
    hwc = batch.transpose(0, 2, 3, 1)  # (B,C,H,W) -> (B,H,W,C)
    print('  NHWC shape =', hwc.shape)
    # 讲评：np.stack 新增第 0 轴；transpose 只重排轴，不改变数据存储顺序语义。


# ---------------------------------------------------------------------------
# NP-M1 批量计算夹角 [中等]
# ---------------------------------------------------------------------------
def angles_to(query, X):
    """不逐行循环，返回查询向量与 X 每行的夹角（度）；零行返回 nan。"""
    query = np.asarray(query, dtype=float)
    X = np.asarray(X, dtype=float)
    q_norm = np.sqrt(np.sum(query * query))
    if q_norm == 0.0:
        raise ValueError('query must be nonzero')
    x_norms = np.sqrt(np.sum(X * X, axis=-1))          # (N,)
    valid = x_norms > 0
    # 零行用 1.0 占位避免除零警告，最后再把对应结果改为 nan
    safe_norms = np.where(valid, x_norms, 1.0)
    cosine = (X @ query) / (safe_norms * q_norm)        # (N,)
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return np.where(valid, angles, np.nan)


def np_m1():
    query = np.array([0.60, -0.80, 0.00])
    X = np.array([[0.30, -0.40, 0.00],
                  [-0.60, 0.80, 0.00],
                  [0.80, 0.60, 0.00],
                  [0.00, 0.00, 0.00]])
    result = angles_to(query, X)
    print('[NP-M1] angles =', result, 'shape=', result.shape)
    assert result.shape == (4,) and np.isnan(result[3])


# ---------------------------------------------------------------------------
# NP-M2 用余弦相似度做 Top-k 检索 [中等]
# ---------------------------------------------------------------------------
def top_k_cosine(query, gallery, k):
    """返回 (indices, scores, ids)；零向量行被排除，同分保持原行顺序。"""
    query = np.asarray(query, dtype=float)
    gallery = np.asarray(gallery, dtype=float)
    if query.ndim != 1 or gallery.ndim != 2 or query.shape[0] != gallery.shape[1]:
        raise ValueError('shape mismatch between query and gallery')
    q_norm = np.sqrt(np.sum(query * query))
    if q_norm == 0.0:
        raise ValueError('query must be nonzero')
    g_norms = np.sqrt(np.sum(gallery * gallery, axis=1))
    valid = np.flatnonzero(g_norms > 0)
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool) or k <= 0 or k > len(valid):
        raise ValueError('k must be a positive integer <= number of valid rows')
    scores = (gallery[valid] @ query) / (g_norms[valid] * q_norm)
    scores = np.clip(scores, -1.0, 1.0)
    # 取负分升序排序实现降序；stable 保证分数相同时按 valid 中的原顺序排列
    order = np.argsort(-scores, kind='stable')[:k]
    return valid[order], scores[order]


def np_m2():
    query = np.array([0.60, -0.80, 0.00])
    gallery = np.array([[0.60, -0.80, 0.00],
                        [0.30, -0.40, 0.00],
                        [0.80, 0.60, 0.00],
                        [-0.60, 0.80, 0.00],
                        [0.00, 0.00, 0.00]])
    ids = np.array(['img_a', 'img_b', 'img_c', 'img_d', 'img_zero'])
    idx, scores = top_k_cosine(query, gallery, 3)
    print('[NP-M2] top-3 indices =', idx, 'scores =', scores)
    print('  top-3 ids =', ids[idx])
    assert len(idx) == 3 and 4 not in idx


# ---------------------------------------------------------------------------
# NP-M3 所有点对之间的距离矩阵 [中等]
# ---------------------------------------------------------------------------
def np_m3():
    A = np.array([[0.20, -0.40],
                  [0.80, 0.30],
                  [-0.50, 0.70]])
    B = np.array([[0.10, 0.20],
                  [-0.60, -0.20]])
    # 广播差数组：A[:,None,:] (3,1,2) - B[None,:,:] (1,2,2) -> (3,2,2)
    diff = A[:, None, :] - B[None, :, :]
    D = np.sqrt(np.sum(diff * diff, axis=-1))  # (3,2), D[i,j]=dist(A[i],B[j])
    nearest = np.argmin(D, axis=1)             # (3,)
    print('[NP-M3] diff shape =', diff.shape)
    print('  distance matrix D =\n', D, 'shape=', D.shape)
    print('  nearest B index per A row =', nearest)
    # 不使用双重循环，diff 的第 0 轴对应 A、第 1 轴对应 B。


# ---------------------------------------------------------------------------
# NP-M4 用矩阵运算完成一次前向计算 [中等]
# ---------------------------------------------------------------------------
def np_m4():
    X = np.array([[0.80, -0.60, 0.70],
                  [-0.40, -0.50, 0.90]])
    W1 = np.array([[-0.10, 0.20, -0.80],
                   [0.30, -0.50, 0.10]])
    b1 = np.array([-0.15, 0.05])
    W2 = np.array([[0.20, -0.60], [-0.80, 0.52]])
    b2 = np.array([0.10, -0.20])
    Z = X @ W1.T + b1          # (2,3) @ (3,2) + (2,) -> (2,2)
    H = np.maximum(Z, 0.0)     # ReLU，逐元素
    Y = H @ W2.T + b2          # (2,2) @ (2,2) + (2,) -> (2,2)
    print('[NP-M4] Z =\n', Z, 'shape=', Z.shape)
    print('  H =\n', H, 'shape=', H.shape)
    print('  Y =\n', Y, 'shape=', Y.shape)
    # 讲评：线性层权重按 (out,in) 存储，所以必须转置后右乘；批量样本一次算完。


if __name__ == '__main__':
    for fn in (np_e1, np_e2, np_e3, np_e4, np_e5, np_e6, np_e7, np_e8,
               np_m1, np_m2, np_m3, np_m4):
        fn()
    print('\nAll 12 NumPy exercises completed.')
