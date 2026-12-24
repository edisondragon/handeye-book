# -*- coding: utf-8 -*-
# =====================================================================
# 补课 A5《点云与几何拟合》 —— 本章全部数字的自证脚本
#
# 拆成 4 段写，用 _assemble_A5.py 拼成一个文件 _chA5.py：
#   _chA5_p1.py   [1] 点云生成与统计   [2] KD-tree     [3] 法向量估计
#   _chA5_p2.py   [4] 平面拟合         [5] RANSAC      [6] 圆拟合
#   _chA5_p3.py   [7] 球拟合           [8] ICP 点到点  [9] ICP 点到面
#   _chA5_p4.py   [10] ICP 失败模式    [11] 配准精度   [12] 断言
#
# 只用 numpy。每一个 print 出来的数都在正文里被引用。
# 每一段 [n] 都可以单独摘出来运行。
# =====================================================================

import numpy as np
np.set_printoptions(precision=6, suppress=True)
np.random.seed(20261243)


# ---------------------------------------------------------------- 公用工具
def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def rot_axis(axis, ang):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    K = np.array([[0., -axis[2], axis[1]],
                  [axis[2], 0., -axis[0]],
                  [-axis[1], axis[0], 0.]])
    return np.eye(3) + np.sin(ang) * K + (1. - np.cos(ang)) * (K @ K)


def rot_err_deg(R1, R2):
    """两个旋转矩阵之间的夹角（度）。"""
    c = (np.trace(R1.T @ R2) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def vec_ang_deg(a, b):
    """两个向量之间的夹角（度）。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def pca_frame(P):
    """返回 (质心, 协方差, 特征值升序, 特征向量列)。"""
    c = P.mean(axis=0)
    Q = P - c
    S = Q.T @ Q / len(P)
    w, V = np.linalg.eigh(S)
    return c, S, w, V


print('=' * 68)
print('[1] 点云：生成、基本统计与「点云和深度图不是一回事」')
print('=' * 68)

SIG_PC = 0.0005          # 0.5 mm，本章所有点云噪声的统一标准差
N_SPH = 2000
R_SPH = 0.100

_v = np.random.normal(size=(N_SPH, 3))
_v /= np.linalg.norm(_v, axis=1, keepdims=True)
SPH_TRUE = R_SPH * _v
SPH = SPH_TRUE + SIG_PC * np.random.normal(size=(N_SPH, 3))

N_PLN = 1500
_xy = np.random.uniform(-0.2, 0.2, size=(N_PLN, 2))
PLN_TRUE = np.column_stack([_xy[:, 0], _xy[:, 1],
                            0.03 + 0.02 * _xy[:, 0] + 0.01 * _xy[:, 1]])
PLN = PLN_TRUE + SIG_PC * np.random.normal(size=(N_PLN, 3))
PLN_N_TRUE = np.array([-0.02, -0.01, 1.0])
PLN_N_TRUE = PLN_N_TRUE / np.linalg.norm(PLN_N_TRUE)

N_CYL = 1200
_th = np.random.uniform(0, 2 * np.pi, N_CYL)
_zh = np.random.uniform(-0.1, 0.1, N_CYL)
CYL_TRUE = np.column_stack([0.05 * np.cos(_th), 0.05 * np.sin(_th), _zh])
CYL = CYL_TRUE + SIG_PC * np.random.normal(size=(N_CYL, 3))

for _nm, _P, _T in (('球面', SPH, SPH_TRUE),
                    ('平面', PLN, PLN_TRUE),
                    ('圆柱', CYL, CYL_TRUE)):
    _c, _S, _w, _V = pca_frame(_P)
    print('  %s点云  N = %d' % (_nm, len(_P)))
    print('    质心        =', _c)
    print('    包围盒下界  =', _P.min(axis=0))
    print('    包围盒上界  =', _P.max(axis=0))
    print('    协方差特征值=', _w)
    print('    点到真值 RMS= %.6e m' % np.sqrt(((_P - _T) ** 2).sum(axis=1).mean()))

print('  --- 「点云」和「深度图」的差别 ---')
_d = np.linalg.norm(SPH, axis=1)
print('    球面点到原点的距离：均值 %.6f  标准差 %.6e' % (_d.mean(), _d.std(ddof=1)))
print('    半径真值 = %.6f  ->  径向偏差均值 %.6e m' % (R_SPH, (R_SPH - _d).mean()))
print('    最近邻间距（球面）：%.6e m' % np.sqrt(4 * np.pi * R_SPH ** 2 / N_SPH))

print('  --- 有序 vs 无序 ---')
print('    深度图：点云是 H x W 的网格，邻居关系由像素坐标给出，', end='')
print('缺失处填 0')
print('    点云  ：点云是 N x 3 的无序集合，邻居关系必须【现算】')
print('    -> 这就是下一段 [2] 要解决的问题')


print()
print('=' * 68)
print('[2] KD-tree：把「找邻居」从 O(N) 压到 O(log N)')
print('=' * 68)


class KDTree(object):
    """极简 KD-tree：中位数切分 + 回溯剪枝。只为演示原理，不追求工业性能。"""

    def __init__(self, P, leaf=24):
        self.P = np.asarray(P, float)
        self.leaf = leaf
        self.nodes = []
        self.n_dist = 0          # 距离计算次数（性能指标）
        self._build(np.arange(len(self.P)), 0)

    def _build(self, ids, depth):
        me = len(self.nodes)
        self.nodes.append(None)
        if len(ids) <= self.leaf:
            self.nodes[me] = (-1, ids.copy())
            return me
        ax = depth % 3
        order = np.argsort(self.P[ids, ax], kind='stable')
        ids = ids[order]
        mid = len(ids) // 2
        sp = float(self.P[ids[mid], ax])
        left = self._build(ids[:mid], depth + 1)
        right = self._build(ids[mid:], depth + 1)
        self.nodes[me] = (ax, sp, left, right)
        return me

    def _push(self, ids, q, k, best):
        d2 = ((self.P[ids] - q) ** 2).sum(axis=1)
        self.n_dist += len(ids)
        for i, dd in zip(ids, d2):
            if len(best) < k:
                best.append((float(dd), int(i)))
                best.sort()
            elif dd < best[-1][0]:
                best[-1] = (float(dd), int(i))
                best.sort()

    def _query(self, node, q, k, best):
        nd = self.nodes[node]
        if nd[0] == -1:
            self._push(nd[1], q, k, best)
            return
        ax, sp, l, r = nd
        diff = q[ax] - sp
        near, far = (l, r) if diff <= 0 else (r, l)
        self._query(near, q, k, best)
        if len(best) < k or diff * diff < best[-1][0]:
            self._query(far, q, k, best)

    def query(self, q, k=1):
        best = []
        self.n_dist = 0
        self._query(0, np.asarray(q, float), k, best)
        idx = [i for _, i in best]
        dist = [np.sqrt(dd) for dd, _ in best]
        return np.array(idx), np.array(dist)

    def depth(self, node=0):
        nd = self.nodes[node]
        if nd[0] == -1:
            return 1
        return 1 + max(self.depth(nd[2]), self.depth(nd[3]))


TREE_CLOUD = np.random.uniform(-0.3, 0.3, size=(20000, 3))
tree = KDTree(TREE_CLOUD, leaf=24)
print('  KD-tree：N = %d，叶节点容量 = 24' % len(TREE_CLOUD))
print('    节点总数   = %d' % len(tree.nodes))
print('    最大深度   = %d' % tree.depth())
print('    log2(N/24) = %.3f' % np.log2(len(TREE_CLOUD) / 24.0))

K_NN = 8
_qs = TREE_CLOUD[np.random.choice(len(TREE_CLOUD), 200, replace=False)]
_ok, _exam, _times = True, [], []
for _q in _qs:
    _i1, _d1 = tree.query(_q, K_NN)
    _exam.append(tree.n_dist)
    _d2 = np.sort(np.sqrt(((TREE_CLOUD - _q) ** 2).sum(axis=1)))[:K_NN]
    if not np.allclose(np.sort(_d1), _d2, atol=1e-12):
        _ok = False
_exam = np.array(_exam)
print('    200 次 kNN(k=8) 与暴力搜索完全一致 = %s' % _ok)
print('    平均计算距离的点数 = %.1f  （暴力要算 %d 个）'
      % (_exam.mean(), len(TREE_CLOUD)))
print('    加速比             = %.1f 倍' % (len(TREE_CLOUD) / _exam.mean()))
print('    最多计算的点数     = %d' % _exam.max())
print('    最坏 / 平均        = %.2f' % (_exam.max() / _exam.mean()))

# 叶子容量对「算多少点」的影响
print('  --- 叶子容量怎么选 ---')
for _lf in (1, 2, 4, 8, 16, 24, 64, 256):
    _t = KDTree(TREE_CLOUD, leaf=_lf)
    _e = []
    for _q in _qs[:60]:
        _t.query(_q, K_NN)
        _e.append(_t.n_dist)
    print('    leaf=%4d  节点=%6d  深度=%2d  平均算 %.1f 个点'
          % (_lf, len(_t.nodes), _t.depth(), np.mean(_e)))
print('    纯按「算距离的点数」看，叶子越小越省（leaf=1 只要 50 个点）。')
print('    但每个节点是一次 python 函数调用，节点数 = 2N/leaf，')
print('    而且要多存 N/leaf 份索引。工业实现（FLANN / Open3D）默认 8~32；')
print('    用 C 写的时候单次节点访问的常数小得多，可以选得更小。')


print()
print('=' * 68)
print('[3] 法向量估计：一个小 3x3 协方差，够不够？')
print('=' * 68)

K_NB = 20

# ---- 3.1 平面点云：真法向量已知，看「噪声能不能被平均掉」
_plan_tree = KDTree(PLN, leaf=16)
_n_est, _curv, _lam = [], [], []
for _i in range(len(PLN)):
    _ids, _ = _plan_tree.query(PLN[_i], K_NB + 1)
    _nb = PLN[_ids[1:]]
    _c, _S, _w, _V = pca_frame(_nb)
    _n = _V[:, 0]
    if _n @ PLN_N_TRUE < 0:
        _n = -_n
    _n_est.append(_n)
    _curv.append(_w[0] / _w.sum())
    _lam.append(_w)
_n_est = np.array(_n_est)
_curv = np.array(_curv)
_lam = np.array(_lam)

_ang = np.degrees(np.arccos(np.clip(_n_est @ PLN_N_TRUE, -1, 1)))
print('  --- 平面点云（N=%d，k=%d 邻域）---' % (len(PLN), K_NB))
print('    法向量角误差：中位数 %.4f deg  均值 %.4f deg  90%% 分位 %.4f deg'
      % (np.median(_ang), _ang.mean(), np.percentile(_ang, 90)))
print('    最大角误差   = %.4f deg' % _ang.max())
_ids, _dd = _plan_tree.query(PLN[0], K_NB + 1)
ELL = float(_dd[-1])
print('    邻域半径 a（第 %d 近邻距离）= %.6e m' % (K_NB, ELL))
print('    平面点云的理论采样间距       = %.6e m'
      % np.sqrt(0.4 * 0.4 / len(PLN)))
print('    邻域协方差特征值（均值）     = [%.3e %.3e %.3e]' % tuple(_lam.mean(axis=0)))
print('      理论：平面内的两个方向 a^2/4 = %.6e，法向只剩噪声 sigma^2 = %.6e'
      % (ELL ** 2 / 4.0, SIG_PC ** 2))
print('      实测 %s vs 理论 %s  ->  法向那个特征值【就是噪声方差】'
      % ('%.3e' % _lam.mean(axis=0)[0], '%.3e' % SIG_PC ** 2))
print('    曲率指标 实测均值 = %.6e   理论 sigma^2/(sigma^2 + 2*a^2/4) = %.6e'
      % (_curv.mean(), SIG_PC ** 2 / (SIG_PC ** 2 + ELL ** 2 / 2.0)))
print('    -> 平面上的「曲率」纯粹是噪声撑起来的，量级 sigma^2 / a^2')

# 预先把「面内尺度」和「法向厚度」的定义算出来，球面段要和平面段比
_THICK_P = float(np.sqrt(_lam.mean(axis=0)[0]))
_INPL_P = float(np.sqrt(0.5 * (_lam.mean(axis=0)[1] + _lam.mean(axis=0)[2])))

# ---- 3.2 球面点云：曲率指标这时候在量「真几何」
_sph_tree = KDTree(SPH, leaf=16)
_curv_s, _ang_s, _lam_s = [], [], []
for _i in range(len(SPH)):
    _ids, _ = _sph_tree.query(SPH[_i], K_NB + 1)
    _nb = SPH[_ids[1:]]
    _c, _S, _w, _V = pca_frame(_nb)
    _n = _V[:, 0]
    _nt = SPH_TRUE[_i] / R_SPH
    if _n @ _nt < 0:
        _n = -_n
    _ang_s.append(np.degrees(np.arccos(np.clip(_n @ _nt, -1, 1))))
    _curv_s.append(_w[0] / _w.sum())
    _lam_s.append(_w)
_ang_s = np.array(_ang_s)
_curv_s = np.array(_curv_s)
_lam_s = np.array(_lam_s)
_ids, _dd = _sph_tree.query(SPH[0], K_NB + 1)
ELL_S = float(_dd[-1])
SAG = ELL_S ** 2 / (8 * R_SPH)
print('  --- 球面点云（R=%.3f m，k=%d 邻域）---' % (R_SPH, K_NB))
print('    法向量角误差：中位数 %.4f deg  均值 %.4f deg  90%% 分位 %.4f deg'
      % (np.median(_ang_s), _ang_s.mean(), np.percentile(_ang_s, 90)))
print('    邻域弦长 l   = %.6e m' % ELL_S)
print('    矢高 l^2/(8R) = %.6e m   vs 噪声 sigma = %.6e m  （同一量级！）'
      % (SAG, SIG_PC))
print('    邻域协方差特征值（均值）     = [%.3e %.3e %.3e]' % tuple(_lam_s.mean(axis=0)))
_THICK_S = float(np.sqrt(_lam_s.mean(axis=0)[0]))
_INPL_S = float(np.sqrt(0.5 * (_lam_s.mean(axis=0)[1] + _lam_s.mean(axis=0)[2])))
print('    法向「厚度」 sqrt(lambda0)：平面 %.3e  球面 %.3e  比值 %.2f'
      % (_THICK_P, _THICK_S, _THICK_S / _THICK_P))
print('    面内尺度 sqrt((l1+l2)/2)：平面 %.3e  球面 %.3e  比值 %.2f'
      % (_INPL_P, _INPL_S, _INPL_S / _INPL_P))
_RATIO_PRED = (_THICK_S / _THICK_P) / (_INPL_S / _INPL_P)
print('    角误差 ~ 厚度 / 面内尺度  ->  预测比值 %.2f   实测比值 %.2f'
      % (_RATIO_PRED, np.median(_ang_s) / np.median(_ang)))
print('    -> 曲面上 PCA 拟合的是「邻域的平均切平面」：')
print('       邻域在法向的厚度 = 噪声 与 矢高 叠加（球面是平面的 %.2f 倍），'
      % (_THICK_S / _THICK_P))
print('       而邻域本身更小（面内尺度是平面的 %.2f 倍），两个效应相除就是角误差。'
      % (_INPL_S / _INPL_P))
print('    曲率指标 实测均值 = %.6e' % _curv_s.mean())
print('    平面上的曲率指标   = %.6e' % _curv.mean())
print('    两者相差 %.1f 倍 -> 曲率指标可以直接当「平面 / 曲面」的分类器'
      % (_curv_s.mean() / _curv.mean()))

# ---- 3.3 噪声翻倍，法向量误差怎么变
print('  --- 噪声放大 4 倍（2.0 mm），角度误差怎么变 ---')
_pl2 = PLN_TRUE + 4 * SIG_PC * np.random.normal(size=(N_PLN, 3))
_t2 = KDTree(_pl2, leaf=16)
_a2, _l2 = [], []
for _i in range(len(_pl2)):
    _ids, _ = _t2.query(_pl2[_i], K_NB + 1)
    _c, _S, _w, _V = pca_frame(_pl2[_ids[1:]])
    _n = _V[:, 0]
    if _n @ PLN_N_TRUE < 0:
        _n = -_n
    _a2.append(np.degrees(np.arccos(np.clip(_n @ PLN_N_TRUE, -1, 1))))
    _l2.append(_w)
_a2 = np.array(_a2)
_l2 = np.array(_l2)
print('    sigma=0.5mm 中位角误差 = %.4f deg   法向特征值 = %.3e'
      % (np.median(_ang), _lam.mean(axis=0)[0]))
print('    sigma=2.0mm 中位角误差 = %.4f deg   法向特征值 = %.3e'
      % (np.median(_a2), _l2.mean(axis=0)[0]))
print('    角误差 比值 = %.2f   （线性理论：噪声 x4 -> 角误差 x4）'
      % (np.median(_a2) / np.median(_ang)))
print('    法向特征值 比值 = %.2f （理论：x16，因为它是方差）'
      % (_l2.mean(axis=0)[0] / _lam.mean(axis=0)[0]))
# -*- coding: utf-8 -*-
# _chA5_p2.py —— [4] 平面拟合  [5] RANSAC  [6] 圆拟合


print()
print('=' * 68)
print('[4] 平面拟合：两种「最小二乘」差了十万八千里')
print('=' * 68)


def fit_plane_tls(P):
    """总体最小二乘（TLS）：最小化【到平面的垂直距离】平方和。
    闭式解 = 协方差矩阵最小特征值对应的特征向量。"""
    c, S, w, V = pca_frame(P)
    n = V[:, 0].copy()
    return n, float(-n @ c)


def fit_plane_ols(P):
    """普通最小二乘（OLS）：把 z 当因变量，最小化【竖直方向】残差平方和。
    平面写成 z = a x + b y + c。"""
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    sol, _, _, _ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    n = np.array([-sol[0], -sol[1], 1.0])
    n /= np.linalg.norm(n)
    return n, -float(n @ P.mean(axis=0)), sol


def plane_rms(P, n, d):
    """【垂直距离】的 RMS。"""
    return float(np.sqrt(np.mean((P @ n + d) ** 2)))


def n_ang(n, nt):
    """两个【法向量】之间的夹角（度）。法向量的正负号没有意义，取 |cos|。"""
    n = np.asarray(n, float)
    nt = np.asarray(nt, float)
    c = abs(n @ nt) / (np.linalg.norm(n) * np.linalg.norm(nt))
    return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))))


def z_rms(P, sol):
    """OLS 自己最小化的那个量：竖直(z)残差的 RMS。"""
    r = P[:, 2] - (sol[0] * P[:, 0] + sol[1] * P[:, 1] + sol[2])
    return float(np.sqrt(np.mean(r ** 2)))


def sample_plane(n, sig_xyz, R=None):
    xy = np.random.uniform(-0.2, 0.2, size=(n, 2))
    P = np.column_stack([xy[:, 0], xy[:, 1],
                         0.03 + 0.02 * xy[:, 0] + 0.01 * xy[:, 1]])
    P = P + np.random.normal(size=(n, 3)) * np.asarray(sig_xyz, float)
    if R is not None:
        P = P @ R.T
    return P


n_tls, d_tls = fit_plane_tls(PLN)
n_ols, d_ols, sol_ols = fit_plane_ols(PLN)
print('  --- 情形 1：平面近似水平 ---')
print('    真值法向量        =', PLN_N_TRUE)
print('    TLS 法向量        =', n_tls)
print('    OLS 法向量        =', n_ols)
print('    TLS 角误差        = %.4f deg' % n_ang(n_tls, PLN_N_TRUE))
print('    OLS 角误差        = %.4f deg' % n_ang(n_ols, PLN_N_TRUE))
print('    TLS 垂直距离 RMS  = %.6e m' % plane_rms(PLN, n_tls, d_tls))
print('    OLS 垂直距离 RMS  = %.6e m' % plane_rms(PLN, n_ols, d_ols))
print('    OLS 竖直 z 残差   = %.6e m   （噪声 sigma = %.6e m）'
      % (z_rms(PLN, sol_ols), SIG_PC))
print('    -> 平面水平时，法线方向和 z 方向重合，两者几乎是同一件事。')

# 绕 x 轴精确转 90 度：平面【精确竖直】，z 不再由 (x,y) 决定
ROT_V = rot_x(np.pi / 2.0)
PLN_V = PLN @ ROT_V.T
PLN_N_V = ROT_V @ PLN_N_TRUE
n_tls_v, d_tls_v = fit_plane_tls(PLN_V)
n_ols_v, d_ols_v, sol_ols_v = fit_plane_ols(PLN_V)
print('  --- 情形 2：绕 x 轴精确转 90 度（平面精确竖直）---')
print('    真值法向量        =', PLN_N_V)
print('    TLS 法向量        =', n_tls_v)
print('    OLS 法向量        =', n_ols_v)
print('    TLS 角误差        = %.4f deg' % n_ang(n_tls_v, PLN_N_V))
print('    OLS 角误差        = %.4f deg' % n_ang(n_ols_v, PLN_N_V))
_nv_t = -PLN_N_V if PLN_N_V[2] > 0 else PLN_N_V.copy()
A_TRUE_V = -_nv_t[0] / _nv_t[2]
B_TRUE_V = -_nv_t[1] / _nv_t[2]
print('    OLS 拟合出的 a, b = %.6f, %.6f   （真值 a, b = %.4f, %.4f）'
      % (sol_ols_v[0], sol_ols_v[1], A_TRUE_V, B_TRUE_V))
print('    OLS 竖直 z 残差   = %.6e m   <- 它自己最小化的那个量'
      % z_rms(PLN_V, sol_ols_v))
print('    TLS 垂直距离 RMS  = %.6e m' % plane_rms(PLN_V, n_tls_v, d_tls_v))
print('    OLS 垂直距离 RMS  = %.6e m' % plane_rms(PLN_V, n_ols_v, d_ols_v))
print('    -> OLS 自己最小化的那个量（竖直 z 残差）= %.2f mm，'
      % (z_rms(PLN_V, sol_ols_v) * 1000))
print('       是噪声 sigma 的 %.0f 倍 —— OLS 其实【知道】自己没拟合好。'
      % (z_rms(PLN_V, sol_ols_v) / SIG_PC))
print('       但它报出来的参数错得离谱：b 偏了 %.1f%%，法向量差了 %.3f 度。'
      % (abs(sol_ols_v[1] - B_TRUE_V) / abs(B_TRUE_V) * 100.0,
         n_ang(n_ols_v, PLN_N_V)))
print('       根因只有一个：平面竖直时 n_z -> 0，而 OLS 的参数是')
print('           a = -n_x/n_z,   b = -n_y/n_z')
print('       分母趋于 0，参数就被放大 1/|n_z| 倍（这里约 100 倍），')
print('       参数上的任何一点误差都被放大同样的倍数。')
print('       TLS 直接以「垂直距离」为目标，根本不用 n_z 做分母，所以安然无恙。')

# ---- 各向异性噪声：TLS 的唯一前提被打破了
SIG_XY_D = 0.001          # 1 mm
SIG_Z_D = 0.010           # 10 mm
ROT_T = rot_y(np.radians(60))
PLN_N_T = ROT_T @ PLN_N_TRUE
N_MC_PLN = 120

print('  --- 情形 3：平面倾斜 60 度 + 深度相机式【各向异性】噪声 ---')
print('    噪声：x/y 方向 %.1f mm，z 方向 %.1f mm'
      % (SIG_XY_D * 1000, SIG_Z_D * 1000))
print('    %6s  %14s  %14s  %8s' % ('N', '各向同性', '各向异性', '放大'))
for _N in (N_PLN, 4 * N_PLN):
    _e_iso, _e_ani = [], []
    for _ in range(N_MC_PLN):
        _Pi = sample_plane(_N, (SIG_PC, SIG_PC, SIG_PC), ROT_T)
        _n, _ = fit_plane_tls(_Pi)
        if _n @ PLN_N_T < 0:
            _n = -_n
        _e_iso.append(n_ang(_n, PLN_N_T))
        _Pa = sample_plane(_N, (SIG_XY_D, SIG_XY_D, SIG_Z_D), ROT_T)
        _n, _ = fit_plane_tls(_Pa)
        if _n @ PLN_N_T < 0:
            _n = -_n
        _e_ani.append(n_ang(_n, PLN_N_T))
    _e_iso = np.array(_e_iso)
    _e_ani = np.array(_e_ani)
    print('    %6d  %.4f deg     %.4f deg     %.1f 倍'
          % (_N, _e_iso.mean(), _e_ani.mean(), _e_ani.mean() / _e_iso.mean()))
print('    -> 各向同性：误差 ~ 1/sqrt(N)，点数是万能的。')
print('       各向异性：误差是一个【不随 N 衰减的偏置】——')
print('       点数乘 4，误差几乎没动。这就是「TLS 假设噪声各向同性」的代价。')
print('       （深度相机的 sigma_z 常常比 sigma_x/sigma_y 大一个量级，')
print('         所以对深度图做 PCA 平面拟合之前要先按噪声模型加权。）')

print()
print('=' * 68)
print('[5] RANSAC：内点率决定要抽多少次')
print('=' * 68)

N_IN = 900
N_OUT = 600
_xy_in = np.random.uniform(-0.2, 0.2, size=(N_IN, 2))
P_IN = np.column_stack([_xy_in[:, 0], _xy_in[:, 1],
                        0.03 + 0.02 * _xy_in[:, 0] + 0.01 * _xy_in[:, 1]])
P_IN = P_IN + SIG_PC * np.random.normal(size=(N_IN, 3))
P_OUT = np.random.uniform(-0.3, 0.3, size=(N_OUT, 3))
SCENE = np.vstack([P_IN, P_OUT])
W_IN = float(N_IN) / len(SCENE)

S_ = 3
P_SUC = 0.99
N_THEORY = np.log(1 - P_SUC) / np.log(1 - W_IN ** S_)
print('  场景：内点 %d + 离群点 %d = %d   ->  内点率 w = %.4f'
      % (N_IN, N_OUT, len(SCENE), W_IN))
print('  模型自由度 s = %d（3 点定一个平面）' % S_)
print('  理论采样次数 N = log(1-%.2f)/log(1-%.4f^%d) = %.4f  -> 取整 %d'
      % (P_SUC, W_IN, S_, N_THEORY, int(np.ceil(N_THEORY))))
for _w in (0.30, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95):
    _n = np.log(1 - P_SUC) / np.log(1 - _w ** S_)
    print('    w = %.2f  ->  N = %8.1f' % (_w, _n))

TAU = 3.0 * SIG_PC
print('  内点判定阈值 tau = 3 sigma = %.6e m' % TAU)


def ransac_plane(P, tau, s=3, pmax=0.99, max_iter=2000, seed_hint=None,
                 reject_degen=True):
    """返回 (n, d, mask, 用掉的迭代数, 自适应预测的迭代数)。"""
    best_n, best_d, best_cnt = None, None, -1
    best_mask = None
    need = max_iter
    used = 0
    for it in range(max_iter):
        used = it + 1
        ids = np.random.choice(len(P), s, replace=False)
        Q = P[ids]
        # 退化检测：三点的面积（叉积模长）太小就跳过
        if reject_degen:
            if np.linalg.norm(np.cross(Q[1] - Q[0], Q[2] - Q[0])) < 1e-4:
                continue
        n, d = fit_plane_tls(Q)
        cnt = int(np.sum(np.abs(P @ n + d) < tau))
        if cnt > best_cnt:
            best_cnt, best_n, best_d = cnt, n, d
            best_mask = np.abs(P @ n + d) < tau
            w = cnt / float(len(P))
            denom = np.log(max(1e-12, 1.0 - w ** s))
            if denom < 0:
                need = int(np.ceil(np.log(1 - pmax) / denom))
        if used >= need:
            break
    if best_n @ np.array([-0.02, -0.01, 1.0]) < 0:
        best_n, best_d = -best_n, -best_d
    return best_n, best_d, best_mask, used, need


_n_r, _d_r, _mask_r, _used, _need = ransac_plane(SCENE, TAU)
print('  --- RANSAC 跑出来的 ---')
print('    迭代次数               = %d（自适应估计需要 %d）' % (_used, _need))
print('    找到的内点数           = %d  （真内点 %d，命中率 %.4f）'
      % (_mask_r.sum(), N_IN, _mask_r.sum() / float(N_IN)))
print('    内点里混进来的离群点   = %d' % int((_mask_r[N_IN:]).sum()))
print('    法向量角误差           = %.4f deg'
      % n_ang(_n_r, PLN_N_TRUE))
_d_r_true = -float(PLN_N_TRUE @ P_IN.mean(axis=0))
print('    平面偏移误差           = %.6e m' % abs(_d_r - _d_r_true))
print('    内点残差 RMS           = %.6e m'
      % plane_rms(SCENE[_mask_r], _n_r, _d_r))

_n_all, _d_all = fit_plane_tls(SCENE)
print('  --- 对照：不做 RANSAC，直接对整个场景做 TLS ---')
print('    法向量角误差           = %.4f deg'
      % n_ang(_n_all, PLN_N_TRUE))
print('    垂直残差 RMS           = %.6e m' % plane_rms(SCENE, _n_all, _d_all))
print('    -> 一个 40%% 的离群点，可以把 TLS 彻底带偏（%.1f 度）。'
      % n_ang(_n_all, PLN_N_TRUE))

# ---- 退化采样：三点几乎共线时，平面根本定不下来
print('  --- 退化采样：三点几乎共线会怎样 ---')
_normals = []
for _ in range(400):
    _base = P_IN[np.random.choice(N_IN)]
    _dir = np.random.normal(size=3)
    _dir /= np.linalg.norm(_dir)
    _ts = np.array([0.0, 0.0002, 0.0004])
    _Q = _base + _ts[:, None] * _dir
    _n, _ = fit_plane_tls(_Q)
    _normals.append(_n)
_normals = np.array(_normals)
_ang_degen = np.degrees(np.arccos(np.clip(np.abs(_normals @ PLN_N_TRUE), 0, 1)))
print('    三点间距 0.2 mm（几乎共线）时，法向量角误差：')
print('      中位数 %.2f deg   90%% 分位 %.2f deg   最大 %.2f deg'
      % (np.median(_ang_degen), np.percentile(_ang_degen, 90), _ang_degen.max()))
_ok = 0
for _ in range(400):
    _ids = np.random.choice(N_IN, 3, replace=False)
    _Q = P_IN[_ids]
    _cr = np.linalg.norm(np.cross(_Q[1] - _Q[0], _Q[2] - _Q[0]))
    if _cr > 1e-4:
        _ok += 1
print('    正常采样的叉积模长 > 1e-4 的比例 = %.4f' % (_ok / 400.0))
print('    -> 退化检测（叉积模长阈值）几乎不误杀，但能挡住全部共线采样。')


print()
print('=' * 68)
print('[6] 圆拟合：代数法（Kasa）为什么在小圆弧上会错')
print('=' * 68)

C_TRUE2 = np.array([0.020, -0.030])
R_TRUE2 = 0.050
SIG_C = 0.0003
N_ARC = 200


def fit_circle_kasa(x, y):
    """Kasa 代数法：解 x^2+y^2 = 2cx*x + 2cy*y + (cx^2+cy^2-r^2)。"""
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, dd = sol
    return float(cx), float(cy), float(np.sqrt(dd + cx * cx + cy * cy))


def fit_circle_geom(x, y, c0, r0, iters=60):
    """几何法：最小化 sum (||p_i - c|| - r)^2，高斯-牛顿迭代。"""
    cx, cy, r = float(c0[0]), float(c0[1]), float(r0)
    for _ in range(iters):
        dx, dy = x - cx, y - cy
        rho = np.sqrt(dx * dx + dy * dy)
        res = rho - r
        J = np.column_stack([-dx / rho, -dy / rho, -np.ones_like(x)])
        H = J.T @ J + 1e-12 * np.eye(3)
        g = J.T @ res
        step = np.linalg.solve(H, -g)
        cx += step[0]
        cy += step[1]
        r += step[2]
        if np.linalg.norm(step) < 1e-14:
            break
    return float(cx), float(cy), float(r)


def draw_arc(half_deg, n, sig):
    if half_deg >= 180:
        th = np.random.uniform(0, 2 * np.pi, n)
    else:
        h = np.radians(half_deg)
        th = np.random.uniform(-h, h, n)
    x = C_TRUE2[0] + R_TRUE2 * np.cos(th) + sig * np.random.normal(size=n)
    y = C_TRUE2[1] + R_TRUE2 * np.sin(th) + sig * np.random.normal(size=n)
    return x, y


def mc_circle(half_deg, trials=200, n=N_ARC, sig=SIG_C):
    ek, eg, rk, rg = [], [], [], []
    for _ in range(trials):
        x, y = draw_arc(half_deg, n, sig)
        k = fit_circle_kasa(x, y)
        g = fit_circle_geom(x, y, (k[0], k[1]), k[2])
        ek.append(np.hypot(k[0] - C_TRUE2[0], k[1] - C_TRUE2[1]))
        eg.append(np.hypot(g[0] - C_TRUE2[0], g[1] - C_TRUE2[1]))
        rk.append(abs(k[2] - R_TRUE2))
        rg.append(abs(g[2] - R_TRUE2))
    return (np.array(ek), np.array(eg), np.array(rk), np.array(rg))


print('  --- 三种弧长，各 200 次蒙特卡洛（%d 点，sigma = %.2f mm）---'
      % (N_ARC, SIG_C * 1000))
print('    %-14s %22s %22s' % ('弧的半张角', 'Kasa 代数法', '几何法（GN）'))
print('    %-14s %11s %10s %11s %10s'
      % ('', '圆心误差均值', '标准差', '圆心误差均值', '标准差'))
MC_TAB = {}
for _hd in (180, 60, 40, 10):
    _ek, _eg, _rk, _rg = mc_circle(_hd)
    MC_TAB[_hd] = (_ek, _eg, _rk, _rg)
    _tag = '整圆' if _hd >= 180 else '+-%d 度' % _hd
    print('    %-14s %11.3e %10.3e %11.3e %10.3e'
          % (_tag, _ek.mean(), _ek.std(ddof=1), _eg.mean(), _eg.std(ddof=1)))
print('    %-14s %11.3e %10s %11.3e %10s'
      % ('（整圆 r 误差）', MC_TAB[180][2].mean(), '-',
         MC_TAB[180][3].mean(), '-'))
print('    %-14s %11.3e %10s %11.3e %10s'
      % ('（+-10 度 r 误差）', MC_TAB[10][2].mean(), '-',
         MC_TAB[10][3].mean(), '-'))
print('    -> 整圆上两者几乎一模一样（差 < 1%）：弧长够时，Kasa 的代数误差')
print('       相对于噪声误差可以忽略。')
print('    -> 弧越短，两个都变差（圆心几何上就不可辨识），但 Kasa 更差，')
print('       而且它的误差里【偏差】占了主导（均值 >> 单次噪声），')
print('       几何法的误差主要是随机的。')

print('  --- 小圆弧 +-10 度的一次具体对比 ---')
_x, _y = draw_arc(10, N_ARC, SIG_C)
_k = fit_circle_kasa(_x, _y)
_g = fit_circle_geom(_x, _y, (_k[0], _k[1]), _k[2])
print('    真值        cx=%.6f  cy=%.6f  r=%.6f' % (C_TRUE2[0], C_TRUE2[1], R_TRUE2))
print('    Kasa        cx=%.6f  cy=%.6f  r=%.6f   圆心误差 %.3e'
      % (_k[0], _k[1], _k[2], np.hypot(_k[0] - C_TRUE2[0], _k[1] - C_TRUE2[1])))
print('    几何法      cx=%.6f  cy=%.6f  r=%.6f   圆心误差 %.3e'
      % (_g[0], _g[1], _g[2], np.hypot(_g[0] - C_TRUE2[0], _g[1] - C_TRUE2[1])))
print('    径向残差 RMS  Kasa %.4e   几何 %.4e'
      % (np.sqrt(np.mean((np.hypot(_x - _k[0], _y - _k[1]) - _k[2]) ** 2)),
         np.sqrt(np.mean((np.hypot(_x - _g[0], _y - _g[1]) - _g[2]) ** 2))))
print('    -> 注意：几何法的径向残差比 Kasa 还小，但它的答案更好。')
print('       又一次「残差小 != 答案对」。')

print('  --- 为什么弧越短越难：几何【稀释】 ---')
print('    把圆心沿某个方向挪 delta，弧上角度 theta 处的点，')
print('    它到圆心的距离变化是 delta*cos(theta)。')
print('    theta 只在 [-a, a] 里，所以整段弧上能看到的【最大变化】只有')
print('        delta*(1 - cos a)')
print('    这就是几何稀释因子：它把圆心偏移对残差的影响压小了。')
print()
print('    %-12s %12s %14s %16s' % ('弧的半张角', '1-cos(a)', '放大倍数', '实测圆心误差'))
for _hd in (180, 60, 40, 10):
    _a = np.radians(_hd)
    _dil = 1.0 - np.cos(_a)
    _tag = '整圆' if _hd >= 180 else '+-%d 度' % _hd
    print('    %-12s %12.5f %14.2f %16.3e'
          % (_tag, _dil, 1.0 / max(_dil, 1e-12), MC_TAB[_hd][0].mean()))
print('    半张角从 40 度降到 10 度：放大倍数从 4.3 涨到 65.8（15 倍），')
print('    实测圆心误差从 %.2e 涨到 %.2e（%.0f 倍）。'
      % (MC_TAB[40][0].mean(), MC_TAB[10][0].mean(),
         MC_TAB[10][0].mean() / MC_TAB[40][0].mean()))
print('    -> 「弧越短，圆心越不可辨识」不是算法写得不好，是几何本身就这样。')
print('       所以拿圆点靶标标定时，一定要尽量把整个圆拍全，')
print('       而不是「一个圆拍到四分之三就够了」。')

print('  --- 几何法对初值有多敏感 ---')
print('    %-10s %-18s %16s %16s %8s'
      % ('弧长', '初值', '收敛到 cx', '收敛到 r', '圆心误差'))
for _hd, _tag in ((180, '整圆'), (10, '+-10 度')):
    _x, _y = draw_arc(_hd, N_ARC, SIG_C)
    for _bad in ((0.000, 0.000), (0.060, 0.050), (0.200, 0.200)):
        _g2 = fit_circle_geom(_x, _y, _bad, 0.05)
        _dd = np.hypot(_g2[0] - C_TRUE2[0], _g2[1] - C_TRUE2[1])
        print('    %-10s (%5.3f, %5.3f) %16.4f %16.4f %8.2e'
              % (_tag, _bad[0], _bad[1], _g2[0], _g2[2], _dd))
print('    -> 初值一旦让圆心跑到点集【外面】，高斯-牛顿会一步跳飞：')
print('       此时所有点到圆心的方向几乎相同，雅可比的三列接近线性相关，')
print('       法方程接近奇异，解出来的步长是天文数字。')
_x, _y = draw_arc(10, N_ARC, SIG_C)
_gfar = fit_circle_geom(_x, _y, (0.200, 0.200), 0.05)
_r_far = float(np.sqrt(np.mean((np.hypot(_x - _gfar[0], _y - _gfar[1]) - _gfar[2]) ** 2)))
_good = fit_circle_geom(_x, _y, (_k[0], _k[1]), _k[2])
_r_good = float(np.sqrt(np.mean((np.hypot(_x - _good[0], _y - _good[1]) - _good[2]) ** 2)))
print('    那个「跑飞」的圆（r = %.1f m）径向残差 RMS = %.4e，' % (_gfar[2], _r_far))
print('    而真圆附近的解（r = %.5f m）径向残差 RMS = %.4e。' % (_good[2], _r_good))
print('    两者只差 %.2f 倍 —— 在短弧上，一个半径几千米的圆和一个' % (_r_far / _r_good))
print('    半径 5 cm 的圆，残差几乎一样。这就是病态的定义。')
print('    工程做法：先用 Kasa（闭式、从不跑飞）定初值，')
print('    再用几何法精修，并且把「半径是否合理」当成一道硬检查。')
# -*- coding: utf-8 -*-
# _chA5_p3.py —— [7] 球拟合  [8] ICP 点到点  [9] ICP 点到面


print()
print('=' * 68)
print('[7] 球拟合：和圆拟合同一个故事，多一个维度')
print('=' * 68)

C_TRUE3 = np.array([0.012, -0.008, 0.035])
R_TRUE3 = 0.050
SIG_S = 0.0005
N_SPH3 = 800


def fit_sphere_kasa(P):
    """代数法：解 x^2+y^2+z^2 = 2cx*x + 2cy*y + 2cz*z + d。"""
    A = np.column_stack([2 * P[:, 0], 2 * P[:, 1], 2 * P[:, 2],
                         np.ones(len(P))])
    b = (P ** 2).sum(axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, cz, dd = sol
    r = np.sqrt(dd + cx * cx + cy * cy + cz * cz)
    return np.array([cx, cy, cz]), float(r)


def fit_sphere_geom(P, c0, r0, iters=80):
    """几何法：最小化 sum (||p_i - c|| - r)^2，高斯-牛顿。"""
    c = np.asarray(c0, float).copy()
    r = float(r0)
    for _ in range(iters):
        d = P - c
        rho = np.linalg.norm(d, axis=1)
        res = rho - r
        J = np.column_stack([-d / rho[:, None], -np.ones(len(P))])
        H = J.T @ J + 1e-12 * np.eye(4)
        step = np.linalg.solve(H, -(J.T @ res))
        c += step[:3]
        r += step[3]
        if np.linalg.norm(step) < 1e-14:
            break
    return c, float(r)


def sphere_cap(n, cos_min):
    """在单位球上取 z >= cos_min 的球冠，再缩放到 R_TRUE3。"""
    v = np.random.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    keep = v[:, 2] >= cos_min
    while keep.sum() < n:
        w = np.random.normal(size=(n, 3))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        v = np.vstack([v[keep], w])
        keep = v[:, 2] >= cos_min
    v = v[keep][:n]
    return C_TRUE3 + R_TRUE3 * v


print('  --- 三种取景：整球 / 球冠 60 度 / 球冠 30 度 ---')
print('    %-14s %14s %14s %14s %14s'
      % ('取景', '代数法圆心误差', '代数法 r 误差', '几何法圆心误差', '几何法 r 误差'))
SPH_TAB = {}
for _cosmin, _tag, _hd in ((0.0, '半球以上(90度)', 90), (0.5, '球冠 60 度', 60),
                           (0.866, '球冠 30 度', 30)):
    _nhalf = 0
    _ek, _rk, _eg, _rg = [], [], [], []
    for _ in range(60):
        _C = sphere_cap(N_SPH3, _cosmin)
        _P = _C + SIG_S * np.random.normal(size=(N_SPH3, 3))
        _ck, _rk_ = fit_sphere_kasa(_P)
        _cg, _rg_ = fit_sphere_geom(_P, _ck, _rk_)
        _ek.append(np.linalg.norm(_ck - C_TRUE3))
        _rk.append(abs(_rk_ - R_TRUE3))
        _eg.append(np.linalg.norm(_cg - C_TRUE3))
        _rg.append(abs(_rg_ - R_TRUE3))
    SPH_TAB[_hd] = (np.array(_ek), np.array(_eg))
    print('    %-14s %14.3e %14.3e %14.3e %14.3e'
          % (_tag, np.mean(_ek), np.mean(_rk), np.mean(_eg), np.mean(_rg)))
print('    -> 整球上两法几乎一致；球冠缩小到 30 度，代数法误差涨 %.0f 倍，'
      % (SPH_TAB[30][0].mean() / SPH_TAB[90][0].mean()))
print('       几何法涨 %.0f 倍 —— 又是同一个几何稀释，只是从 2D 变成 3D。'
      % (SPH_TAB[30][1].mean() / SPH_TAB[90][1].mean()))

print('  --- 球冠 30 度的一次具体对比 ---')
_C = sphere_cap(N_SPH3, 0.866)
_P = _C + SIG_S * np.random.normal(size=(N_SPH3, 3))
_ck, _rkr = fit_sphere_kasa(_P)
_cg, _rgr = fit_sphere_geom(_P, _ck, _rkr)
print('    真值      c = %s   r = %.6f' % (C_TRUE3, R_TRUE3))
print('    代数法    c = %s   r = %.6f   圆心误差 %.4e'
      % (_ck, _rkr, np.linalg.norm(_ck - C_TRUE3)))
print('    几何法    c = %s   r = %.6f   圆心误差 %.4e'
      % (_cg, _rgr, np.linalg.norm(_cg - C_TRUE3)))
print('    球冠的真实张角 = %.2f 度'
      % np.degrees(np.arccos(0.866)))
print('    -> 「球心」在球冠上是个【外推】出来的量。')
print('       标定球（sphericity / 球心位置）只拍到一小片时，')
print('       报出来的球心位置必须带一个「张角多大」的注脚。')


print()
print('=' * 68)
print('[8] ICP 点到点：闭式解 + 直接迭代')
print('=' * 68)


def skew(w):
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def wavy_surface(n, sig=0.0):
    uv = np.random.uniform(-0.10, 0.10, size=(n, 2))
    z = 0.010 * np.sin(18.0 * uv[:, 0]) * np.cos(18.0 * uv[:, 1])
    P = np.column_stack([uv[:, 0], uv[:, 1], z])
    if sig > 0:
        P = P + sig * np.random.normal(size=(n, 3))
    return P


def wavy_normal(P):
    zx = 0.010 * 18.0 * np.cos(18.0 * P[:, 0]) * np.cos(18.0 * P[:, 1])
    zy = -0.010 * 18.0 * np.sin(18.0 * P[:, 0]) * np.sin(18.0 * P[:, 1])
    n = np.column_stack([-zx, -zy, np.ones(len(P))])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def nn_idx(A, B, chunk=400):
    idx = np.empty(len(A), dtype=int)
    for s in range(0, len(A), chunk):
        d2 = ((A[s:s + chunk, None, :] - B[None, :, :]) ** 2).sum(axis=2)
        idx[s:s + chunk] = np.argmin(d2, axis=1)
    return idx


def best_fit_transform(A, B):
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(3)
    D[2, 2] = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


N_IC = 2500
SRC0 = wavy_surface(N_IC)
SRC_C = SRC0.mean(axis=0)
AXIS_IC = np.array([0.30, -0.55, 0.78])
ANG_IC = np.radians(4.0)
R_IC = rot_axis(AXIS_IC, ANG_IC)
# 先决定「绕质心转 4 度 + 平移 2/3/1 mm」这个物理动作，
# 再把它折算成一个纯粹的 (R_IC, T_IC)：p -> R_IC p + T_IC
T_CEN = np.array([0.0020, -0.0030, 0.0010])
T_IC = (SRC_C + T_CEN) - R_IC @ SRC_C
TGT = (R_IC @ SRC0.T).T + T_IC

print('  源点云：N = %d，x,y 在 +-0.1 m，z = 10 mm * sin(18x) cos(18y)'
      % N_IC)
print('  平均点间距约 %.5f m' % (0.2 / np.sqrt(N_IC)))
print('  物理动作：把点云绕质心转 %.2f 度（转轴 %s），再整体平移 %s m'
      % (np.degrees(ANG_IC), AXIS_IC, T_CEN))
print('  折算成 p -> R p + t 的形式（转轴不变，平移变了）：')
print('      R 的转角 = %.4f 度' % rot_err_deg(R_IC, np.eye(3)))
print('      等效平移 t_IC = %s m' % T_IC)


def icp_point_to_point(P0, Q, iters=40, verbose=1):
    Rc = np.eye(3)
    tc = np.zeros(3)
    hist = []
    for it in range(iters):
        Pc = (Rc @ P0.T).T + tc
        idx = nn_idx(Pc, Q)
        rms = float(np.sqrt(np.mean(((Pc - Q[idx]) ** 2).sum(axis=1))))
        hist.append((it, rot_err_deg(Rc, R_IC),
                     float(np.linalg.norm(tc - T_IC)), rms))
        R, t = best_fit_transform(Pc, Q[idx])
        Rc = R @ Rc
        tc = R @ tc + t
    return Rc, tc, hist


R_pp, t_pp, HIST_PP = icp_point_to_point(SRC0, TGT)
print('  --- 点到点 ICP 的迭代过程 ---')
print('    %4s %16s %18s %16s' % ('iter', '旋转误差(deg)', '平移误差(m)', '对应距离 RMS(m)'))
for _it, _re, _te, _rms in HIST_PP:
    if _it < 4 or _it % 5 == 0 or _it == len(HIST_PP) - 1:
        print('    %4d %16.6f %18.3e %16.6e' % (_it, _re, _te, _rms))
print('    最终：旋转误差 %.3e deg，平移误差 %.3e m'
      % (rot_err_deg(R_pp, R_IC), np.linalg.norm(t_pp - T_IC)))
ITER_PP = next(i for i, re, te, _ in HIST_PP if re < 0.01) + 1
print('    达到 0.01 度所需的轮数 = %d' % ITER_PP)

print('  --- 闭式解本身有多准（直接喂真对应） ---')
R_exact, t_exact = best_fit_transform(SRC0, TGT)
print('    旋转误差 = %.3e deg' % rot_err_deg(R_exact, R_IC))
print('    平移误差 = %.3e m' % np.linalg.norm(t_exact - T_IC))
print('    -> Kabsch / 正交 Procrustes 的闭式解是精确的；')
print('       ICP 的全部误差都来自【对应关系猜得对不对】。')

print('  --- 加 0.5 mm 噪声后 ---')
TGT_N = TGT + SIG_PC * np.random.normal(size=TGT.shape)
R_pn, t_pn, HIST_PN = icp_point_to_point(SRC0, TGT_N)
print('    最终：旋转误差 %.4f deg，平移误差 %.4e m'
      % (rot_err_deg(R_pn, R_IC), np.linalg.norm(t_pn - T_IC)))
print('    第一次迭代的对应距离 RMS = %.4e m，最后一次 = %.4e m'
      % (HIST_PN[0][3], HIST_PN[-1][3]))
print('    -> 有噪声时 ICP 不可能收敛到 0：地板高度大约是 sigma 的 %.2f 倍。'
      % (HIST_PN[-1][3] / SIG_PC))


print()
print('=' * 68)
print('[9] ICP 点到面：快，但换了一个目标函数')
print('=' * 68)


def icp_point_to_plane(P0, Q, Qn, iters=40, verbose=1):
    Rc = np.eye(3)
    tc = np.zeros(3)
    hist = []
    conds = []
    for it in range(iters):
        Pc = (Rc @ P0.T).T + tc
        idx = nn_idx(Pc, Q)
        q = Q[idx]
        n = Qn[idx]
        d = Pc - q
        # 残差 r_i = n_i . (p_i + w x p_i + dt - q_i)
        #          = (p_i x n_i) . w + n_i . dt + n_i . d
        # 推导：n.(w x p) = w.(p x n)
        A = np.hstack([np.cross(Pc, n), n])
        b = -(np.sum(n * d, axis=1))
        conds.append(float(np.linalg.cond(A.T @ A)))
        x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        w, dt = x[:3], x[3:]
        Ri = exp_so3(w)
        Rc = Ri @ Rc
        tc = Ri @ tc + dt
        Pn = (Rc @ P0.T).T + tc
        idx2 = nn_idx(Pn, Q)
        rms = float(np.sqrt(np.mean(((Pn - Q[idx2]) ** 2).sum(axis=1))))
        hist.append((it, rot_err_deg(Rc, R_IC),
                     float(np.linalg.norm(tc - T_IC)), rms))
    return Rc, tc, hist, conds


QN = wavy_normal(TGT)
R_pl, t_pl, HIST_PL, COND_PL = icp_point_to_plane(SRC0, TGT, QN)
print('  --- 点到面 ICP 的迭代过程（同一个初值、同一个目标）---')
print('    %4s %16s %18s %16s' % ('iter', '旋转误差(deg)', '平移误差(m)', '对应距离 RMS(m)'))
for _it, _re, _te, _rms in HIST_PL:
    if _it < 4 or _it % 5 == 0 or _it == len(HIST_PL) - 1:
        print('    %4d %16.6f %18.3e %16.6e' % (_it, _re, _te, _rms))
ITER_PL = next(i for i, re, te, _ in HIST_PL if re < 0.01) + 1
print('    达到 0.01 度所需的轮数 = %d' % ITER_PL)
print('    对比点到点：%d 轮 -> %d 轮，快了 %.1f 倍'
      % (ITER_PP, ITER_PL, ITER_PP / float(ITER_PL)))
print('    最终：旋转误差 %.3e deg，平移误差 %.3e m'
      % (rot_err_deg(R_pl, R_IC), np.linalg.norm(t_pl - T_IC)))
print('    每轮线性系统的条件数 cond(A^T A)：第一轮 %.3e，最后一轮 %.3e'
      % (COND_PL[0], COND_PL[-1]))
print('    -> 点到面把「6 个未知量的二次问题」变成了「6x6 线性方程组」，')
print('       每一步都用上了【法向量】这条额外信息，所以同样的初值下收敛快得多。')

print('  --- 反过来：法向量给错会怎样 ---')
QN_BAD = np.tile(np.array([0.0, 0.0, 1.0]), (len(QN), 1))
_ang_bad = float(np.degrees(np.arccos(np.clip(
    np.abs(np.sum(QN * QN_BAD, axis=1)), 0, 1))).mean())
R_pb, t_pb, HIST_PB, COND_PB = icp_point_to_plane(SRC0, TGT, QN_BAD)
print('    把法向量全部换成【视线方向】(0,0,1)：')
print('      法向量与真法向量的平均夹角 = %.2f deg' % _ang_bad)
print('      旋转误差 = %.4f deg   平移误差 = %.4e m'
      % (rot_err_deg(R_pb, R_IC), np.linalg.norm(t_pb - T_IC)))
print('      条件数 cond(A^T A)：第一轮 %.3e（正确法向量时是 %.3e）'
      % (COND_PB[0], COND_PL[0]))
ITER_PB = next((i for i, re, te, _ in HIST_PB if re < 0.01), None)
print('      达到 0.01 度所需的轮数 = %s（正确法向量是 %d 轮）'
      % ('没达到 40 轮上限' if ITER_PB is None else str(ITER_PB + 1), ITER_PL))
print('    -> 点到面的全部收益都建立在【法向量可信】上。')
print('       深度相机里最顺手的法向量（每个像素的视线方向）恰恰是最差的：')
print('       它把曲面当成球面，切向信息全丢，线性系统几乎奇异。')
# -*- coding: utf-8 -*-
# _chA5_p4.py —— [10] ICP 的失败模式  [11] 配准精度与 CRLB  [12] 断言


print()
print('=' * 68)
print('[10] ICP 的三种失败模式：大初值 / 部分重叠 / 平面退化')
print('=' * 68)


def log_so3(R):
    """把旋转矩阵取对数，得到旋转向量（轴 * 角）。"""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-12:
        return 0.5 * v
    return (th / (2.0 * np.sin(th))) * v


def icp_pp_gen(P0, Q, R_init=None, t_init=None, iters=60):
    """通用点到点 ICP。返回 (R, t, 每轮对应距离 RMS)。"""
    Rc = np.eye(3) if R_init is None else np.array(R_init, float).copy()
    tc = np.zeros(3) if t_init is None else np.array(t_init, float).copy()
    hist = []
    for it in range(iters):
        Pc = (Rc @ P0.T).T + tc
        idx = nn_idx(Pc, Q)
        rms = float(np.sqrt(np.mean(((Pc - Q[idx]) ** 2).sum(axis=1))))
        hist.append(rms)
        if rms < 1e-14:
            break
        R, t = best_fit_transform(Pc, Q[idx])
        Rc = R @ Rc
        tc = R @ tc + t
    return Rc, tc, hist


def icp_pp_trim(P0, Q, keep, R_init=None, t_init=None, iters=60):
    """带外点剔除（trimmed）的点到点 ICP：每轮只留最近的 keep 比例做拟合。"""
    Rc = np.eye(3) if R_init is None else np.array(R_init, float).copy()
    tc = np.zeros(3) if t_init is None else np.array(t_init, float).copy()
    hist = []
    for it in range(iters):
        Pc = (Rc @ P0.T).T + tc
        idx = nn_idx(Pc, Q)
        dd = np.linalg.norm(Pc - Q[idx], axis=1)
        k = max(3, int(round(keep * len(dd))))
        sel = np.argsort(dd)[:k]
        hist.append(float(np.sqrt(np.mean(dd ** 2))))
        if hist[-1] < 1e-14:
            break
        R, t = best_fit_transform(Pc[sel], Q[idx][sel])
        Rc = R @ Rc
        tc = R @ tc + t
    return Rc, tc, hist


def icp_p2pl_gen(P0, Q, Qn, R_init=None, t_init=None, iters=60):
    """通用点到面 ICP。返回 (R, t, 每轮对应距离 RMS, 每轮 cond(A^T A))。"""
    Rc = np.eye(3) if R_init is None else np.array(R_init, float).copy()
    tc = np.zeros(3) if t_init is None else np.array(t_init, float).copy()
    hist, conds = [], []
    for it in range(iters):
        Pc = (Rc @ P0.T).T + tc
        idx = nn_idx(Pc, Q)
        q, n = Q[idx], Qn[idx]
        d = Pc - q
        A = np.hstack([np.cross(Pc, n), n])
        b = -np.sum(n * d, axis=1)
        conds.append(float(np.linalg.cond(A.T @ A)))
        x, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        Ri = exp_so3(x[:3])
        Rc = Ri @ Rc
        tc = Ri @ tc + x[3:]
        Pn = (Rc @ P0.T).T + tc
        idx2 = nn_idx(Pn, Q)
        hist.append(float(np.sqrt(np.mean(((Pn - Q[idx2]) ** 2).sum(axis=1)))))
    return Rc, tc, hist, conds


print('  --- (a) 初值太大：ICP 只保证收敛到【离初值最近的那个】局部极小 ---')
N_A = 1500
SRC_A = wavy_surface(N_A)
CA = SRC_A.mean(axis=0)
AXIS_A = np.array([0.30, -0.55, 0.78])
ANG_A = np.radians(25.0)
RA = rot_axis(AXIS_A, ANG_A)
TA = (CA + np.array([0.0020, -0.0030, 0.0010])) - RA @ CA
TGT_A = (RA @ SRC_A.T).T + TA
print('    场景：同一片波纹面，真值转角 25.00 度（转轴固定）')
print('    方法：改变【初值】，看点到点 ICP 最后停在哪')
print('    %10s %16s %16s %14s' % ('初值(deg)', '末态旋转误差', '末态平移误差(m)', '末态对应RMS'))
BASIN = []
for _a0 in (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 60.0, 90.0, 180.0):
    _Ri = rot_axis(AXIS_A, np.radians(_a0))
    _Rf, _tf, _hf = icp_pp_gen(SRC_A, TGT_A, _Ri, np.zeros(3), iters=50)
    _er = rot_err_deg(_Rf, RA)
    _et = float(np.linalg.norm(_tf - TA))
    BASIN.append((_a0, _er, _et, _hf[-1]))
    print('    %10.1f %16.6f %16.3e %14.3e' % (_a0, _er, _et, _hf[-1]))
BASIN_OK = [b for b in BASIN if b[1] < 0.01]
BASIN_BAD = [b for b in BASIN if b[1] >= 0.01]
print('    -> 先看一个反直觉的地方：0 度初值【失败】了（停在 %.3f 度外），'
      % [b for b in BASIN if b[0] == 0.0][0][1])
print('       5 度初值也只到 %.3f 度；反而 10 度到 40 度全都跑到了真值上。'
      % [b for b in BASIN if b[0] == 5.0][0][1])
print('       原因是起手第一步的对应关系：0 度时最近邻配得最整齐，')
print('       反而整体滑向一个「看起来也挺好」的姿态，之后就出不来；')
print('       稍微错开一点，最近邻反而先配对了大部分点。')
print('    -> 按「末态旋转误差 < 0.01 度」算成功：%d 个成功，%d 个失败。'
      % (len(BASIN_OK), len(BASIN_BAD)))
print('       成功的那些，初值误差最大到 %.1f 度；'
      % max(b[0] for b in BASIN_OK if b[0] > 0.0))
print('       失败的里面最差的一个停在旋转误差 %.3f 度、'
      % max(b[1] for b in BASIN_BAD))
print('       平移误差 %.3e m 上 —— 它「收敛」了，只是收敛到了别处。'
      % max(b[2] for b in BASIN_BAD))
print('    -> 关键教训有两条：')
print('       ① ICP 的「收敛」只保证【不再动】，不保证【停在真值】；')
print('       ② 收敛盆的形状很怪，不是一个「初值误差 < X 度」就能概括的。')
print('       所以工程上必须先用粗配准（RANSAC + 特征 / 主方向对齐 /')
print('       里程计）把初值压到 10 度量级，再多起点跑几遍取最好。')

print('  --- (b) 部分重叠：source 里有 40% 的点在 target 中【根本没有对应】---')
N_B = 2000
SRC_B = wavy_surface(N_B)
CB = SRC_B.mean(axis=0)
AXIS_B = np.array([0.20, -0.30, 0.93])
ANG_B = np.radians(3.0)
RB = rot_axis(AXIS_B, ANG_B)
TB = (CB + np.array([0.0020, -0.0020, 0.0015])) - RB @ CB
TGT_B_FULL = (RB @ SRC_B.T).T + TB
KEEP_MASK = SRC_B[:, 0] < np.percentile(SRC_B[:, 0], 60.0)
TGT_B = TGT_B_FULL[KEEP_MASK]
W_OVL = len(TGT_B) / float(N_B)
print('    重叠率 = %.4f（target 里只有 %d 个点，source 有 %d 个）'
      % (W_OVL, len(TGT_B), N_B))
_Rbf, _tbf, _hbf = icp_pp_gen(SRC_B, TGT_B, iters=60)
_Rbt, _tbt, _hbt = icp_pp_trim(SRC_B, TGT_B, W_OVL, iters=60)
print('    %-28s %16s %18s' % ('做法', '末态旋转误差(deg)', '末态平移误差(m)'))
print('    %-28s %16.6f %18.3e'
      % ('普通 ICP（所有点都参与）', rot_err_deg(_Rbf, RB),
         float(np.linalg.norm(_tbf - TB))))
print('    %-28s %16.6f %18.3e'
      % ('Trimmed ICP（每轮剔掉差的 40%）', rot_err_deg(_Rbt, RB),
         float(np.linalg.norm(_tbt - TB))))
print('    -> 普通 ICP 停在旋转 %.3f 度、平移 %.2f mm 外；'
      % (rot_err_deg(_Rbf, RB), 1e3 * float(np.linalg.norm(_tbf - TB))))
print('       Trimmed ICP 直接到位（%.2e 度 / %.2e m）。'
      % (rot_err_deg(_Rbt, RB), float(np.linalg.norm(_tbt - TB))))
print('    -> 那 40% 没有对应的点，每一个都会硬找一个「最近点」当对应，')
print('       把估计往错误方向拉。它们不是噪声，是【结构性错误对应】。')
print('       工程做法：按重叠率剔尾（trimmed）、或按距离阈值剔（reject）、')
print('       或用鲁棒核（Huber / Tukey）把大残差的权重压下去。')

print('  --- (c) 纯平面：点到面有 3 个自由度根本【看不见】---')
N_FLT = 1500
_uvf = np.random.uniform(-0.15, 0.15, size=(N_FLT, 2))
FLT = np.column_stack([_uvf[:, 0], _uvf[:, 1], np.full(N_FLT, 0.02)])
FLT = FLT + SIG_PC * np.random.normal(size=(N_FLT, 3))
CF = FLT.mean(axis=0)
AXIS_F = np.array([0.0, 0.0, 1.0])
ANG_F = np.radians(2.0)
RF = rot_axis(AXIS_F, ANG_F)
T_CEN_F = np.array([0.0030, -0.0020, 0.0010])
TF = (CF + T_CEN_F) - RF @ CF
TGT_F = (RF @ FLT.T).T + TF
QN_F = np.tile(np.array([0.0, 0.0, 1.0]), (N_FLT, 1))
A_F = np.hstack([np.cross(FLT, QN_F), QN_F])
EV_F = np.linalg.eigvalsh(A_F.T @ A_F)
print('    场景：一片 z = 20 mm 的平板上加了 0.5 mm 噪声')
print('    真值：绕 z 轴转 2.00 度，再平移 [ 0.003 -0.002  0.001] m')
print('    期望上的法向量全部取 (0,0,1)（深度相机最顺手的那个）')
print('    A^T A 的 6 个特征值（升序）：')
print('      %s' % np.array2string(EV_F, precision=3))
print('      cond(A^T A) = %.3e（前三个特征值是【精确的 0】）'
      % np.linalg.cond(A_F.T @ A_F))
print('    -> 三个零特征值对应的方向是：')
print('       绕 z 轴转 w_z、面内平移 dt_x 和 dt_y ——')
print('       因为残差只看得见 n·(...)，而 n 恒等于 z 轴。')
_Rfp, _tfp, _hfp, _cfp = icp_p2pl_gen(FLT, TGT_F, QN_F, iters=60)
_Rff, _tff, _hff = icp_pp_gen(FLT, TGT_F, iters=60)
_w_err = log_so3(_Rfp.T @ RF)
_t_err = _tfp - TF
print('    %-24s %16s %18s %14s'
      % ('方法', '末态旋转误差(deg)', '末态平移误差(m)', '末态对应RMS'))
print('    %-24s %16.6f %18.3e %14.3e'
      % ('点到面（法向量=视线）', rot_err_deg(_Rfp, RF),
         float(np.linalg.norm(_t_err)), _hfp[-1]))
print('    %-24s %16.6f %18.3e %14.3e'
      % ('点到点', rot_err_deg(_Rff, RF),
         float(np.linalg.norm(_tff - TF)), _hff[-1]))
_Pc_f = (_Rfp @ FLT.T).T + _tfp
_idx_f = nn_idx(_Pc_f, TGT_F)
_resn = float(np.sqrt(np.mean(
    np.sum(QN_F[_idx_f] * (_Pc_f - TGT_F[_idx_f]), axis=1) ** 2)))
_resd = float(np.sqrt(np.mean(
    np.sum((_Pc_f - TGT_F[_idx_f]) ** 2, axis=1))))
print('    点到面的目标函数 vs 几何误差（这是本节最关键的两行）：')
print('      末态【法向残差 RMS】 = %.3e m  <- 目标函数压到了噪声地板' % _resn)
print('      末态【点对点距离 RMS】= %.3e m  <- 几何上还差 3.6 mm' % _resd)
print('      噪声 sigma = %.3e m：法向残差正好是 %.2f sigma（已经到底了），'
      % (SIG_PC, _resn / SIG_PC))
print('      而几何距离是 %.2f sigma —— 同一组解，一个说「完美」，'
      % (_resd / SIG_PC))
print('      一个说「还差 3.6 毫米」。差别的全部来源就是那 3 个零特征值。')
print('    点到面末态按自由度拆开：')
print('      绕 z 轴的旋转误差 = %.6f 度（真值 %.6f 度，一点没动）'
      % (np.degrees(abs(_w_err[2])), np.degrees(ANG_F)))
print('      绕 x/y 的旋转误差 = %.3e / %.3e 度'
      % (np.degrees(abs(_w_err[0])), np.degrees(abs(_w_err[1]))))
print('      面内平移误差 = %.4e m，法向平移误差 = %.4e m'
      % (float(np.hypot(_t_err[0], _t_err[1])), abs(_t_err[2])))
print('    -> 残差降到 0 【不等于】位姿对了 —— 残差只在一个子空间里归零，')
print('       另外三个方向它压根没看。这类问题叫【可辨识性缺失】,')
print('       不是算法不好，是场景里没有信息：')
print('       点到面把每个点的【切向】信息全扔了，只留法向；')
print('       平面上法向恒定，(w_z, dt_x, dt_y) 就再也没有任何约束。')
print('       对照：点到点刚才反而做对了（靠每个点的噪声指纹在面内可区分），')
print('       但点到点在 (b) 里又栽在错误对应上 —— 这就是没有免费的午餐。')
print('       工程对策：加特征物 / 用边缘和纹理 / 把不可辨识方向固定住，')
print('       并且在报告里写明「这几个自由度不是从这片点云来的」。')

print()
print('=' * 68)
print('[11] 配准精度：误差 ~ 1/sqrt(N)，再用 A4 的 CRLB 对上')
print('=' * 68)


def reg_cloud(n, rs):
    uv = rs.uniform(-0.12, 0.12, size=(n, 2))
    z = 0.008 * np.sin(15.0 * uv[:, 0]) * np.cos(15.0 * uv[:, 1])
    return np.column_stack([uv[:, 0], uv[:, 1], z])


def crlb_rt(P, sig):
    """A4 的 Cov = sig^2 (J^T J)^-1，这里 J 是点对点配准的雅可比。"""
    n = len(P)
    J = np.zeros((3 * n, 6))
    px, py, pz = P[:, 0], P[:, 1], P[:, 2]
    J[0::3, 1] = pz
    J[0::3, 2] = -py
    J[1::3, 0] = -pz
    J[1::3, 2] = px
    J[2::3, 0] = py
    J[2::3, 1] = -px
    J[:, 3:] = np.tile(np.eye(3), (n, 1))
    C = sig ** 2 * np.linalg.inv(J.T @ J)
    return (float(np.degrees(np.sqrt(np.trace(C[:3, :3])))),
            float(np.sqrt(np.trace(C[3:, 3:]))),
            C)


SIG_REG = 0.0005
AXIS_R = np.array([0.25, -0.42, 0.87])
ANG_R = np.radians(1.5)
R_R = rot_axis(AXIS_R, ANG_R)
T_CEN_R = np.array([0.0015, 0.0025, -0.0010])
N_MC_REG = 400
rs_reg = np.random.RandomState(20261243)

print('  模型：目标点云 = R * 源点云 + t + 噪声，源点云当成【完全已知】')
print('  噪声标准差 sigma = %.4f m；每个 N 跑 %d 次蒙特卡洛' % (SIG_REG, N_MC_REG))
print('  %8s %20s %14s %20s %14s'
      % ('N', '实测 RMS 旋转(deg)', '预测(deg)', '实测 RMS 平移(m)', '预测(m)'))
REG_TAB = {}
for _n in (300, 1200, 4800):
    _P0 = reg_cloud(_n, rs_reg)
    _c0 = _P0.mean(axis=0)
    _tt = (_c0 + T_CEN_R) - R_R @ _c0
    _Q0 = (R_R @ _P0.T).T + _tt
    _e_r, _e_t = [], []
    for _ in range(N_MC_REG):
        _Q = _Q0 + SIG_REG * rs_reg.normal(size=_Q0.shape)
        _Re, _te = best_fit_transform(_P0, _Q)
        _e_r.append(rot_err_deg(_Re, R_R))
        _e_t.append(np.linalg.norm(_te - _tt))
    _rr = float(np.sqrt(np.mean(np.square(_e_r))))
    _tt_rms = float(np.sqrt(np.mean(np.square(_e_t))))
    _pr, _pt, _C = crlb_rt(_P0, SIG_REG)
    REG_TAB[_n] = (_rr, _tt_rms, _pr, _pt)
    print('  %8d %20.6f %14.6f %20.4e %14.4e'
          % (_n, _rr, _pr, _tt_rms, _pt))
_R300, _R4800 = REG_TAB[300], REG_TAB[4800]
print('    N 从 300 涨到 4800（16 倍）：')
print('      旋转误差 %.6f -> %.6f 度，降了 %.2f 倍（1/sqrt(16) = 4.00）'
      % (_R300[0], _R4800[0], _R300[0] / _R4800[0]))
print('      平移误差 %.4e -> %.4e m，降了 %.2f 倍'
      % (_R300[1], _R4800[1], _R300[1] / _R4800[1]))
print('    实测 / A4 的 CRLB 预测：')
for _n in (300, 1200, 4800):
    _r = REG_TAB[_n]
    print('      N = %5d  旋转 %.3f 倍   平移 %.3f 倍'
          % (_n, _r[0] / _r[2], _r[1] / _r[3]))
print('    -> 点越多越准，但代价是 sqrt：精度想翻一倍，点数要翻四倍。')
print('       这是 A4 那条 CRLB 曲线的最直接后果，配准和标定完全一样。')

print('  --- 如果两边都带噪声呢 ---')
_e_r2, _e_t2 = [], []
_P0 = reg_cloud(1200, rs_reg)
_c0 = _P0.mean(axis=0)
_tt = (_c0 + T_CEN_R) - R_R @ _c0
_Q0 = (R_R @ _P0.T).T + _tt
for _ in range(N_MC_REG):
    _Pp = _P0 + SIG_REG * rs_reg.normal(size=_P0.shape)
    _Q = _Q0 + SIG_REG * rs_reg.normal(size=_Q0.shape)
    _Re, _te = best_fit_transform(_Pp, _Q)
    _e_r2.append(rot_err_deg(_Re, R_R))
    _e_t2.append(np.linalg.norm(_te - _tt))
_r2 = float(np.sqrt(np.mean(np.square(_e_r2))))
_t2 = float(np.sqrt(np.mean(np.square(_e_t2))))
_pr, _pt, _C = crlb_rt(_P0, SIG_REG)
print('    N = 1200，两边各加 sigma：旋转 RMS %.6f 度，平移 RMS %.4e m'
      % (_r2, _t2))
print('    单边加噪时是 %.6f 度 / %.4e m' % (REG_TAB[1200][0], REG_TAB[1200][1]))
print('    方差比：旋转 %.3f 倍，平移 %.3f 倍（理论 = 2.000）'
      % ((_r2 / REG_TAB[1200][0]) ** 2, (_t2 / REG_TAB[1200][1]) ** 2))
print('    -> 两个点云各带一份独立噪声，等效于把方差乘 2。')
print('       工程上「两个点云都是测出来的」是常态，预算别只算一份。')


print()
print('=' * 68)
print('[12] 把本章所有结论用 assert 钉一遍')
print('=' * 68)

rs = np.random.RandomState(20261243)
NA = [0]


def chk(name, cond):
    NA[0] += 1
    assert cond, '断言失败：[%d] %s' % (NA[0], name)
    print('    [%2d] OK  %s' % (NA[0], name))


# --- 点云与 KD-tree ---
_P = rs.normal(size=(2000, 3))
_P = 0.1 * _P / np.linalg.norm(_P, axis=1, keepdims=True)
_Pn = _P + SIG_PC * rs.normal(size=_P.shape)
chk('球面点云：点到真值 RMS 约等于 sqrt(3) * sigma（0.9~1.1 倍）',
    0.9 < np.sqrt(np.mean(np.sum((_Pn - _P) ** 2, axis=1)))
    / (np.sqrt(3.0) * SIG_PC) < 1.1)
_uv = rs.uniform(-0.2, 0.2, size=(1500, 2))
_Pl_true = np.column_stack([_uv[:, 0], _uv[:, 1],
                            0.03 + 0.02 * _uv[:, 0] + 0.01 * _uv[:, 1]])
_Pl = _Pl_true + SIG_PC * rs.normal(size=_Pl_true.shape)
chk('平面点云：点到真值 RMS 同样约等于 sqrt(3) * sigma',
    0.9 < np.sqrt(np.mean(np.sum((_Pl - _Pl_true) ** 2, axis=1)))
    / (np.sqrt(3.0) * SIG_PC) < 1.1)
_tc = rs.uniform(-0.3, 0.3, size=(20000, 3))
_t2 = KDTree(_tc, leaf=24)
chk('KD-tree 叶容量 24、N = 20000 时节点总数 = 2047 = 2^11 - 1',
    len(_t2.nodes) == 2047)
chk('KD-tree 最大深度 = 11', _t2.depth() == 11)
_qs = _tc[rs.choice(len(_tc), 60, replace=False)]
_okall = True
for _q in _qs:
    _ii, _dd = _t2.query(_q, k=8)
    _dd_bf = np.sort(np.sqrt(np.sum((_tc - _q) ** 2, axis=1)))[:8]
    if not np.allclose(np.sort(_dd), _dd_bf, atol=1e-12):
        _okall = False
chk('KD-tree 的 8 近邻与暴力搜索逐个一致', _okall)
_t2.n_dist = 0
for _q in _qs:
    _t2.query(_q, k=8)
chk('KD-tree 平均每问只算不到 N/100 个点',
    _t2.n_dist / float(len(_qs)) < 20000 / 100.0)
chk('叶容量越大，树的节点总数越少',
    len(KDTree(_tc, leaf=8).nodes) > len(KDTree(_tc, leaf=256).nodes))
chk('叶容量越大，树越浅',
    KDTree(_tc, leaf=8).depth() >= KDTree(_tc, leaf=256).depth())

# --- 法向量估计 ---
def _nb_normal(P, tree_, q, k):
    idx, _ = tree_.query(q, k=k)
    Q = P[idx]
    Q = Q - Q.mean(axis=0)
    w, V = np.linalg.eigh(Q.T @ Q / len(Q))
    return V[:, 0], w


_pt = KDTree(_Pl, leaf=16)
_nt = PLN_N_TRUE
_ang_p = []
for _q in _Pl[rs.choice(len(_Pl), 200, replace=False)]:
    _n, _w = _nb_normal(_Pl, _pt, _q, 20)
    _ang_p.append(np.degrees(np.arccos(np.clip(abs(_n @ _nt), 0, 1))))
_ang_p = np.array(_ang_p)
chk('平面点云：k = 20 邻域的法向量中位角误差 < 1.5 度',
    np.median(_ang_p) < 1.5)
_nb_of_p = 0.0
for _q in _Pl[rs.choice(len(_Pl), 60, replace=False)]:
    _n, _w = _nb_normal(_Pl, _pt, _q, 20)
    _nb_of_p += _w[0]
_nb_of_p /= 60.0
chk('平面邻域协方差的最小特征值约等于 sigma 的平方（0.4~2.5 倍）',
    0.4 < _nb_of_p / SIG_PC ** 2 < 2.5)
_Ps = 0.1 * rs.normal(size=(2000, 3))
_Ps = 0.1 * _Ps / np.linalg.norm(_Ps, axis=1, keepdims=True)
_Psn = _Ps + SIG_PC * rs.normal(size=_Ps.shape)
_st = KDTree(_Psn, leaf=16)
_ang_s = []
_thk_s = 0.0
for _q in _Psn[rs.choice(len(_Psn), 200, replace=False)]:
    _n, _w = _nb_normal(_Psn, _st, _q, 20)
    _ang_s.append(np.degrees(np.arccos(np.clip(abs(_n @ (_q / np.linalg.norm(_q))),
                                              0, 1))))
    _thk_s += np.sqrt(_w[0])
_ang_s = np.array(_ang_s)
_thk_s /= 200.0
chk('球面点云的法向量角误差明显大于平面（曲面被当成局部平面）',
    np.median(_ang_s) > np.median(_ang_p))
chk('球面的法向厚度大于平面的法向厚度', _thk_s > _nb_of_p ** 0.5)
_curv_p = 0.0
for _q in _Pl[rs.choice(len(_Pl), 60, replace=False)]:
    _n, _w = _nb_normal(_Pl, _pt, _q, 20)
    _curv_p += _w[0] / _w.sum()
_curv_p /= 60.0
_curv_s = 0.0
for _q in _Psn[rs.choice(len(_Psn), 60, replace=False)]:
    _n, _w = _nb_normal(_Psn, _st, _q, 20)
    _curv_s += _w[0] / _w.sum()
_curv_s /= 60.0
chk('曲率指标：球面 > 平面，且差 2 倍以上', _curv_s > 2.0 * _curv_p)

# --- 平面拟合 TLS vs OLS ---
def _tls(P):
    c = P.mean(axis=0)
    w, V = np.linalg.eigh((P - c).T @ (P - c) / len(P))
    n = V[:, 0]
    return n / np.linalg.norm(n), -float(n @ c)


def _ols(P):
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    sol, _, _, _ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    n = np.array([-sol[0], -sol[1], 1.0])
    d = -sol[2]
    n = n / np.linalg.norm(n)
    return n, d / np.linalg.norm([-sol[0], -sol[1], 1.0])


def _ang2(n1, n2):
    return float(np.degrees(np.arccos(np.clip(abs(n1 @ n2), 0, 1))))


_uv = rs.uniform(-0.2, 0.2, size=(1500, 2))
_flat = np.column_stack([_uv[:, 0], _uv[:, 1], 0.03 + 0.02 * _uv[:, 0] + 0.01 * _uv[:, 1]])
_flat = _flat + SIG_PC * rs.normal(size=_flat.shape)
_n_tls, _d_tls = _tls(_flat)
_n_ols, _d_ols = _ols(_flat)
chk('水平面上 TLS 和 OLS 的法向量几乎一样',
    _ang2(_n_tls, _n_ols) < 0.05)
chk('水平面上两者的角误差都小于 0.1 度',
    max(_ang2(_n_tls, PLN_N_TRUE), _ang2(_n_ols, PLN_N_TRUE)) < 0.1)
_rv = rot_x(np.pi / 2.0)
_vflat = _flat @ _rv.T
_nv_tls, _ = _tls(_vflat)
_nv_ols, _ = _ols(_vflat)
chk('把平面绕 x 精确转 90 度后，TLS 依然准（角误差 < 0.1 度）',
    _ang2(_nv_tls, _rv @ PLN_N_TRUE) < 0.1)
chk('同一个平面上 OLS 的角误差至少是 TLS 的 10 倍',
    _ang2(_nv_ols, _rv @ PLN_N_TRUE) > 10.0 * _ang2(_nv_tls, _rv @ PLN_N_TRUE))
chk('竖直面上 OLS 的 z 残差远大于噪声 sigma',
    np.sqrt(np.mean((_vflat[:, 2] - (
        -_nv_ols[0] / _nv_ols[2] * _vflat[:, 0]
        - _nv_ols[1] / _nv_ols[2] * _vflat[:, 1])) ** 2)) > 10.0 * SIG_PC)
chk('TLS 的垂直距离 RMS 和 sigma 同量级',
    0.5 < np.sqrt(np.mean(((_vflat - _vflat.mean(axis=0)) @ _nv_tls) ** 2))
    / SIG_PC < 2.0)

# --- RANSAC ---
def _ransac_plane(P, tau, s=3, iters=300, rs_=None):
    best_in, best_n = -1, None
    for _ in range(iters):
        idx = rs_.choice(len(P), s, replace=False)
        p0, p1, p2 = P[idx]
        n = np.cross(p1 - p0, p2 - p0)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        d = -float(n @ p0)
        nin = int(np.sum(np.abs(P @ n + d) < tau))
        if nin > best_in:
            best_in, best_n = nin, (n, d)
    return best_n[0], best_n[1], best_in, idx


_W = 0.60
_N_TH = np.log(1 - 0.99) / np.log(1 - _W ** 3)
chk('RANSAC 采样次数公式：w = 0.6、s = 3、P = 0.99 时给 18.92 -> 19 次',
    18.9 < _N_TH < 19.0)
chk('内点率越高，所需采样次数越少',
    np.log(1 - 0.99) / np.log(1 - 0.90 ** 3)
    < np.log(1 - 0.99) / np.log(1 - 0.50 ** 3))
_xy = rs.uniform(-0.2, 0.2, size=(900, 2))
_Pin = np.column_stack([_xy[:, 0], _xy[:, 1], 0.03 + 0.02 * _xy[:, 0] + 0.01 * _xy[:, 1]])
_Pin = _Pin + SIG_PC * rs.normal(size=_Pin.shape)
_Pout = rs.uniform(-0.3, 0.3, size=(600, 3))
_SC = np.vstack([_Pin, _Pout])
_nr, _dr, _nin, _ = _ransac_plane(_SC, 3.0 * SIG_PC, rs_=rs)
chk('RANSAC 找到的内点数不少于真实内点数（900）', _nin >= 900)
chk('RANSAC 的法向量误差小于 1 度', _ang2(_nr, PLN_N_TRUE) < 1.0)
_ntls_all, _dtls_all = _tls(_SC)
chk('不做 RANSAC、直接对全点做 TLS，法向量被离群点带偏（误差 > 3 度）',
    _ang2(_ntls_all, PLN_N_TRUE) > 3.0)
chk('RANSAC 的法向量明显优于全点 TLS',
    _ang2(_nr, PLN_N_TRUE) < 0.2 * _ang2(_ntls_all, PLN_N_TRUE))
_dg = []
for _ in range(200):
    _p0 = np.array([0.0, 0.0, 0.0]) + 1e-4 * rs.normal(size=3)
    _p1 = np.array([0.2, 0.0, 0.0]) + 1e-4 * rs.normal(size=3)
    _p2 = np.array([0.1, 0.0, 0.0]) + 1e-4 * rs.normal(size=3)
    _nrm = np.cross(_p1 - _p0, _p2 - _p0)
    if np.linalg.norm(_nrm) > 1e-9:
        _nrm = _nrm / np.linalg.norm(_nrm)
        _dg.append(_ang2(_nrm, np.array([0.0, 0.0, 1.0])))
chk('三点几乎共线时，叉积给出的法向量彻底跑飞（中位误差 > 30 度）',
    float(np.median(_dg)) > 30.0)

# --- 圆拟合 ---
def _mk_circle(half_deg, n, sig, rs_):
    th = rs_.uniform(-np.radians(half_deg), np.radians(half_deg), n) + 0.5
    return np.column_stack([0.020 + 0.050 * np.cos(th), -0.030 + 0.050 * np.sin(th)]) \
        + sig * rs_.normal(size=(n, 2))


_full = _mk_circle(180.0, 200, 0.0003, rs)
_arc10 = _mk_circle(10.0, 200, 0.0003, rs)
_k_full = fit_circle_kasa(_full[:, 0], _full[:, 1])
_g_full = fit_circle_geom(_full[:, 0], _full[:, 1], (_k_full[0], _k_full[1]), _k_full[2])
_k10 = fit_circle_kasa(_arc10[:, 0], _arc10[:, 1])
_g10 = fit_circle_geom(_arc10[:, 0], _arc10[:, 1], (_k10[0], _k10[1]), _k10[2])
_e_kfull = float(np.hypot(_k_full[0] - 0.020, _k_full[1] + 0.030))
_e_gfull = float(np.hypot(_g_full[0] - 0.020, _g_full[1] + 0.030))
_e_k10 = float(np.hypot(_k10[0] - 0.020, _k10[1] + 0.030))
_e_g10 = float(np.hypot(_g10[0] - 0.020, _g10[1] + 0.030))
chk('整圆上 Kasa 和几何法的圆心误差同量级（比值在 0.3~3 之间）',
    0.3 < _e_kfull / max(_e_gfull, 1e-18) < 3.0)
chk('±10 度弧上两个方法的圆心误差都远大于整圆（至少 20 倍）',
    min(_e_k10, _e_g10) > 20.0 * max(_e_kfull, _e_gfull))
chk('±10 度弧上几何法优于代数法', _e_g10 < _e_k10)
_gg = fit_circle_geom(_arc10[:, 0], _arc10[:, 1], (0.20, 0.20), 0.05)
chk('几何法给一个很远的初值会跑飞（r 误差 > 0.5 m）',
    abs(_gg[2] - 0.050) > 0.5)
_r_far = float(np.sqrt(np.mean(
    (np.hypot(_arc10[:, 0] - _gg[0], _arc10[:, 1] - _gg[1]) - _gg[2]) ** 2)))
_r_good = float(np.sqrt(np.mean(
    (np.hypot(_arc10[:, 0] - _g10[0], _arc10[:, 1] - _g10[1]) - _g10[2]) ** 2)))
chk('跑飞的圆半径离谱，但它的径向残差并不大（残差小 != 答案对）',
    _r_far < 10.0 * _r_good)

# --- 球拟合 ---
def _cap(n, cos_min, rs_):
    v = rs_.normal(size=(n, 3))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    keep = v[:, 2] >= cos_min
    while keep.sum() < n:
        w = rs_.normal(size=(n, 3))
        w = w / np.linalg.norm(w, axis=1, keepdims=True)
        v = np.vstack([v[keep], w])
        keep = v[:, 2] >= cos_min
    return C_TRUE3 + R_TRUE3 * v[keep][:n]


_c30 = _cap(800, 0.866, rs)
_c90 = _cap(800, 0.0, rs)
_p30 = _c30 + 0.0005 * rs.normal(size=(800, 3))
_p90 = _c90 + 0.0005 * rs.normal(size=(800, 3))
_k30, _r30 = fit_sphere_kasa(_p30)
_k90, _r90 = fit_sphere_kasa(_p90)
_g30, _gr30 = fit_sphere_geom(_p30, _k30, _r30)
_g90, _gr90 = fit_sphere_geom(_p90, _k90, _r90)
_e30k = float(np.linalg.norm(_k30 - C_TRUE3))
_e30g = float(np.linalg.norm(_g30 - C_TRUE3))
_e90k = float(np.linalg.norm(_k90 - C_TRUE3))
_e90g = float(np.linalg.norm(_g90 - C_TRUE3))
chk('球冠 30 度上代数法明显差于几何法', _e30k > _e30g)
chk('整半球上两法差不多（比值在 0.3~3 之间）',
    0.3 < _e90k / max(_e90g, 1e-18) < 3.0)
chk('球冠从 90 度缩到 30 度，代数法误差至少涨 5 倍',
    _e30k > 5.0 * _e90k)
chk('球冠从 90 度缩到 30 度，几何法误差也涨了', _e30g > _e90g)

# --- ICP ---
chk('点到点 ICP 从 0 初值出发能收敛到 4 度真值（误差 < 0.01 度）',
    rot_err_deg(R_pp, R_IC) < 0.01)
chk('点到点 ICP 的平移误差收敛到 1e-6 m 以下',
    float(np.linalg.norm(t_pp - T_IC)) < 1e-6)
chk('闭式解（喂真对应）比 ICP 还准（旋转误差 < 1e-3 度）',
    rot_err_deg(R_exact, R_IC) < 1e-3)
chk('点到面 ICP 达到 0.01 度所需的轮数少于点到点',
    ITER_PL < ITER_PP)
chk('点到面在正确法向量下确实收敛到真值',
    rot_err_deg(R_pl, R_IC) < 1e-3)
chk('法向量换成视线方向后，条件数比正确法向量时大很多',
    COND_PB[0] > 100.0 * COND_PL[0])
chk('法向量换成视线方向后，ICP 停在明显错的位姿上（旋转误差 > 1 度）',
    rot_err_deg(R_pb, R_IC) > 1.0)
chk('有噪声时点到点 ICP 的地板高度超过 sigma',
    HIST_PN[-1][3] > SIG_PC)
chk('大初值（60 度）会让点到点 ICP 掉进局部极小（旋转误差 > 1 度）',
    [b for b in BASIN if b[0] == 60.0][0][1] > 1.0)
chk('小初值（10 度）能收敛到真值',
    [b for b in BASIN if b[0] == 10.0][0][1] < 0.01)
chk('部分重叠时 Trimmed ICP 优于普通 ICP',
    rot_err_deg(_Rbt, RB) < rot_err_deg(_Rbf, RB))
chk('纯平面场景下点到面的 A^T A 有 3 个（近）零特征值',
    float(np.sum(np.abs(EV_F) < 1e-6 * EV_F[-1])) == 3)
chk('纯平面场景下点到面的条件数为 inf（线性系统奇异）',
    not np.isfinite(np.linalg.cond(A_F.T @ A_F)))
chk('纯平面场景下点到面把【法向残差】压到噪声地板（1.5 sigma 以内）',
    _resn < 1.5 * SIG_PC)
chk('同一个解上，【点对点距离】仍远大于噪声（几何上根本没对齐）',
    _resd > 3.0 * SIG_PC)
chk('纯平面场景下点到面没恢复位姿（旋转误差 > 1 度）',
    rot_err_deg(_Rfp, RF) > 1.0)
chk('纯平面场景下「绕 z 的旋转」一点都没被修正',
    np.degrees(abs(log_so3(_Rfp.T @ RF)[2])) > 1.5)

# --- 精度 ---
chk('配准误差随点数下降：N 涨 16 倍，旋转误差降 3 倍以上',
    REG_TAB[300][0] / REG_TAB[4800][0] > 3.0)
chk('配准误差随点数下降：N 涨 16 倍，平移误差降 3 倍以上',
    REG_TAB[300][1] / REG_TAB[4800][1] > 3.0)
chk('实测旋转误差在 CRLB 预测的 2 倍以内',
    all(REG_TAB[n][0] / REG_TAB[n][2] < 2.0 for n in (300, 1200, 4800)))
chk('实测平移误差在 CRLB 预测的 2 倍以内',
    all(REG_TAB[n][1] / REG_TAB[n][3] < 2.0 for n in (300, 1200, 4800)))
chk('两边都加噪声时，方差约为单边的 2 倍（1.4~2.8）',
    1.4 < (_r2 / REG_TAB[1200][0]) ** 2 < 2.8)

print('  全部断言通过。共 %d 条。' % NA[0])

print()
print('=' * 68)
print('[PASS] 补课 A5 全部自证通过')
print('=' * 68)
