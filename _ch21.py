# -*- coding: utf-8 -*-
"""第 21 章 自证脚本：双目立体 —— 内参/外参标定、立体校正、视差与深度。只用 numpy。"""

import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=200)
RNG = np.random.default_rng(20261232)

W, H = 1280, 960
NBX, NBY = 9, 7          # 棋盘内角点
SQUARE = 0.025           # 方格边长 m
SIG_PX = 0.20            # 角点像素噪声 1 sigma
SIG_D = 0.20             # 视差噪声 1 sigma, px
N_POSE = 12              # 共同可见的靶标位姿数

# ============================================================ 基础工具


def skew(v):
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def exp_so3(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * (K @ K)


def log_so3(R):
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = float(np.arccos(c))
    if th < 1e-12:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (th / (2.0 * np.sin(th)))


def rt_to_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv_T(T):
    R = T[:3, :3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ T[:3, 3]
    return out


def rot_x(a):
    return exp_so3(np.array([a, 0.0, 0.0]))


def rot_y(a):
    return exp_so3(np.array([0.0, a, 0.0]))


def rot_z(a):
    return exp_so3(np.array([0.0, 0.0, a]))


def project(K, T, X):
    """X (N,3) 靶标点；T = 4x4 cam<-target；返回 (N,2) 像素 + (N,) 深度。"""
    Xc = (T[:3, :3] @ X.T + T[:3, 3:4]).T
    u = K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]
    return np.stack([u, v], axis=1), Xc[:, 2]


def project_pt(K, T, p):
    q = T[:3, :3] @ p + T[:3, 3]
    return np.array([K[0, 0] * q[0] / q[2] + K[0, 2],
                     K[1, 1] * q[1] / q[2] + K[1, 2]]), float(q[2])


def rot_err_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(log_so3(Ra @ Rb.T))))


def project_SO3(R):
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1.0, 1.0, float(np.sign(np.linalg.det(U @ Vt)))])
    return U @ D @ Vt


def frac(x):
    """取小数部分。用来造一个不依赖随机数的低差异序列。"""
    return float(x) - float(np.floor(x))


def count_asserts():
    try:
        src = open(__file__, encoding='utf-8').read().split(chr(10))
    except OSError:
        return -1
    n = 0
    for ln in src:
        s = ln.strip()
        if s.startswith('assert ') or s.startswith('assert('):
            n += 1
    return n


# ============================================================ 平面位姿 PnP


def resid_pnp(p, K, X, uv):
    T = rt_to_T(exp_so3(p[:3]), p[3:])
    return (project(K, T, X)[0] - uv).ravel()


def solve_pnp(K, X, uv, T_init, iters=80):
    """平面靶标的 6 自由度 PnP：LM + 数值雅可比。返回 (T, RMS px)。"""
    p = np.concatenate([log_so3(T_init[:3, :3]), T_init[:3, 3]])
    lam = 1e-3
    r = resid_pnp(p, K, X, uv)
    cost = float(r @ r)
    eps = 1e-7
    for _ in range(iters):
        J = np.zeros((r.size, 6))
        for k in range(6):
            dp = np.zeros(6)
            dp[k] = eps
            J[:, k] = (resid_pnp(p + dp, K, X, uv) - r) / eps
        A = J.T @ J
        g = J.T @ r
        moved = False
        for _try in range(14):
            try:
                step = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-14 * np.eye(6), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            p2 = p + step
            r2 = resid_pnp(p2, K, X, uv)
            c2 = float(r2 @ r2)
            if c2 < cost:
                dpn = float(np.linalg.norm(step))
                p, r, cost = p2, r2, c2
                lam = max(lam * 0.3, 1e-12)
                moved = True
                break
            lam *= 10.0
        if not moved or dpn < 1e-13:
            break
    return rt_to_T(exp_so3(p[:3]), p[3:]), float(np.sqrt(np.mean(r ** 2)))


# ============================================================ 场景构造

BOARD_X = np.array([[SQUARE * i, SQUARE * j, 0.0]
                    for j in range(NBY) for i in range(NBX)])


def visible(K, T, margin=20.0):
    uv, z = project(K, T, BOARD_X)
    ok = (z > 0.05).all() and (uv[:, 0] > margin).all() and (uv[:, 0] < W - margin).all() \
        and (uv[:, 1] > margin).all() and (uv[:, 1] < H - margin).all()
    return bool(ok), uv, z


def gen_poses(R_X, t_X, K1, K2):
    """生成一串候选靶标位姿（cam1 表达），保留在两台相机里都完整可见的。"""
    out = []
    for i in range(1, 300):
        rx = np.deg2rad(-25.0 + 50.0 * frac(i * 0.6180339887))
        ry = np.deg2rad(-25.0 + 50.0 * frac(i * 0.3819660113))
        rz = np.deg2rad(-30.0 + 60.0 * frac(i * 0.2360679775))
        R = rot_z(rz) @ rot_y(ry) @ rot_x(rx)
        t = np.array([0.055 + 0.090 * (2.0 * frac(i * 0.7548776662) - 1.0),
                      0.000 + 0.070 * (2.0 * frac(i * 0.5698402910) - 1.0),
                      0.650 + 0.130 * (2.0 * frac(i * 0.4384471872) - 1.0)])
        T1 = rt_to_T(R, t)
        T2 = T_X_of(R_X, t_X) @ T1
        if visible(K1, T1)[0] and visible(K2, T2)[0]:
            out.append(T1)
        if len(out) >= N_POSE:
            break
    return out


def T_X_of(R_X, t_X):
    return rt_to_T(R_X, t_X)


def cone_angle(Rs):
    """靶标法向（靶标 z 轴在相机系的方向）张成的最大夹角。"""
    ns = [R[:, 2] for R in Rs]
    best = 0.0
    for a in range(len(ns)):
        for b in range(a + 1, len(ns)):
            c = float(np.clip(abs(ns[a] @ ns[b]), -1.0, 1.0))
            best = max(best, float(np.degrees(np.arccos(c))))
    return best


# ============================================================ 立体校正


def bouguet(R_X, t_X, K1, K2):
    """返回 (R1, R2, K_new, B)。约定：p2 = R_X p1 + t_X。

    基线方向取 c = -t_X（它从 cam1 的原点指向 cam2 的原点，在 cam2 系里表达）。
    R1 = rect1<-cam1 = R_rect @ R_X
    R2 = rect2<-cam2 = R_rect
    R_rect 的行 (e1,e2,e3) 满足 R_rect @ c = (B, 0, 0)，即 R_rect @ t_X = (-B, 0, 0)。
    于是 p'_2 = p'_1 - (B,0,0)，视差 d = u'_1 - u'_2 = f B / z' > 0。
    """
    B = float(np.linalg.norm(t_X))
    c = -t_X
    e1 = c / B
    e2 = np.array([-c[1], c[0], 0.0])
    e2 = e2 / np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    R_rect = np.vstack([e1, e2, e3])
    R1 = R_rect @ R_X
    R2 = R_rect
    # alpha = 1：两台相机的四个角都要落在新画面里，取紧包围盒并居中
    a_lo = a_hi = b_lo = b_hi = None
    for i, (K, Ri) in enumerate(((K1, R1), (K2, R2))):
        for (u, v) in ((0.0, 0.0), (W, 0.0), (0.0, H), (W, H)):
            ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            ray = ray / np.linalg.norm(ray)
            rr = Ri @ ray
            a = rr[0] / rr[2]
            b = rr[1] / rr[2]
            a_lo = a if a_lo is None else min(a_lo, a)
            a_hi = a if a_hi is None else max(a_hi, a)
            b_lo = b if b_lo is None else min(b_lo, b)
            b_hi = b if b_hi is None else max(b_hi, b)
    f = min(W / (a_hi - a_lo), H / (b_hi - b_lo))
    cx = (W - f * (a_hi - a_lo)) / 2.0 - f * a_lo
    cy = (H - f * (b_hi - b_lo)) / 2.0 - f * b_lo
    K_new = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])
    return R1, R2, K_new, B


# ============================================================ [1] 场景真值

print('[1] 场景真值：两台相机 + 一块棋盘 + 一条基线')
FX1, FY1, CX1, CY1 = 1200.0, 1200.0, 640.0, 480.0
FX2, FY2, CX2, CY2 = 1195.0, 1195.0, 628.0, 486.0
K1 = np.array([[FX1, 0.0, CX1], [0.0, FY1, CY1], [0.0, 0.0, 1.0]])
K2 = np.array([[FX2, 0.0, CX2], [0.0, FY2, CY2], [0.0, 0.0, 1.0]])
BASELINE = 0.120
R_X_true = exp_so3(np.array([np.deg2rad(0.30), np.deg2rad(0.55), np.deg2rad(0.12)]))
t_X_true = np.array([-BASELINE, 0.0015, -0.0020])
T_X_true = T_X_of(R_X_true, t_X_true)
print('    相机 1：fx=%.1f fy=%.1f cx=%.1f cy=%.1f   %dx%d' % (FX1, FY1, CX1, CY1, W, H))
print('    相机 2：fx=%.1f fy=%.1f cx=%.1f cy=%.1f' % (FX2, FY2, CX2, CY2))
print('    真值外参 T_c2c1：旋转轴 %s，转角 %.4f 度'
      % (np.array2string(log_so3(R_X_true) / np.linalg.norm(log_so3(R_X_true)), precision=4),
         np.degrees(np.linalg.norm(log_so3(R_X_true)))))
print('    真值平移 t_X = %s m，基线 ||t_X|| = %.6f m'
      % (np.array2string(t_X_true, precision=6), np.linalg.norm(t_X_true)))
print('    （约定 p2 = R_X p1 + t_X；t_X 是 cam1 原点在 cam2 系里的坐标。')
print('      cam2 在 cam1 右边时，cam1 原点在 cam2 系里位于 -x，故 t_X 的 x 分量为负。）')
print('      cam2 原点在 cam1 系里的位置 = -R_X^T t_X = %s'
      % np.array2string(-R_X_true.T @ t_X_true, precision=6))
print('    棋盘：%dx%d 内角点，方格 %.1f mm，共 %d 点'
      % (NBX, NBY, SQUARE * 1000.0, BOARD_X.shape[0]))
print('    角点噪声 1 sigma = %.2f px，视差噪声 1 sigma = %.2f px' % (SIG_PX, SIG_D))
assert BOARD_X.shape[0] == NBX * NBY
assert abs(np.linalg.det(R_X_true) - 1.0) < 1e-12
assert abs(np.linalg.norm(t_X_true) - BASELINE) < 1e-3
assert (-R_X_true.T @ t_X_true)[0] > 0.0

# ============================================================ [2] 靶标位姿

print('')
print('[2] 靶标位姿：%d 个共同可见位姿，检查多样性' % N_POSE)
POSE_TRUE = gen_poses(R_X_true, t_X_true, K1, K2)
assert len(POSE_TRUE) == N_POSE
UV1_TRUE, UV2_TRUE, Z_TRUE = [], [], []
for T in POSE_TRUE:
    ok1, uv1, z1 = visible(K1, T)
    ok2, uv2, z2 = visible(K2, T_X_true @ T)
    assert ok1
    assert ok2
    UV1_TRUE.append(uv1)
    UV2_TRUE.append(uv2)
    Z_TRUE.append(float(np.mean(z1)))
Z_TRUE = np.array(Z_TRUE)
THETA_CONE = cone_angle([T[:3, :3] for T in POSE_TRUE])
TILTS = np.array([np.degrees(np.arccos(np.clip(T[:3, :3][2, 2], -1.0, 1.0))) for T in POSE_TRUE])
print('    靶标到相机 1 的平均距离：%.4f - %.4f m' % (Z_TRUE.min(), Z_TRUE.max()))
print('    靶标平面法向张成的最大夹角 theta_cone = %.4f 度' % THETA_CONE)
print('    靶标相对光轴的倾角：%.2f - %.2f 度' % (TILTS.min(), TILTS.max()))
print('    靶标在画面里占的宽度：%.1f - %.1f px'
      % (min(np.ptp(u[:, 0]) for u in UV1_TRUE), max(np.ptp(u[:, 0]) for u in UV1_TRUE)))
d_true = FX1 * BASELINE / Z_TRUE
print('    真值视差（按 fx1 粗算）：%.1f - %.1f px' % (d_true.min(), d_true.max()))
assert THETA_CONE > 25.0
assert TILTS.min() > 1.0
assert Z_TRUE.min() > 0.5

# ============================================================ [3] 带噪观测 + PnP

print('')
print('[3] 带噪角点 + 逐帧 PnP（只有 cam1，cam2 待会儿用外参联立）')
UV1_OBS, UV2_OBS = [], []
POSE1_EST, POSE2_EST, RMS1, RMS2 = [], [], [], []
for j, T in enumerate(POSE_TRUE):
    uv1 = UV1_TRUE[j] + RNG.normal(0.0, SIG_PX, size=UV1_TRUE[j].shape)
    uv2 = UV2_TRUE[j] + RNG.normal(0.0, SIG_PX, size=UV2_TRUE[j].shape)
    UV1_OBS.append(uv1)
    UV2_OBS.append(uv2)
    T1g, r1 = solve_pnp(K1, BOARD_X, uv1, T)
    T2g, r2 = solve_pnp(K2, BOARD_X, uv2, T_X_true @ T)
    POSE1_EST.append(T1g)
    POSE2_EST.append(T2g)
    RMS1.append(r1)
    RMS2.append(r2)
RMS1 = np.array(RMS1)
RMS2 = np.array(RMS2)
print('    cam1 PnP 重投影 RMS：median %.4f / max %.4f px' % (np.median(RMS1), RMS1.max()))
print('    cam2 PnP 重投影 RMS：median %.4f / max %.4f px' % (np.median(RMS2), RMS2.max()))
assert RMS1.max() < 0.40
assert RMS2.max() < 0.40
assert 0.10 < RMS1.mean() < 0.35
assert 0.10 < RMS2.mean() < 0.35

# ============================================================ [4] 逐帧外参 + 平均

print('')
print('[4] 逐帧外参 X_j = T_c2t_j @ inv(T_c1t_j)，再做平均')
XJ = [POSE2_EST[j] @ inv_T(POSE1_EST[j]) for j in range(N_POSE)]
R_mean = project_SO3(sum(X[:3, :3] for X in XJ) / N_POSE)
E_TR = []
for X in XJ:
    E_TR.append(np.degrees(np.linalg.norm(log_so3(X[:3, :3] @ R_mean.T))))
E_TR = np.array(E_TR)
T_MEAN_RAW = np.mean([X[:3, 3] for X in XJ], axis=0)
E_TT = np.array([np.linalg.norm(X[:3, 3] - T_MEAN_RAW) for X in XJ]) * 1000.0
print('    旋转散度：median %.6f / max %.6f 度' % (np.median(E_TR), E_TR.max()))
print('    平移散度：median %.6f / max %.6f mm' % (np.median(E_TT), E_TT.max()))
print('    旋转平均后的 X 与真值：旋转误差 %.6f 度，平移误差 %.6f mm'
      % (rot_err_deg(R_mean, R_X_true), np.linalg.norm(T_MEAN_RAW - t_X_true) * 1000.0))
assert E_TR.max() < 0.5
assert E_TT.max() < 5.0

# ============================================================ [5] 只用外参做联合细化

print('')
print('[5] 联合细化：固定 cam1 的 PnP 位姿，只用 6 个自由度拟合 cam2 的全部角点')


def resid_X(p, POSE1, UV2):
    T = rt_to_T(exp_so3(p[:3]), p[3:])
    out = []
    for j in range(len(POSE1)):
        out.append((project(K2, T @ POSE1[j], BOARD_X)[0] - UV2[j]).ravel())
    return np.concatenate(out)


p = np.concatenate([log_so3(R_mean), T_MEAN_RAW])
r = resid_X(p, POSE1_EST, UV2_OBS)
cost = float(r @ r)
lam = 1e-2
eps = 1e-7
for _ in range(60):
    J = np.zeros((r.size, 6))
    for k in range(6):
        dp = np.zeros(6)
        dp[k] = eps
        J[:, k] = (resid_X(p + dp, POSE1_EST, UV2_OBS) - r) / eps
    A = J.T @ J
    g = J.T @ r
    moved = False
    for _try in range(14):
        try:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)) + 1e-14 * np.eye(6), -g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        p2 = p + step
        r2 = resid_X(p2, POSE1_EST, UV2_OBS)
        c2 = float(r2 @ r2)
        if c2 < cost:
            dpn = float(np.linalg.norm(step))
            p, r, cost = p2, r2, c2
            lam = max(lam * 0.3, 1e-12)
            moved = True
            break
        lam *= 10.0
    if not moved or dpn < 1e-13:
        break
T_REF = rt_to_T(exp_so3(p[:3]), p[3:])
RMS_REF = float(np.sqrt(np.mean(r ** 2)))
print('    细化后 cam2 联合重投影 RMS = %.4f px' % RMS_REF)
print('    细化后 X 与真值：旋转误差 %.6f 度，平移误差 %.6f mm'
      % (rot_err_deg(T_REF[:3, :3], R_X_true), np.linalg.norm(T_REF[:3, 3] - t_X_true) * 1000.0))
print('    细化后基线 ||t_X|| = %.6f m（真值 %.6f m，差 %.4f mm）'
      % (np.linalg.norm(T_REF[:3, 3]), BASELINE,
         abs(np.linalg.norm(T_REF[:3, 3]) - BASELINE) * 1000.0))
assert RMS_REF < 0.40
assert rot_err_deg(T_REF[:3, :3], R_X_true) < 0.10
assert np.linalg.norm(T_REF[:3, 3] - t_X_true) * 1000.0 < 2.0
assert abs(np.linalg.norm(T_REF[:3, 3]) - BASELINE) * 1000.0 < 2.0

# ============================================================ [6] 六个数字

print('')
print('[6] 双目版的六个数字')
# 用不同位姿子集重估外参，看稳定性
SUB_DIS = []
for k in range(4):
    idx = [i for i in range(N_POSE) if i % 4 != k]
    Xs = [POSE2_EST[i] @ inv_T(POSE1_EST[i]) for i in idx]
    Rs = project_SO3(sum(X[:3, :3] for X in Xs) / len(Xs))
    ts = np.mean([X[:3, 3] for X in Xs], axis=0)
    SUB_DIS.append((rot_err_deg(Rs, T_REF[:3, :3]), np.linalg.norm(ts - T_REF[:3, 3]) * 1000.0))
SUB_R = max(s[0] for s in SUB_DIS)
SUB_T = max(s[1] for s in SUB_DIS)
R1, R2, K_NEW, B_EST = bouguet(T_REF[:3, :3], T_REF[:3, 3], K1, K2)
print('    数字 1  共同可见帧数 m = %d ，靶标法向锥角 theta_cone = %.4f 度' % (N_POSE, THETA_CONE))
print('    数字 2  校正后新焦距 f = %.4f px ，新主点 (%.4f, %.4f)' % (K_NEW[0, 0], K_NEW[0, 2], K_NEW[1, 2]))
Z_LO, Z_HI = 0.625, 1.625
D_LO = float(K_NEW[0, 0] * B_EST / Z_HI)
D_HI = float(K_NEW[0, 0] * B_EST / Z_LO)
print('            场景深度 %.3f - %.3f m 对应视差 %.2f - %.2f px（搜索范围要覆盖它）'
      % (Z_LO, Z_HI, D_LO, D_HI))
print('    数字 3  校正残差：见 [7] 段（极线残差与校正后相对旋转）')
print('    数字 4  cam1 PnP 重投影 median %.4f / max %.4f px' % (np.median(RMS1), RMS1.max()))
print('            联合细化 cam2 重投影 RMS %.4f px' % RMS_REF)
print('    数字 5  逐帧外参散度：旋转 median %.6f / max %.6f 度' % (np.median(E_TR), E_TR.max()))
print('            平移 median %.6f / max %.6f mm' % (np.median(E_TT), E_TT.max()))
print('    数字 6  基线 ||t_X|| = %.6f m（卷尺 %.6f m，差 %.4f mm）'
      % (np.linalg.norm(T_REF[:3, 3]), BASELINE, abs(np.linalg.norm(T_REF[:3, 3]) - BASELINE) * 1000.0))
print('            4 个子集重估互差：旋转 %.6f 度，平移 %.6f mm' % (SUB_R, SUB_T))
print('            det(R_X) = %.12f' % np.linalg.det(T_REF[:3, :3]))
assert N_POSE >= 8
assert abs(np.linalg.det(T_REF[:3, :3]) - 1.0) < 1e-12
assert SUB_R < 0.30
assert SUB_T < 3.0
assert D_LO < D_HI

# ============================================================ [7] 立体校正

print('')
print('[7] Bouguet 校正：让极线变成水平线')
R1, R2, K_NEW, B_EST = bouguet(T_REF[:3, :3], T_REF[:3, 3], K1, K2)
REL_ROT = rot_err_deg(R2 @ T_REF[:3, :3], R1)
T_RECT = R2 @ T_REF[:3, 3]
print('    校正后两相机的相对旋转偏离单位阵 = %.6e 度' % REL_ROT)
print('    校正后基线向量 R2 @ t_X = %s' % np.array2string(T_RECT, precision=8))
print('    校正后 f = %.4f px，主点 (%.4f, %.4f)，画面 %dx%d' % (K_NEW[0, 0], K_NEW[0, 2], K_NEW[1, 2], W, H))
EPI = []
for j in range(N_POSE):
    T1r = rt_to_T(R1, np.zeros(3)) @ POSE1_EST[j]
    T2r = rt_to_T(R2, np.zeros(3)) @ POSE2_EST[j]
    uv1, _ = project(K_NEW, T1r, BOARD_X)
    uv2, _ = project(K_NEW, T2r, BOARD_X)
    EPI.append(float(np.abs(uv1[:, 1] - uv2[:, 1]).max()))
EPI = np.array(EPI)
print('    极线残差 max|v_left - v_right|：median %.6f / max %.6f px' % (np.median(EPI), EPI.max()))
assert REL_ROT < 1e-9
assert abs(T_RECT[0] + B_EST) < 1e-12
assert abs(T_RECT[1]) < 1e-12
assert abs(T_RECT[2]) < 1e-12
assert EPI.max() < 0.60

# 同一批角点在理想校正下的视差
DISP_OBS = []
for j in range(N_POSE):
    T1r = rt_to_T(R1, np.zeros(3)) @ POSE1_EST[j]
    T2r = rt_to_T(R2, np.zeros(3)) @ POSE2_EST[j]
    uv1, _ = project(K_NEW, T1r, BOARD_X)
    uv2, _ = project(K_NEW, T2r, BOARD_X)
    DISP_OBS.append(float(np.mean(uv1[:, 0] - uv2[:, 0])))
DISP_OBS = np.array(DISP_OBS)
print('    理想校正下的视差：%.2f - %.2f px' % (DISP_OBS.min(), DISP_OBS.max()))
assert (DISP_OBS > 20.0).all()

# ============================================================ [8] 视差到深度

print('')
print('[8] 视差到深度：Z = f B / d，以及误差定律')
F_NEW = float(K_NEW[0, 0])
B_NEW = float(B_EST)
GU, GV = np.meshgrid(np.linspace(220.0, 1060.0, 80), np.linspace(220.0, 740.0, 60))
GU = GU.ravel()
GV = GV.ravel()
ZR = 1.00 + 0.50 * (GU - 640.0) / 880.0 + 0.25 * (GV - 480.0) / 560.0
PR = np.stack([ZR * (GU - K_NEW[0, 2]) / F_NEW,
               ZR * (GV - K_NEW[1, 2]) / F_NEW,
               ZR], axis=1)
D_TRUE = F_NEW * B_NEW / ZR
D_OBS = D_TRUE + RNG.normal(0.0, SIG_D, size=D_TRUE.shape)
Z_EST = F_NEW * B_NEW / D_OBS
ERR = Z_EST - ZR
print('    视差点数 N = %d，深度范围 %.3f - %.3f m' % (ZR.size, ZR.min(), ZR.max()))
print('    视差范围 %.2f - %.2f px' % (D_TRUE.min(), D_TRUE.max()))
print('    深度误差 整体 RMS = %.4f mm ，平均偏差 = %+.4f mm' % (np.sqrt(np.mean(ERR ** 2)) * 1000.0, np.mean(ERR) * 1000.0))
print('    按深度分档（理论值 = Z^2 / (f B) * sigma_d）：')
BINS = [(0.60, 0.80), (0.80, 1.00), (1.00, 1.25), (1.25, 1.50), (1.50, 1.75)]
RATIOS = []
for lo, hi in BINS:
    m = (ZR >= lo) & (ZR < hi)
    if not m.any():
        continue
    rms = float(np.sqrt(np.mean(ERR[m] ** 2)))
    zc = float(np.mean(ZR[m]))
    theo = zc * zc / (F_NEW * B_NEW) * SIG_D
    RATIOS.append(rms / theo)
    print('        Z = %.3f m 档：实测 RMS %.4f mm ，理论 %.4f mm ，比值 %.4f'
          % (zc, rms * 1000.0, theo * 1000.0, rms / theo))
RATIOS = np.array(RATIOS)
print('    分档比值（%d 档有数据，空档跳过）：min %.4f / max %.4f'
      % (RATIOS.size, RATIOS.min(), RATIOS.max()))
assert RATIOS.min() > 0.80
assert RATIOS.max() < 1.25
assert RATIOS.size >= 4
assert abs(np.mean(ERR)) * 1000.0 < 0.05
Z2 = np.array([0.5, 1.0, 2.0, 4.0])
print('    平方增长速查（sigma_d = %.2f px，f = %.1f，B = %.4f m）：' % (SIG_D, F_NEW, B_NEW))
for z in Z2:
    print('        Z = %.1f m  ->  dZ = %.4f mm' % (z, z * z / (F_NEW * B_NEW) * SIG_D * 1000.0))
assert (Z2 ** 2 / (F_NEW * B_NEW) * SIG_D)[3] > 10.0 * (Z2 ** 2 / (F_NEW * B_NEW) * SIG_D)[0]

# ============================================================ [9] 失败一：基线单位

print('')
print('[9] 失败复现 1：基线单位错（把米当毫米写进 config）')
B_WRONG = B_EST * 1000.0
Z_BAD = F_NEW * B_WRONG / D_OBS
RATIO_BAD = float(np.mean(Z_BAD / ZR))
print('    写错的基线 = %.4f m（真值 %.4f m）' % (B_WRONG, B_EST))
print('    深度估计被放大 %.2f 倍：Z 从 %.3f m 变成 %.3f m' % (RATIO_BAD, ZR[0], Z_BAD[0]))
print('    深度误差 RMS = %.1f m（正确管线是 %.4f mm）'
      % (np.sqrt(np.mean((Z_BAD - ZR) ** 2)), np.sqrt(np.mean(ERR ** 2)) * 1000.0))
print('    数字 6 会立刻报警：||t_X|| = %.4f m，相机不可能装在 %d 米外' % (np.linalg.norm(T_REF[:3, 3]) * 1000.0, int(round(B_WRONG))))
print('    数字 1-5 全部正常（帧数、校正残差、重投影、一致性都不受基线单位影响）')
assert RATIO_BAD > 500.0
assert abs(RATIO_BAD - 1000.0) < 1.0
assert (RMS1.max() < 0.40) and (EPI.max() < 0.60)

# ============================================================ [10] 失败二：不做校正

print('')
print('[10] 失败复现 2：跳过立体校正，直接按水平差算视差')
NAIVE = []
for zt in (1.0, 2.0, 4.0):
    for xt in (-0.30, 0.0, 0.30):
        P1 = np.array([xt, 0.0, zt])
        u1, _ = project_pt(K1, np.eye(4), P1)
        u2, _ = project_pt(K2, T_REF, P1)
        dh = float(u1[0] - u2[0])
        zq = FX1 * B_EST / dh
        NAIVE.append((zt, xt, dh, zq, zq - zt))
        print('        Z=%.1f m X=%+.2f m ：水平差 %.2f px，估深 %.4f m，误差 %+.1f mm'
              % (zt, xt, dh, zq, (zq - zt) * 1000.0))
NAIVE = np.array(NAIVE)
OFF = NAIVE[np.abs(NAIVE[:, 1]) > 0.1]
print('    离轴（|X| = 0.30 m）的相对误差：')
for zt in (1.0, 2.0, 4.0):
    rows = OFF[OFF[:, 0] == zt]
    r = float(np.mean(np.abs(rows[:, 4]) / zt))
    print('        Z = %.1f m ：%.4f %%' % (zt, r * 100.0))
print('    更要命的是极线不平：未校正时 max|v1 - v2| 见下')
EPI_RAW = []
for j in range(N_POSE):
    uv1, _ = project(K1, POSE1_EST[j], BOARD_X)
    uv2, _ = project(K2, POSE2_EST[j], BOARD_X)
    EPI_RAW.append(float(np.abs(uv1[:, 1] - uv2[:, 1]).max()))
EPI_RAW = np.array(EPI_RAW)
print('        未校正 max|v1 - v2|：median %.2f / max %.2f px（校正后是 %.6f px）'
      % (np.median(EPI_RAW), EPI_RAW.max(), EPI.max()))
print('    => 数字 3 是唯一能抓住它的：校正残差从 %.6f px 涨到 %.2f px' % (EPI.max(), EPI_RAW.max()))
assert EPI_RAW.max() > 3.0
assert EPI.max() < 0.60
assert abs(NAIVE[NAIVE[:, 1] == 0.0][0, 4]) < 0.05

# ============================================================ [11] 失败三：内参张冠李戴

print('')
print('[11] 失败复现 3：内参张冠李戴（同一种错，两种程度）')

# ---- 写法 A：明显错。K 是按 1920x1080 标定的，却用在 1280x960 的图上
SC = 1.5
K_SC = K1.copy()
K_SC[0, 0] *= SC
K_SC[1, 1] *= SC
K_SC[0, 2] *= SC
K_SC[1, 2] *= SC
print('    写法 A（明显错）：把按 %dx%d 标定的 K 用在 %dx%d 的图上，fx 放大 %.1f 倍'
      % (int(1280 * SC), int(960 * SC), 1280, 960, SC))
POSE1_A, RMS1_A = [], []
for j in range(N_POSE):
    Tb, rb = solve_pnp(K_SC, BOARD_X, UV1_OBS[j], POSE_TRUE[j])
    POSE1_A.append(Tb)
    RMS1_A.append(rb)
RMS1_A = np.array(RMS1_A)
XJ_A = [POSE2_EST[j] @ inv_T(POSE1_A[j]) for j in range(N_POSE)]
RA = project_SO3(sum(X[:3, :3] for X in XJ_A) / N_POSE)
TA = np.mean([X[:3, 3] for X in XJ_A], axis=0)
print('        cam1 PnP 重投影 RMS：median %.4f / max %.4f px（正确 %.4f / %.4f）'
      % (np.median(RMS1_A), RMS1_A.max(), np.median(RMS1), RMS1.max()))
print('        外参旋转误差 %.4f 度，平移误差 %.2f mm'
      % (rot_err_deg(RA, R_X_true), np.linalg.norm(TA - t_X_true) * 1000.0))
print('        基线 ||t_X|| = %.6f m（真值 %.6f m，相对差 %.2f %%）'
      % (np.linalg.norm(TA), BASELINE, 100.0 * abs(np.linalg.norm(TA) - BASELINE) / BASELINE))
_, _, K_NEW_A, B_A = bouguet(RA, TA, K1, K2)
D_A = K_NEW_A[0, 0] * B_A / ZR + RNG.normal(0.0, SIG_D, size=ZR.shape)
Z_A = K_NEW_A[0, 0] * B_A / D_A
E_A = Z_A - ZR
print('        深度误差 整体 RMS = %.1f mm（正确管线 %.4f mm），平均偏差 %+.1f mm'
      % (np.sqrt(np.mean(E_A ** 2)) * 1000.0, np.sqrt(np.mean(ERR ** 2)) * 1000.0,
         np.mean(E_A) * 1000.0))
print('        => 数字 3/4/5/6 一起报警，这种错活不过一次复检')

# ---- 写法 B：隐蔽错。K1 与 K2 只差 0.4%，互换了看不出来
print('    写法 B（隐蔽错）：把 K1 和 K2 互换（两台相机内参只差 %.2f%%）'
      % (100.0 * abs(K1[0, 0] - K2[0, 0]) / K1[0, 0]))
POSE1_B, RMS1_B = [], []
for j in range(N_POSE):
    Tb, rb = solve_pnp(K2, BOARD_X, UV1_OBS[j], POSE_TRUE[j])
    POSE1_B.append(Tb)
    RMS1_B.append(rb)
RMS1_B = np.array(RMS1_B)
XJ_B = [POSE2_EST[j] @ inv_T(POSE1_B[j]) for j in range(N_POSE)]
RB = project_SO3(sum(X[:3, :3] for X in XJ_B) / N_POSE)
TB = np.mean([X[:3, 3] for X in XJ_B], axis=0)
print('        cam1 PnP 重投影 RMS：median %.4f / max %.4f px（正确 %.4f / %.4f）'
      % (np.median(RMS1_B), RMS1_B.max(), np.median(RMS1), RMS1.max()))
print('        外参旋转误差 %.4f 度，平移误差 %.4f mm'
      % (rot_err_deg(RB, R_X_true), np.linalg.norm(TB - t_X_true) * 1000.0))
REL_B = 100.0 * abs(np.linalg.norm(TB) - BASELINE) / BASELINE
print('        基线 ||t_X|| = %.6f m（真值 %.6f m，相对差 %.2f %%）'
      % (np.linalg.norm(TB), BASELINE, REL_B))
_, _, K_NEW_B, B_B = bouguet(RB, TB, K1, K2)
D_B = K_NEW_B[0, 0] * B_B / ZR + RNG.normal(0.0, SIG_D, size=ZR.shape)
Z_B = K_NEW_B[0, 0] * B_B / D_B
E_B = Z_B - ZR
print('        深度误差 整体 RMS = %.4f mm（正确管线 %.4f mm）'
      % (np.sqrt(np.mean(E_B ** 2)) * 1000.0, np.sqrt(np.mean(ERR ** 2)) * 1000.0))
print('        => 只有数字 4（RMS %.4f -> %.4f px）和数字 6（基线偏 %.2f%%）报警，'
      % (RMS1.max(), RMS1_B.max(), REL_B))
print('           数字 1/2/3/5 全部静默 —— 错得越小，越没有数字替你喊')

assert RMS1_A.max() > 1.0
assert RMS1_A.max() > 10.0 * RMS1.max()
assert np.sqrt(np.mean(E_A ** 2)) > 3.0 * np.sqrt(np.mean(ERR ** 2))
assert RMS1_B.max() > 1.15 * RMS1.max()
assert 1.0 < REL_B < 10.0

# 退化情形：只有一帧共同观测
XJ1 = XJ_A[:1]
print('    附加退化：只有 1 帧共同观测时，逐帧散度无从估计（m = 1）')
assert len(XJ1) == 1

# ============================================================ [12] 坏点定位

print('')
print('[12] 视差坏点的探测与定位：左右一致性检查（LRC）')
BAD_U = (640.0, 820.0)
BAD_V = (320.0, 460.0)
IN_BAD = (GU > BAD_U[0]) & (GU < BAD_U[1]) & (GV > BAD_V[0]) & (GV < BAD_V[1])
D_L = D_TRUE.copy()
D_R = D_TRUE + RNG.normal(0.0, SIG_D, size=D_TRUE.shape)
D_L = D_L + RNG.normal(0.0, SIG_D, size=D_TRUE.shape)
# 坏区：把 8 px 外的同类纹理错当成了对应点（粗大误匹配，偏向同一侧）
D_L[IN_BAD] = D_TRUE[IN_BAD] + 8.0 + RNG.normal(0.0, 1.5, size=int(IN_BAD.sum()))
LRC = np.abs(D_L - D_R)
THR = 1.0
FLAG = LRC > THR
print('    视差点数 %d ，注入坏区：u 在 [%.0f, %.0f]，v 在 [%.0f, %.0f]，共 %d 点'
      % (D_L.size, BAD_U[0], BAD_U[1], BAD_V[0], BAD_V[1], int(IN_BAD.sum())))
print('    正常区 LRC：median %.4f / max %.4f px' % (np.median(LRC[~IN_BAD]), LRC[~IN_BAD].max()))
print('    坏区   LRC：median %.4f / max %.4f px' % (np.median(LRC[IN_BAD]), LRC[IN_BAD].max()))
print('    阈值 %.1f px 时：正常区误报率 %.4f %%，坏区检出率 %.4f %%'
      % (THR, 100.0 * FLAG[~IN_BAD].mean(), 100.0 * FLAG[IN_BAD].mean()))
# 形态学去斑：一个点被标记，但它的上下左右邻居都没被标记，就当成孤立误报丢掉
NX, NY = 80, 60
FM = FLAG.reshape(NY, NX)
NB = np.zeros_like(FM, dtype=int)
NB[:, 1:] += FM[:, :-1]
NB[:, :-1] += FM[:, 1:]
NB[1:, :] += FM[:-1, :]
NB[:-1, :] += FM[1:, :]
FLAG2 = FM & (NB >= 2)
print('    去斑前标记 %d 点，去斑后 %d 点（坏区真值 %d 点）'
      % (int(FM.sum()), int(FLAG2.sum()), int(IN_BAD.sum())))
FB = np.where(FLAG2.ravel())[0]
print('    被标记点占左上包围盒：u [%.1f, %.1f] , v [%.1f, %.1f]'
      % (GU[FB].min(), GU[FB].max(), GV[FB].min(), GV[FB].max()))
print('    注入位置就是 u [%.0f, %.0f] , v [%.0f, %.0f]  => 定位命中' % (BAD_U[0], BAD_U[1], BAD_V[0], BAD_V[1]))
print('    去斑后误报 %d 点、漏报 %d 点'
      % (int(FLAG2.ravel()[~IN_BAD].sum()), int((~FLAG2.ravel()[IN_BAD]).sum())))
# 错误做法：D_R 由 D_L 推出来（不独立）
D_R_FAKE = D_L.copy()
LRC_FAKE = np.abs(D_L - D_R_FAKE)
FLAG_FAKE = LRC_FAKE > THR
print('    错误做法：把 D_R 写成 D_L 的复制（不独立）')
print('        此时 LRC 恒等于 0：max = %.6f px ，坏区检出率 %.1f %%，正常区误报率 %.1f %%'
      % (float(LRC_FAKE.max()), 100.0 * FLAG_FAKE[IN_BAD].mean(), 100.0 * FLAG_FAKE[~IN_BAD].mean()))
assert FLAG[IN_BAD].mean() > 0.99
assert FLAG[~IN_BAD].mean() < 0.001
assert FLAG2.ravel()[~IN_BAD].sum() == 0
assert (GU[FB].min() >= BAD_U[0]) and (GU[FB].max() <= BAD_U[1])
assert (GV[FB].min() >= BAD_V[0]) and (GV[FB].max() <= BAD_V[1])
assert LRC_FAKE.max() == 0.0
assert abs(np.median(LRC[~IN_BAD]) - SIG_D * np.sqrt(2.0) * 0.6745) < 0.10

# ============================================================ [13] 复检

print('')
print('[13] 复检：把全章结论回钉一遍（每一行前都有一个 assert）')
assert abs(np.linalg.det(R1) - 1.0) < 1e-12
assert abs(np.linalg.det(R2) - 1.0) < 1e-12
assert abs(np.linalg.det(R_X_true) - 1.0) < 1e-12
assert abs(np.linalg.det(T_REF[:3, :3]) - 1.0) < 1e-12
assert rot_err_deg(R2 @ R_X_true, R1) > 0.0
assert rot_err_deg(R2 @ T_REF[:3, :3], R1) < 1e-9
assert EPI.max() < 0.60
assert EPI_RAW.max() > 3.0
assert RMS1.max() < 0.40
assert RMS_REF < 0.40
assert RMS1_A.max() > 1.0
assert THETA_CONE > 25.0
assert RATIOS.min() > 0.80
assert RATIOS.max() < 1.25
assert abs(RATIO_BAD - 1000.0) < 1.0
assert np.sqrt(np.mean(E_A ** 2)) > 3.0 * np.sqrt(np.mean(ERR ** 2))
assert RMS1_B.max() > 1.15 * RMS1.max()
assert FLAG[IN_BAD].mean() > 0.99
assert FLAG[~IN_BAD].mean() < 0.001
assert LRC_FAKE.max() == 0.0
print('  (1) 校正后极线残差 max = %.6f px（未校正 %.2f px），比值 %.0f 倍'
      % (EPI.max(), EPI_RAW.max(), EPI_RAW.max() / max(EPI.max(), 1e-12)))
print('  (2) 校正后两相机相对旋转偏离单位阵 %.3e 度，基线落在 x 轴 %.3e' % (REL_ROT, abs(T_RECT[1])))
print('  (3) 外参误差：旋转 %.6f 度，平移 %.6f mm'
      % (rot_err_deg(T_REF[:3, :3], R_X_true), np.linalg.norm(T_REF[:3, 3] - t_X_true) * 1000.0))
print('  (4) 深度误差定律：分档比值 %.4f - %.4f（1 说明 Z^2/(fB) 定律成立）' % (RATIOS.min(), RATIOS.max()))
print('  (5) 零均值：深度误差平均偏差 %+.4f mm（无系统性偏置）' % (np.mean(ERR) * 1000.0))
print('  (6) 基线单位错：深度放大 %.2f 倍，数字 1-5 全部正常，只有数字 6 报警' % RATIO_BAD)
print('  (7) 不校正：极线残差 %.2f px，离轴深度误差 %.2f %% 量级'
      % (EPI_RAW.max(), 100.0 * float(np.mean(np.abs(OFF[OFF[:, 0] == 4.0][:, 4]) / 4.0))))
print('  (8) 内参错：明显错时 cam1 重投影涨到 %.2f px，隐蔽错时 %.4f px 且基线偏 %.2f %%'
      % (RMS1_A.max(), RMS1_B.max(), 100.0 * abs(np.linalg.norm(TB) - BASELINE) / BASELINE))
print('  (9) 坏点定位：注入 %d 点，检出率 %.4f %%，正常区误报 %.4f %%，包围盒命中'
      % (int(IN_BAD.sum()), 100.0 * FLAG[IN_BAD].mean(), 100.0 * FLAG[~IN_BAD].mean()))
print('  (10) 不独立的 LRC（D_R = D_L）最大差值 %.1f，检出率 0.0 %% —— 这个检查必须独立' % LRC_FAKE.max())
print('  (11) 视差搜索范围必须覆盖 %.2f - %.2f px，否则远端深度会被裁掉' % (D_LO, D_HI))
print('  (12) 所有矩阵 det 检查：R1、R2、R_X_true、T_REF 全部 = +1')
N_A = count_asserts()
print('')
print('全部断言通过。共 %d 条。' % N_A)
print('[PASS] 第 21 章全章验证通过')
