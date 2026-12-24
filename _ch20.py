# -*- coding: utf-8 -*-
"""第 20 章自证脚本：手眼标定（eye-in-hand）的完整流水线（只用 numpy）。

三解法交叉验证：Tsai-Lenz / Park-Martin / Kronecker 全量线性。
六个必须报出来的数字按第 11 章 §11.6 的定义计算。
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True)
np.random.seed(20261231)

# ============================================================ 基础工具
def rod(axis, th):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    Kx = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(th) * Kx + (1.0 - np.cos(th)) * (Kx @ Kx)


def rodv(rv):
    th = float(np.linalg.norm(rv))
    if th < 1e-15:
        return np.eye(3)
    return rod(rv / th, th)


def so3_log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    if th < 1e-12:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        w, V = np.linalg.eigh(R + np.eye(3))
        n = V[:, -1]
        n = n / np.linalg.norm(n)
        if n[np.argmax(np.abs(n))] < 0:
            n = -n
        return th * n
    return th / (2.0 * np.sin(th)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def mk_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, float)
    return T


def rot_angle_deg(R):
    return float(np.rad2deg(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def rot_err_deg(R1, R2):
    return rot_angle_deg(R1.T @ R2)


# ============================================================ [1] 真值与场景
TARGET_COLS, TARGET_ROWS, SQ = 9, 7, 0.025
board = np.array([[(i - (TARGET_COLS - 1) / 2.0) * SQ,
                   (j - (TARGET_ROWS - 1) / 2.0) * SQ, 0.0]
                  for j in range(TARGET_ROWS) for i in range(TARGET_COLS)])
NPT = board.shape[0]
FX, FY, CX, CY = 1200.0, 1200.0, 640.0, 480.0
IMG_W, IMG_H = 1280.0, 960.0

# 待求的未知量：相机装在手爪上
R_X_true = rod([0.35, -0.60, 0.72], np.deg2rad(100.0))
t_X_true = np.array([0.010, -0.030, 0.090])
T_X_true = mk_T(R_X_true, t_X_true)

# 靶标固定在基座（桌面）上
T_bt_true = mk_T(rod([0.0, 0.0, 1.0], np.deg2rad(18.0)), [0.500, 0.000, 0.000])

print('[1] 合成真值：eye-in-hand（相机装在手爪上），靶标固定在基座上')
print('    X = T_gripper<-cam 真值：')
print('        旋转轴 = [0.35, -0.60, 0.72] 归一化 ，转角 = 100.00°')
print('        平移 t_X = [%.4f, %.4f, %.4f] m ，||t_X|| = %.4f m （即相机在手爪前 %.1f cm）'
      % (t_X_true[0], t_X_true[1], t_X_true[2], np.linalg.norm(t_X_true),
         100.0 * np.linalg.norm(t_X_true)))
print('    靶标 = T_base<-target ：绕基座 z 轴 18.00° ，原点在 [%.3f, %.3f, %.3f] m'
      % tuple(T_bt_true[:3, 3]))
print('    内参 fx = %.0f ，fy = %.0f ，cx = %.0f ，cy = %.0f ，图像 %.0f x %.0f'
      % (FX, FY, CX, CY, IMG_W, IMG_H))
assert NPT == 63

# ============================================================ [2] 采集 13 个位姿
R_c_des = rod([1.0, 0.0, 0.0], np.pi)     # 想让它【垂直向下看】
R_g0 = R_c_des @ R_X_true.T
CAM_NOM = np.array([0.500, 0.000, 0.550])  # 名义相机位置：靶标原点正上方 0.55 m
t_g0 = CAM_NOM - R_g0 @ t_X_true           # 由「相机在 CAM_NOM」反算手爪位置


def visible(T_bg):
    # 靶标点是在【靶标坐标系】里给的，所以要用 T_cam<-target，不是 T_cam<-base
    T_ct = inv_T(T_bg @ T_X_true) @ T_bt_true
    Xc = (T_ct[:3, :3] @ board.T).T + T_ct[:3, 3]
    if Xc[:, 2].min() < 0.12:
        return False, None
    u = FX * Xc[:, 0] / Xc[:, 2] + CX
    v = FY * Xc[:, 1] / Xc[:, 2] + CY
    if u.min() < 5 or u.max() > IMG_W - 5 or v.min() < 5 or v.max() > IMG_H - 5:
        return False, None
    return True, np.stack([u, v], axis=1)


def make_robot_poses(n, lo, hi, seed):
    """先撒一大批「看得见靶标」的候选位姿，再用【最远点采样】挑出 n 个。

    为什么【不】累积旋转？累积 12 次 40 度之后，相机大概已经指向别处了，
    靶标根本不在视野里。围绕名义位姿取，才能保证「都看得见靶标」
    同时又让相邻两帧的【相对旋转】足够大。

    为什么【不】按顺序随机抽？围绕名义位姿随机抽，两个随机位姿的相对旋转
    完全可能很小（调试时真的抽到过 12.9 度），这种帧对在 A X = X B 里
    几乎不提供信息，会把 m_eff 拉低。最远点采样保证【任意两个】位姿都
    至少差 MIN_SEP 度，于是 12 个相邻对全部有效。

    距离度量【只用旋转差（度）】，不加平移项。原因：最远点采样保证
    「任意两两的距离 >= 最终那一轮的 d」，只要度量是纯旋转，就等价于
    「任意两两的相对转角 >= d」，相邻对自然全部达标。一旦掺进平移项，
    两帧可能靠平移拉开距离而旋转仍然很小，theta_min 就守不住了。

    第三步（本函数最后那段）是【排序优化】。FPS 只保证「两两间隔够大」，
    但 kappa 看的是【相邻对】的转轴是否分散 —— 同一批 13 个位姿，换个
    先后顺序，kappa 可以从 0.21（不达标）变成 0.59（良好）。
    所以：先算 FPS 顺序下的 kappa，再用 4000 次随机排列 + 2-opt 找更好的
    顺序。任何排列都不会破坏 FPS 保证的「两两间隔 >= d」，所以 theta_min
    在排序前后都达标 —— 这是「先保证 theta_min，再优化 kappa」的正确顺序。
    """
    rng = np.random.RandomState(seed)
    pool = []
    for _ in range(200000):
        if len(pool) >= 4000:
            break
        ax = rng.randn(3)
        ax[2] *= 0.35
        th = np.deg2rad(rng.uniform(lo, hi))
        R = rod(ax, th) @ R_g0
        t = t_g0 + rng.uniform(-1.0, 1.0, 3) * np.array([0.045, 0.045, 0.030])
        T = mk_T(R, t)
        good, _ = visible(T)
        if good:
            pool.append(T)
    if len(pool) < n:
        raise RuntimeError('可见的候选位姿只有 %d 个，不够 %d 个' % (len(pool), n))

    def dist(T1, T2):
        return rot_angle_deg(inv_T(T1)[:3, :3] @ T2[:3, :3])

    sel = [0]
    d = np.array([dist(pool[i], pool[0]) for i in range(len(pool))])
    for _ in range(n - 1):
        j = int(np.argmax(d))
        sel.append(j)
        dn = np.array([dist(pool[i], pool[j]) for i in range(len(pool))])
        d = np.minimum(d, dn)

    def axis_stats(order):
        """按给定顺序算 kappa 与 theta_min（与 §11.6 的口径一致）。"""
        N = np.zeros((3, 3))
        m, thetas = 0, []
        for k in range(len(order) - 1):
            A = inv_T(pool[order[k + 1]]) @ pool[order[k]]
            th = rot_angle_deg(A[:3, :3])
            thetas.append(th)
            if th >= 1.0:
                nv = so3_log(A[:3, :3])
                nv = nv / np.linalg.norm(nv)
                N += np.outer(nv, nv)
                m += 1
        if m == 0:
            return 0.0, min(thetas)
        return 1.0 - float(np.linalg.eigvalsh(N).max()) / m, min(thetas)

    kappa_fps = axis_stats(sel)[0]

    # 排序优化：4000 次随机重排 + 2-opt（只动顺序，不动集合）
    rng2 = np.random.RandomState(seed + 1)
    best, best_k = list(sel), kappa_fps
    for _ in range(4000):
        cand = list(sel)
        rng2.shuffle(cand)
        kc = axis_stats(cand)[0]
        if kc > best_k:
            best, best_k = cand, kc
    improved = True
    while improved:
        improved = False
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                cand = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                kc = axis_stats(cand)[0]
                if kc > best_k + 1e-12:
                    best, best_k, improved = cand, kc, True
    return [pool[i] for i in best], kappa_fps, best_k


N_POSE = 13
T_bg_list, kappa_fps, kappa_order = make_robot_poses(N_POSE, 0.0, 60.0, 3)

# 由 (★) 式 T_b<-t = T_b<-g X T_c<-t 反算每一帧的靶标位姿（完美观测）
T_ct_clean = [inv_T(T_X_true) @ inv_T(T_bg) @ T_bt_true for T_bg in T_bg_list]

print('')
print('[2] 采集：%d 个机器人位姿（相邻对共 %d 对，与第 11 章 §11.6 的 m_eff 口径一致）'
      % (N_POSE, N_POSE - 1))
axes_bg = [np.degrees(so3_log(T[:3, :3])) for T in T_bg_list]
print('    机器人末端位置范围：x %.3f–%.3f ，y %.3f–%.3f ，z %.3f–%.3f m'
      % (min(T[0, 3] for T in T_bg_list), max(T[0, 3] for T in T_bg_list),
         min(T[1, 3] for T in T_bg_list), max(T[1, 3] for T in T_bg_list),
         min(T[2, 3] for T in T_bg_list), max(T[2, 3] for T in T_bg_list)))
print('    相邻位姿的转角（度）=', np.round(
    [rot_angle_deg(inv_T(T_bg_list[i + 1])[:3, :3] @ T_bg_list[i][:3, :3])
     for i in range(N_POSE - 1)], 1))
spans = []
for T_ct in T_ct_clean:
    Xc = (T_ct[:3, :3] @ board.T).T + T_ct[:3, 3]
    z = Xc[:, 2].mean()
    spans.append((max(np.ptp(FX * Xc[:, 0] / Xc[:, 2]), np.ptp(FY * Xc[:, 1] / Xc[:, 2])) / IMG_W, z))
print('    靶标占画面 %.2f–%.2f ，相机到靶标平均距离 %.3f–%.3f m'
      % (min(s[0] for s in spans), max(s[0] for s in spans),
         min(s[1] for s in spans), max(s[1] for s in spans)))
print('    排序优化：FPS 顺序下 kappa = %.6f （不达标），'
      '重排相邻对顺序后 kappa = %.6f' % (kappa_fps, kappa_order))
print('            —— 13 个位姿的【集合】没变，只换了先后顺序。'
      '任何排列都不破坏 FPS 的「两两间隔」，所以 theta_min 一直达标。')
assert kappa_order > 0.45
assert all(visible(T)[0] for T in T_bg_list)

# ============================================================ [3] 构造 A、B
def build_pairs(T_bg_list, T_ct_list):
    A, B = [], []
    for i in range(len(T_bg_list) - 1):
        A.append(inv_T(T_bg_list[i + 1]) @ T_bg_list[i])          # A = inv(T_bg_j) T_bg_i
        B.append(T_ct_list[i + 1] @ inv_T(T_ct_list[i]))          # B = T_ct_j inv(T_ct_i)
    return A, B


A_clean, B_clean = build_pairs(T_bg_list, T_ct_clean)
print('')
print('[3] 构造 A、B（%d 对，相邻对）' % len(A_clean))
res_eq = max(float(np.abs(A @ T_X_true - T_X_true @ B).max())
             for A, B in zip(A_clean, B_clean))
print('    用真值 X 检验 A X = X B ：max|AX-XB| = %.3e （应到机器精度）' % res_eq)
assert res_eq < 1e-12
assert len(A_clean) == N_POSE - 1
assert max(abs(float(np.linalg.det(A[:3, :3])) - 1.0) for A in A_clean) < 1e-12

# ============================================================ [4] 解法 1：Tsai-Lenz
def P_of(R):
    n, th = None, float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if th < 1e-12:
        return np.zeros(3)
    n = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))
    return 2.0 * np.sin(th / 2.0) * n


def Pp_of(R):
    th = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
    if th < 1e-12:
        return np.zeros(3)
    n = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(th))
    return 2.0 * np.tan(th / 2.0) * n


def solve_rot_tsai(pairs):
    M = np.zeros((3 * len(pairs), 3))
    y = np.zeros(3 * len(pairs))
    for k, (A, B) in enumerate(pairs):
        PA, PB = P_of(A[:3, :3]), P_of(B[:3, :3])
        M[3 * k:3 * k + 3] = skew(PA + PB)
        y[3 * k:3 * k + 3] = 2.0 * (PB - PA)
    p, *_ = np.linalg.lstsq(M, y, rcond=None)
    nrm = float(np.linalg.norm(p))
    if nrm < 1e-14:
        return np.eye(3)
    return rod(p / nrm, 2.0 * np.arctan(nrm / 2.0))


def solve_t_given_R(pairs, R_X):
    E, y = [], []
    for A, B in pairs:
        E.append(A[:3, :3] - np.eye(3))
        y.append(R_X @ B[:3, 3] - A[:3, 3])
    E, y = np.array(E).reshape(-1, 3), np.array(y).reshape(-1)
    t, *_ = np.linalg.lstsq(E, y, rcond=None)
    return t, E


R_tsai = solve_rot_tsai(list(zip(A_clean, B_clean)))
t_tsai, E_clean = solve_t_given_R(list(zip(A_clean, B_clean)), R_tsai)
print('')
print('[4] 解法 1：Tsai-Lenz（旋转用 skew(P_A+P_B) P\'_X = 2(P_B-P_A)，平移用堆叠最小二乘）')
print('    旋转误差 = %.3e 度 ，平移误差 = %.3e m' % (rot_err_deg(R_tsai, R_X_true),
                                                np.linalg.norm(t_tsai - t_X_true)))
print('    X 误差（Frobenius）= %.3e' % np.abs(mk_T(R_tsai, t_tsai) - T_X_true).max())
err_tsai = float(np.abs(mk_T(R_tsai, t_tsai) - T_X_true).max())
assert err_tsai < 1e-8
assert rot_err_deg(R_tsai, R_X_true) < 1e-9
assert np.linalg.norm(t_tsai - t_X_true) < 1e-9

# ============================================================ [5] 解法 2：Park-Martin
def solve_rot_park(pairs):
    # M = sum beta alpha^T （alpha = log R_A，beta = log R_B）
    # 目标是 max tr(R M) over SO(3)，解是 R = V D U^T ，D = diag(1,1,det(V U^T))
    M = np.zeros((3, 3))
    for A, B in pairs:
        M += np.outer(so3_log(B[:3, :3]), so3_log(A[:3, :3]))
    U, _, Vt = np.linalg.svd(M)
    V = Vt.T
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(V @ U.T))])
    return V @ D @ U.T


R_park = solve_rot_park(list(zip(A_clean, B_clean)))
t_park, _ = solve_t_given_R(list(zip(A_clean, B_clean)), R_park)
print('')
print('[5] 解法 2：Park-Martin（R_X = argmin Σ ||R log(B_i) - log(A_i)||²，用 SVD 投影）')
print('    旋转误差 = %.3e 度 ，平移误差 = %.3e m' % (rot_err_deg(R_park, R_X_true),
                                                np.linalg.norm(t_park - t_X_true)))
err_park = float(np.abs(mk_T(R_park, t_park) - T_X_true).max())
print('    X 误差（Frobenius）= %.3e' % err_park)
print('    与 Tsai-Lenz 的差：ΔR = %.3e 度 ，Δt = %.3e m'
      % (rot_err_deg(R_park, R_tsai), np.linalg.norm(t_park - t_tsai)))
assert err_park < 1e-8
assert rot_err_deg(R_park, R_X_true) < 1e-9

# ============================================================ [6] 解法 3：Kronecker
def solve_kronecker(pairs):
    K = []
    for A, B in pairs:
        K.append(np.kron(np.eye(4), A) - np.kron(B.T, np.eye(4)))
    K = np.array(K).reshape(-1, 16)
    _, sv, Vt = np.linalg.svd(K)
    x = Vt[-1].reshape(4, 4, order='F')
    if abs(x[3, 3]) < 1e-12:
        return None, sv, 0
    x = x / x[3, 3]
    n_null = int((sv < sv[0] * 1e-9).sum())
    return x, sv, n_null


X_kron, sv_kron, n_null = solve_kronecker(list(zip(A_clean, B_clean)))
print('')
print('[6] 解法 3：Kronecker 全量线性（(I (x) A - B^T (x) I) vec(X) = 0，vec 列优先）')
print('    K 的形状 = %d x 16 ，奇异值（前 4 个与后 6 个）= %s ... %s'
      % (16 * len(A_clean), np.round(sv_kron[:4], 4), np.round(sv_kron[-6:], 6)))
print('    零空间维数 = %d （好数据应为 1）' % n_null)
print('    解出的 X 最后一行 =', np.round(X_kron[3], 9), ' （应为 [0, 0, 0, 1]）')
err_kron = float(np.abs(X_kron - T_X_true).max())
print('    X 误差（Frobenius）= %.3e' % err_kron)
print('    det(R) = %.12f' % np.linalg.det(X_kron[:3, :3]))
assert err_kron < 1e-8
assert n_null == 1

# ============================================================ [7] 六个数字（§11.6）
def six_numbers(T_bg_list, T_ct_list, T_X, tag=''):
    pairs = list(zip(*build_pairs(T_bg_list, T_ct_list)))
    R_X, t_X = T_X[:3, :3], T_X[:3, 3]

    # 数字 1：m_eff 与 theta_min（相邻对，剔除纯平移）
    thetas = [rot_angle_deg(A[:3, :3]) for A, B in pairs]
    eff = [k for k, th in enumerate(thetas) if th >= 1.0]
    m_eff = len(eff)
    theta_min = min([thetas[k] for k in eff]) if eff else 0.0

    # 数字 2：kappa
    if m_eff:
        N = np.zeros((3, 3))
        for k in eff:
            n = so3_log(pairs[k][0][:3, :3])
            n = n / (np.linalg.norm(n) + 1e-300)
            N += np.outer(n, n)
        lam_max = float(np.linalg.eigvalsh(N).max())
        kappa = max(0.0, 1.0 - lam_max / m_eff)
    else:
        N, lam_max, kappa = np.zeros((3, 3)), 0.0, 0.0

    # 数字 3：sigma_min(E) 与预测精度
    if m_eff:
        E = np.array([pairs[k][0][:3, :3] - np.eye(3) for k in eff]).reshape(-1, 3)
        sv = np.linalg.svd(E, compute_uv=False)
        sigma_min = float(sv[-1])
        EtE_inv = np.linalg.pinv(E.T @ E)
    else:
        # 没有任何有效运动对：E 是空矩阵，sigma_min 无从定义，记 0
        E, sv, sigma_min = np.zeros((0, 3)), np.zeros(3), 0.0
        EtE_inv = np.zeros((3, 3))
    # 等效噪声 epsilon（用真值算残差项的每轴标准差）
    if m_eff:
        res_t = np.array([pairs[k][0][:3, :3] @ t_X + pairs[k][0][:3, 3]
                          - R_X @ pairs[k][1][:3, 3] - t_X for k in eff])
        eps = float(np.sqrt((res_t ** 2).mean()))
    else:
        eps = 0.0
    pred = eps * float(np.sqrt(np.trace(EtE_inv)))
    pred_iso = np.sqrt(3.0) * eps / sigma_min if sigma_min > 0 else 0.0

    # 数字 4：逐对残差
    r_rot = np.array([rot_err_deg(pairs[k][0][:3, :3] @ R_X,
                                  R_X @ pairs[k][1][:3, :3]) for k in range(len(pairs))])
    r_t = np.array([np.linalg.norm(pairs[k][0][:3, :3] @ t_X + pairs[k][0][:3, 3]
                                   - R_X @ pairs[k][1][:3, 3] - t_X)
                    for k in range(len(pairs))])

    # 数字 5：标定板在基座下的一致性（逐帧）
    T_bt = [T_bg @ T_X @ T_ct for T_bg, T_ct in zip(T_bg_list, T_ct_list)]
    t_mean = np.mean([T[:3, 3] for T in T_bt], axis=0)
    cons_t = np.array([np.linalg.norm(T[:3, 3] - t_mean) for T in T_bt])
    cons_r = np.array([rot_err_deg(T[:3, :3], T_bt[0][:3, :3]) for T in T_bt])

    # 数字 6：det(R_X) 与 ||t_X||
    det_R = float(np.linalg.det(R_X))
    norm_t = float(np.linalg.norm(t_X))
    return dict(m_eff=m_eff, theta_min=theta_min, kappa=kappa, sigma_min=sigma_min,
                eps=eps, pred=pred, pred_iso=pred_iso, r_rot=r_rot, r_t=r_t,
                cons_t=cons_t, cons_r=cons_r, det_R=det_R, norm_t=norm_t,
                thetas=np.array(thetas), sv=sv)


S_clean = six_numbers(T_bg_list, T_ct_clean, T_X_true)
print('')
print('[7] 六个必须报出来的数字（第 11 章 §11.6），无噪声数据')
print('    数字 1  m_eff = %d （要求 >= 8） ，theta_min = %.3f° （要求 >= 15°）'
      % (S_clean['m_eff'], S_clean['theta_min']))
print('            相邻对转角 =', np.round(S_clean['thetas'], 1))
print('    数字 2  kappa = %.6f （要求 >= 0.30，0.45 以上更好） ，lambda_max(N) = %.4f'
      % (S_clean['kappa'], S_clean['m_eff'] * (1.0 - S_clean['kappa'])))
print('    数字 3  sigma_min(E) = %.6f ，E 的奇异值 = %s'
      % (S_clean['sigma_min'], np.round(S_clean['sv'], 6)))
print('            等效噪声 epsilon = %.3e m ，预测 ||dt_X|| = %.3e m'
      % (S_clean['eps'], S_clean['pred']))
print('            （各向同性近似 sqrt(3) eps / sigma_min = %.3e m）' % S_clean['pred_iso'])
print('    数字 4  逐对残差：rot median %.3e° / max %.3e° ，t median %.3e m / max %.3e m'
      % (np.median(S_clean['r_rot']), S_clean['r_rot'].max(),
         np.median(S_clean['r_t']), S_clean['r_t'].max()))
print('    数字 5  靶标在基座下的一致性：max 平移差 %.3e m ，max 旋转差 %.3e°'
      % (S_clean['cons_t'].max(), S_clean['cons_r'].max()))
print('    数字 6  det(R_X) = %.12f （必须 +1） ，||t_X|| = %.6f m （真值 %.6f）'
      % (S_clean['det_R'], S_clean['norm_t'], np.linalg.norm(t_X_true)))
assert S_clean['m_eff'] == 12
assert S_clean['theta_min'] >= 15.0
assert S_clean['cons_t'].max() < 1e-10
assert abs(S_clean['det_R'] - 1.0) < 1e-12

# ============================================================ [8] 加噪：sigma_min(E) 定律
SIG_ROBOT_R = np.deg2rad(0.02)
SIG_ROBOT_T = 0.05e-3
SIG_TARGET_R = np.deg2rad(0.02)
SIG_TARGET_T = 0.20e-3
rng_n = np.random.RandomState(4242)


def noisy(T, sr, st, rng):
    dR = rodv(rng.randn(3) * sr)
    Tn = np.eye(4)
    Tn[:3, :3] = dR @ T[:3, :3]
    Tn[:3, 3] = T[:3, 3] + rng.randn(3) * st
    return Tn


N_MC = 300
dts, Rerrs = [], []
for _ in range(N_MC):
    Tbg_n = [noisy(T, SIG_ROBOT_R, SIG_ROBOT_T, rng_n) for T in T_bg_list]
    Tct_n = [noisy(T, SIG_TARGET_R, SIG_TARGET_T, rng_n) for T in T_ct_clean]
    A_n, B_n = build_pairs(Tbg_n, Tct_n)
    Rr = solve_rot_park(list(zip(A_n, B_n)))
    tt, _ = solve_t_given_R(list(zip(A_n, B_n)), Rr)
    dts.append(np.linalg.norm(tt - t_X_true))
    Rerrs.append(rot_err_deg(Rr, R_X_true))
dts, Rerrs = np.array(dts), np.array(Rerrs)
rms_dt = float(np.sqrt((dts ** 2).mean()))
S_noisy = six_numbers(Tbg_n, Tct_n, mk_T(Rr, tt))
print('')
print('[8] 加噪后的精度：验证第 11 章 §11.5 的 sigma_min(E) 定律')
print('    噪声：机器人旋转 sigma = %.2f° ，平移 sigma = %.3f mm'
      % (np.rad2deg(SIG_ROBOT_R), 1e3 * SIG_ROBOT_T))
print('          靶标 旋转 sigma = %.2f° ，平移 sigma = %.3f mm'
      % (np.rad2deg(SIG_TARGET_R), 1e3 * SIG_TARGET_T))
print('    %d 次蒙特卡洛（同一批位姿、不同噪声实现）' % N_MC)
print('    实测 RMS||dt_X|| = %.4f mm ，RMS 旋转误差 = %.5f°'
      % (1e3 * rms_dt, float(np.sqrt((Rerrs ** 2).mean()))))
print('    用真值算的 epsilon = %.4f mm' % (1e3 * S_noisy['eps']))
print('    预测 ||dt_X|| = eps * sqrt(tr((E^T E)^-1)) = %.4f mm' % (1e3 * S_noisy['pred']))
print('    各向同性近似 sqrt(3) eps / sigma_min(E)   = %.4f mm' % (1e3 * S_noisy['pred_iso']))
print('    实测 / 预测 = %.3f （在 2 倍以内就算定律成立）' % (rms_dt / S_noisy['pred']))
print('    注意噪声下的六个数字：m_eff = %d ，theta_min = %.3f° ，kappa = %.6f ，'
      'sigma_min(E) = %.6f' % (S_noisy['m_eff'], S_noisy['theta_min'],
                               S_noisy['kappa'], S_noisy['sigma_min']))
print('    噪声下逐对残差：rot median %.4f° / max %.4f° ，t median %.4f mm / max %.4f mm'
      % (np.median(S_noisy['r_rot']), S_noisy['r_rot'].max(),
         1e3 * np.median(S_noisy['r_t']), 1e3 * S_noisy['r_t'].max()))
print('    噪声下靶标一致性：max 平移差 %.4f mm ，max 旋转差 %.4f°'
      % (1e3 * S_noisy['cons_t'].max(), S_noisy['cons_r'].max()))
assert 0.4 < rms_dt / S_noisy['pred'] < 2.5
assert rms_dt > 1e-5

# ============================================================ [9] 退化 1：共轴
def coaxal_poses(n):
    """绕【相机自身光轴】的纯滚转：相机位置与光轴都不动，画面只是转了个角度。

    怎么构造：相机姿态 = R_g0 @ R_X ，想绕它自己的 z 轴转 th ，就是右乘 Rz(th)：
        R_cam(th) = R_cam(0) @ Rz(th) = R_g0 @ R_X @ Rz(th)
    再由 T_b<-g = T_b<-c X^-1 反解出手爪姿态：
        R_bg(th) = R_g0 @ R_X @ Rz(th) @ R_X^T
    位置同理要补：t_bg(th) = CAM_NOM - R_bg(th) t_X ，这样【相机】位置不变。

    两个用意：
    (1) 相机光轴在基座系里完全不动、位置也不动，靶标一直稳稳在画面中心，
        这是真实机器人会做的动作（末端绕自身 z 轴滚转）；
    (2) 相邻两帧的相对旋转 = R_X Rz(-th_j) Rz(th_i) R_X^T ，旋转轴恒为
        R_X @ [0,0,1] ；转角取 360°/13 的整数倍，于是 12 个相邻对的转角
        【全部相等】—— theta_min 这一项看着完全正常，只有 kappa 会报警。
    """
    out = []
    step = 2.0 * np.pi / n
    for k in range(n):
        R_cam = R_g0 @ R_X_true @ rod([0.0, 0.0, 1.0], step * k)
        R_bg = R_cam @ R_X_true.T
        # 位置也要跟着补：让【相机】始终停在 CAM_NOM，而不是手爪停在原地
        out.append(mk_T(R_bg, CAM_NOM - R_bg @ t_X_true))
    return out


T_bg_coax = coaxal_poses(N_POSE)
T_ct_coax = [inv_T(T_X_true) @ inv_T(T) @ T_bt_true for T in T_bg_coax]
A_cx, B_cx = build_pairs(T_bg_coax, T_ct_coax)
R_cx = solve_rot_park(list(zip(A_cx, B_cx)))
t_cx, _ = solve_t_given_R(list(zip(A_cx, B_cx)), R_cx)
S_coax = six_numbers(T_bg_coax, T_ct_coax, mk_T(R_cx, t_cx))
print('')
print('[9] 退化复现 1：所有运动绕【同一个轴】（共轴）')
print('    构造：末端绕相机光轴滚转 0°、27.7°、55.4° … （相机位置与光轴都不动，'
      '靶标始终在画面中心）')
print('    数字 1  m_eff = %d ，theta_min = %.3f° （这一项【看着很正常】）'
      % (S_coax['m_eff'], S_coax['theta_min']))
print('    数字 2  kappa = %.6f  <<<<<< 报警（要求 >= 0.30）'
      % S_coax['kappa'])
print('            这就是「轴聚簇」：N = sum n n^T 退化成一个秩 1 矩阵，'
      'lambda_max(N) -> m_eff')
print('    数字 3  sigma_min(E) = %.6f （好数据是 %.6f）'
      % (S_coax['sigma_min'], S_clean['sigma_min']))
print('    数字 4  逐对残差：rot max %.3e° ，t max %.3e m （【残差依然很小】）'
      % (S_coax['r_rot'].max(), S_coax['r_t'].max()))
print('    数字 6  det = %.12f ，||t_X|| = %.6f m （真值 %.6f）'
      % (S_coax['det_R'], S_coax['norm_t'], np.linalg.norm(t_X_true)))
print('    旋转误差 = %.4f° ，平移误差 = %.4f mm'
      % (rot_err_deg(R_cx, R_X_true), 1e3 * np.linalg.norm(t_cx - t_X_true)))
d_ax = so3_log(R_cx @ R_X_true.T)
ax_ax = d_ax / np.linalg.norm(d_ax)
ax_true = R_X_true[:, 2]
ang_ax = np.rad2deg(np.arccos(np.clip(abs(float(ax_ax @ ax_true)), -1.0, 1.0)))
print('    检验：R_solved R_X^T 的转轴 = [%.4f, %.4f, %.4f] ，与 R_X 的光轴（第三列）'
      % tuple(ax_ax))
print('          夹角 = %.2e° （= 0，说明解只差一个【绕光轴的滚转】），这个滚转角 = %.4f°'
      % (ang_ax, np.rad2deg(np.linalg.norm(d_ax))))
print('    ⇒ 共轴时旋转【沿着那个轴】是对的，但绕轴的转角完全不可辨识：')
print('      R_X 与 (绕该轴任意转角的 R_X) 给出几乎相同的 A、B。')
assert all(visible(T)[0] for T in T_bg_coax)
assert abs(S_coax['theta_min'] - 360.0 / N_POSE) < 1e-6
assert S_coax['kappa'] < 0.05
assert ang_ax < 1e-6

# 补充：共轴数据的 Kronecker 零空间维数（健康数据是 1），
#       以及「自由方向」到底是哪几个 —— 这决定了重采数据之外还有没有别的出路。
K_cx = np.vstack([np.kron(np.eye(4), a) - np.kron(b.T, np.eye(4))
                  for a, b in zip(A_cx, B_cx)])
sv_cx = np.linalg.svd(K_cx, compute_uv=False)
ns_cx = int((sv_cx < 1e-9 * sv_cx[0]).sum())
print('    补充：Kronecker 零空间维数 = %d （健康数据是 %d）' % (ns_cx, n_null))
print('          自由方向 1（3 维）：绕【相机自身 z 轴】任意滚转 —— 由 R_X 的第三列张成')
n_cam = np.array([0.0, 0.0, 1.0])
for dg in [0.0, 30.0, 95.7267, 180.0]:
    Xp = mk_T(R_X_true @ rod(n_cam, np.radians(dg)), t_X_true)
    r = max(np.abs(a @ Xp - Xp @ b).max() for a, b in zip(A_cx, B_cx))
    assert r < 1e-9
    print('            X\' = X @ Rz(%8.4f°) ：max|AX\'-X\'B| = %.3e' % (dg, r))
ax_cam = R_X_true @ n_cam
Xp = mk_T(R_X_true, t_X_true + 0.37 * ax_cam)
r_ax = max(np.abs(a @ Xp - Xp @ b).max() for a, b in zip(A_cx, B_cx))
Xp = mk_T(R_X_true, t_X_true + 0.37 * np.array([1.0, 0.0, 0.0]))
r_perp = max(np.abs(a @ Xp - Xp @ b).max() for a, b in zip(A_cx, B_cx))
print('          自由方向 2（1 维）：沿【光轴】平移 0.37 m —— max|AX\'-X\'B| = %.3e' % r_ax)
print('          对照：沿【垂直光轴】平移 0.37 m —— max|AX\'-X\'B| = %.3e （被方程抓住）' % r_perp)
assert r_ax < 1e-9
assert r_perp > 1e-3
assert ns_cx == 6
print('          ⇒ 几何上的自由方向共 4 维；线性零空间多出的 2 维是【非刚体】的方向，')
print('            所以 Kronecker 解法在共轴数据上取最小奇异向量同样会错。')


# 分水岭实验：相机在运动中【横向平移】能不能把「绕光轴滚转」钉住？
# 判据：t_B 是否有垂直于公共轴的分量。t_B = 0 时滚转是【精确】不可辨识的。
def coaxal_with_lateral(lat):
    Tb = []
    for k in range(N_POSE):
        R_cam = R_g0 @ R_X_true @ rod([0.0, 0.0, 1.0], 2.0 * np.pi / N_POSE * k)
        R_bg = R_cam @ R_X_true.T
        off = lat * np.array([np.cos(2.0 * np.pi / N_POSE * k),
                              np.sin(2.0 * np.pi / N_POSE * k), 0.0])
        Tb.append(mk_T(R_bg, CAM_NOM + off - R_bg @ t_X_true))
    Tc = [inv_T(T_X_true) @ inv_T(T) @ T_bt_true for T in Tb]
    return build_pairs(Tb, Tc)


print('          分水岭：相机在运动中【横向平移】多少，才能把绕光轴的滚转钉住？')
res_lat = []
for lat in [0.0, 0.001, 0.01, 0.05]:
    Aa, Bb = coaxal_with_lateral(lat)
    Xp = mk_T(R_X_true @ rod([0.0, 0.0, 1.0], np.radians(95.7267)), t_X_true)
    r = max(np.abs(a @ Xp - Xp @ b).max() for a, b in zip(Aa, Bb))
    res_lat.append((lat, max(np.linalg.norm(b[:3, 3]) for b in Bb), r))
    print('            横向偏移 %.3f m ：max||t_B|| = %.4e m ，滚转 95.7° 的残差 = %.3e'
          % (lat, res_lat[-1][1], r))
assert res_lat[0][2] < 1e-9          # 横向不动：滚转完全不可辨识
assert res_lat[1][2] > 1e-5          # 横向动 1 mm：立刻被钉住
assert res_lat[3][2] > res_lat[1][2]  # 横向动得越多，钉得越死
print('            ⇒ 共轴数据「能不能救」的分水岭：相机有没有【垂直公共轴的平移】。')

# ============================================================ [10] 退化 2：纯平移
T_bg_flat = []
rng_f = np.random.RandomState(77)
for k in range(N_POSE):
    T_bg_flat.append(mk_T(R_g0, t_g0 + np.array([rng_f.uniform(-0.07, 0.07),
                                                 rng_f.uniform(-0.07, 0.07), 0.0])))
T_ct_flat = [inv_T(T_X_true) @ inv_T(T) @ T_bt_true for T in T_bg_flat]
A_fl, B_fl = build_pairs(T_bg_flat, T_ct_flat)
thetas_fl = np.array([rot_angle_deg(A[:3, :3]) for A in A_fl])
S_flat = six_numbers(T_bg_flat, T_ct_flat, T_X_true)
print('')
print('[10] 退化复现 2：纯平移（机器人只平移，不转）')
print('     相邻对转角全部 = %.3e° （机器精度下的「零」）' % thetas_fl.max())
print('     数字 1  m_eff = %d  <<<<<< 报警：一个有效运动对都没有' % S_flat['m_eff'])
print('     数字 2  kappa = %.6f （m_eff = 0，无从定义）' % S_flat['kappa'])
print('     ⇒ 纯平移时 X 的旋转部分【完全不可辨识】：')
print('       因为 A = I，方程退化成 (I)X = X B，要求 B = I，对 X 无任何约束。')
assert S_flat['m_eff'] == 0
assert thetas_fl.max() < 1e-9
assert S_flat['sigma_min'] == 0.0
assert S_flat['pred'] == 0.0

# ============================================================ [11] 退化 3：单位错
T_ct_mm = [T.copy() for T in T_ct_clean]
for T in T_ct_mm:
    T[:3, 3] = T[:3, 3] * 1000.0        # 把靶标平移当成「毫米」用了
A_mm, B_mm = build_pairs(T_bg_list, T_ct_mm)
R_mm = solve_rot_park(list(zip(A_mm, B_mm)))
t_mm, _ = solve_t_given_R(list(zip(A_mm, B_mm)), R_mm)
S_mm = six_numbers(T_bg_list, T_ct_mm, mk_T(R_mm, t_mm))
print('')
print('[11] 退化复现 3：单位错（靶标平移按毫米记，机器人按米记）')
print('     数字 6  ||t_X|| = %.4f m （真值 %.4f m ，差 %.0f 倍）'
      % (S_mm['norm_t'], np.linalg.norm(t_X_true),
         S_mm['norm_t'] / np.linalg.norm(t_X_true)))
print('     旋转误差 = %.6f° （【旋转不受影响】—— 单位错只打平移）'
      % rot_err_deg(R_mm, R_X_true))
print('     数字 4  逐对残差：t max %.3e m （比真值 0.0954 m 大三个数量级）' % S_mm['r_t'].max())
print('     数字 5  靶标一致性：max 平移差 %.3e m' % S_mm['cons_t'].max())
print('     ⇒ 单位错是【唯一能被数字 6 立刻抓住】的错误：'
      'det 还是 +1，旋转还是对的，')
print('       但 ||t_X|| 大了三个数量级 —— 而相机显然不可能装在 %.0f m 外。'
      % S_mm['norm_t'])
assert S_mm['norm_t'] > 50.0 * S_clean['norm_t']
assert rot_err_deg(R_mm, R_X_true) < 1e-6
assert S_mm['cons_t'].max() > 1.0

# ============================================================ [12] 坏帧定位
T_bg_bad = list(T_bg_list)
BAD = 6
T_bg_bad[BAD] = T_bg_bad[BAD].copy()
T_bg_bad[BAD][:3, :3] = rod([0.2, 0.9, -0.3], np.deg2rad(1.2)) @ T_bg_bad[BAD][:3, :3]
T_bg_bad[BAD][:3, 3] = T_bg_bad[BAD][:3, 3] + np.array([0.004, -0.003, 0.002])
# 关键：靶标位姿是【另一条独立测量链】出来的（相机拍靶标），
# 机器人位姿写错了，靶标位姿不会跟着一起错。所以这里沿用干净的 T_ct。
T_ct_bad = list(T_ct_clean)
A_bd, B_bd = build_pairs(T_bg_bad, T_ct_bad)
R_bd = solve_rot_park(list(zip(A_bd, B_bd)))
t_bd, _ = solve_t_given_R(list(zip(A_bd, B_bd)), R_bd)
S_bd = six_numbers(T_bg_bad, T_ct_bad, mk_T(R_bd, t_bd))
ratio_rot = S_bd['r_rot'].max() / max(np.median(S_bd['r_rot']), 1e-300)
ratio_t = S_bd['r_t'].max() / max(np.median(S_bd['r_t']), 1e-300)
print('')
print('[12] 坏帧定位：把第 %d 帧的机器人位姿改坏（1.2° + 5 mm）' % BAD)
print('     （靶标位姿来自另一条独立测量链，不跟着一起坏）')
print('     数字 4（逐对残差）：rot median %.3e° / max %.3e° ，比值 %.2f'
      % (np.median(S_bd['r_rot']), S_bd['r_rot'].max(), ratio_rot))
print('                         t  median %.3e m / max %.3e m ，比值 %.2f'
      % (np.median(S_bd['r_t']), S_bd['r_t'].max(), ratio_t))
print('     ⇒ 比值检查【会报警】（%.2f > 5），但它只是「探测器」不是「定位器」：'
      % ratio_rot)
print('       它告诉你「这批数据里有坏帧」，还要靠人先拍一个阈值，也不说是哪一帧。')
print('     数字 5（靶标一致性，逐帧）的平移差（mm）：')
print('        ', np.round(1e3 * S_bd['cons_t'], 3))
print('        argmax = 第 %d 帧  <<<<<< 正是被改坏的那一帧' % int(np.argmax(S_bd['cons_t'])))
print('     旋转差（度）：', np.round(S_bd['cons_r'], 4))
print('     ⇒ 数字 5 是【逐帧】的，一个坏帧会直接把它自己暴露出来。')
assert int(np.argmax(S_bd['cons_t'])) == BAD
assert ratio_rot > 5.0
assert ratio_t < ratio_rot
assert S_bd['cons_r'][BAD] > 1.0

# ============================================================ [13] 断言汇总
print('')
print('[13] 断言汇总：把全章结论换一条代码路径再走一遍')
import ast
import io
import os

print('  (1) A X = X B 的残差（真值 X ，无噪声）= %.3e' % res_eq)
assert res_eq < 1e-12

d_sol = max(rot_err_deg(R_tsai, R_park), rot_err_deg(R_tsai, X_kron[:3, :3]))
d_sol = max(d_sol, rot_err_deg(R_park, X_kron[:3, :3]))
print('  (2) 三种经典解法两两一致：dR <= %.3e 度' % d_sol)
assert d_sol < 1e-6

print('  (3) Kronecker 矩阵的零空间维数 = %d（好数据必须为 1）' % n_null)
assert n_null == 1

print('  (4) 排序优化：kappa %.6f -> %.6f（只换顺序，不动集合）'
      % (kappa_fps, kappa_order))
assert kappa_order > kappa_fps
assert S_clean['theta_min'] >= 15.0

print('  (5) sigma_min(E) 定律：实测/预测 = %.3f（1 附近）' % (rms_dt / S_noisy['pred']))
assert 0.4 < rms_dt / S_noisy['pred'] < 2.5

print('  (6) 共轴退化：kappa = %.6f（< 0.05），theta_min = %.2f°（>= 15，看着正常）'
      % (S_coax['kappa'], S_coax['theta_min']))
assert S_coax['kappa'] < 0.05
assert S_coax['theta_min'] >= 15.0

print('  (7) 纯平移退化：m_eff = %d（= 0，一个有效运动对都没有）' % S_flat['m_eff'])
assert S_flat['m_eff'] == 0

print('  (8) 单位错：||t_X|| 放大 %.0f 倍，而旋转误差只有 %.3e 度'
      % (S_mm['norm_t'] / np.linalg.norm(t_X_true), rot_err_deg(R_mm, R_X_true)))
assert S_mm['norm_t'] > 50.0 * S_clean['norm_t']
assert rot_err_deg(R_mm, R_X_true) < 1e-6

print('  (9) 坏帧第 %d 帧：比值检查报警（%.2f > 5），靶标一致性的 argmax = 第 %d 帧'
      % (BAD, ratio_rot, int(np.argmax(S_bd['cons_t']))))
assert int(np.argmax(S_bd['cons_t'])) == BAD
assert ratio_rot > 5.0

need = ['m_eff', 'theta_min', 'kappa', 'sigma_min', 'r_rot', 'r_t',
        'cons_t', 'cons_r', 'det_R', 'norm_t']
missing = [k for k in need if k not in S_clean]
print('  (10) 六个数字（%d 个字段）都算出来了，缺失 = %s' % (len(need), missing))
assert not missing

# (11)(12) 方向反演的三种情况：两条都反【不变】，只反一条【错】
A_inv = [inv_T(A) for A in A_clean]
B_inv = [inv_T(B) for B in B_clean]
R_bi = solve_rot_park(list(zip(A_inv, B_inv)))
t_bi, _ = solve_t_given_R(list(zip(A_inv, B_inv)), R_bi)
d_bi = rot_err_deg(R_bi, R_X_true)
print('  (11) A、B 两条【都】取逆：旋转误差 = %.3e 度（方程对同时反演不变）' % d_bi)
assert d_bi < 1e-9

R_one = solve_rot_park(list(zip(A_inv, B_clean)))
t_one, _ = solve_t_given_R(list(zip(A_inv, B_clean)), R_one)
d_one = rot_err_deg(R_one, R_X_true)
print('  (12) 只把 A 取逆、B 不动：旋转误差 = %.4f 度（>= 1 度，静默错掉）' % d_one)
assert d_one > 1.0

src = io.open(os.path.abspath(__file__), encoding='utf-8').read()
n_assert = sum(1 for nd in ast.walk(ast.parse(src)) if isinstance(nd, ast.Assert))
print('')
print('全部断言通过。共 %d 条。' % n_assert)

print('[PASS] 第 20 章全部自证通过')
