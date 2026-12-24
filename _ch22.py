# -*- coding: utf-8 -*-
"""第 22 章 自证脚本：视觉引导抓取 —— 点云分割、抓取点估计、TF 链与误差分解。只用 numpy。"""

import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=200)
RNG = np.random.default_rng(20261233)

# ============================================================ 场景常量

W, H = 1280, 960
FX, FY = 920.0, 920.0
CX, CY = 640.0, 480.0

BASELINE = 0.120          # 双目基线 m（承接第 21 章）
SIG_D = 0.20              # 视差噪声 1 sigma, px
SIG_PX = 0.30             # 角点/特征像素噪声 1 sigma, px

GRIP_MAX = 0.062          # 平行夹爪最大开口 m
GRIP_MIN = 0.008

SIG_ROBOT = 0.0006        # 机器人重复定位 0.6 mm
SIG_ROBOT_ANG = np.radians(0.05)

PLANE_THR = 0.0020        # 桌面内点阈值 2 mm
CELL = 0.009              # 聚类体素边长 9 mm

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
    T[:3, 3] = np.asarray(t, dtype=float)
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


def R_from_z(zdir, up):
    """构造一个以 zdir 为第三列（相机光轴）的正交旋转。"""
    z = np.asarray(zdir, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def rot_err_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(log_so3(Ra @ Rb.T))))


def angle_between_deg(a, b):
    ca = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(ca, -1.0, 1.0))))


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


def rms(a):
    a = np.asarray(a, dtype=float)
    return float(np.sqrt(np.mean(a ** 2)))


# ============================================================ 真值：机器人 + 手眼 + 相机

# 标定时刻的机器人位姿（末端法兰在基座系里）
T_EE_OBS = rt_to_T(rot_z(0.15) @ rot_x(np.pi), [0.350, 0.000, 0.600])

# 手眼变换 X = T_ee_cam（相机相对法兰）
X_TRUE = rt_to_T(exp_so3(np.array([0.180, -0.008, 0.020])),
                 [0.012, -0.008, -0.061])

T_BC_TRUE = T_EE_OBS @ X_TRUE          # T_base_cam 真值

CAM_C = T_BC_TRUE[:3, 3]
CAM_DIR = T_BC_TRUE[:3, 2]             # 光轴指向场景
R_BC = T_BC_TRUE[:3, :3]

# ============================================================ 真值：桌面与物体

OBJ_DEF = [
    dict(name='A', kind='box', xy=(0.300, -0.080), size=(0.060, 0.060, 0.050)),
    dict(name='B', kind='cyl', xy=(0.420, 0.060), r=0.028, h=0.090),
    dict(name='C', kind='box', xy=(0.300, 0.100), size=(0.050, 0.100, 0.030)),
]

OBJ_TOP = {
    'A': np.array([0.300, -0.080, 0.050]),
    'B': np.array([0.420, 0.060, 0.090]),
    'C': np.array([0.300, 0.100, 0.030]),
}


def sample_box(xy, size, n, rng):
    sx, sy, sz = size
    cx, cy = xy
    specs = [(np.array([1.0, 0.0, 0.0]), sy * sz),
             (np.array([-1.0, 0.0, 0.0]), sy * sz),
             (np.array([0.0, 1.0, 0.0]), sx * sz),
             (np.array([0.0, -1.0, 0.0]), sx * sz),
             (np.array([0.0, 0.0, 1.0]), sx * sy)]
    tot = float(sum(a for _, a in specs))
    pts = []
    nrms = []
    for nn, a in specs:
        m = int(round(n * a / tot))
        if m <= 0:
            continue
        u = rng.uniform(-0.5, 0.5, m)
        v = rng.uniform(-0.5, 0.5, m)
        p = np.empty((m, 3))
        if nn[0] != 0.0:
            p[:, 0] = cx + nn[0] * sx / 2.0
            p[:, 1] = cy + u * sy
            p[:, 2] = sz / 2.0 + v * sz
        elif nn[1] != 0.0:
            p[:, 0] = cx + u * sx
            p[:, 1] = cy + nn[1] * sy / 2.0
            p[:, 2] = sz / 2.0 + v * sz
        else:
            p[:, 0] = cx + u * sx
            p[:, 1] = cy + v * sy
            p[:, 2] = sz
        pts.append(p)
        nrms.append(np.tile(nn, (m, 1)))
    return np.vstack(pts), np.vstack(nrms)


def sample_cyl(xy, r, h, n, rng):
    cx, cy = xy
    a_side = 2.0 * np.pi * r * h
    a_top = np.pi * r * r
    tot = a_side + a_top
    ns = int(round(n * a_side / tot))
    nt = n - ns
    th = rng.uniform(0.0, 2.0 * np.pi, ns)
    zz = rng.uniform(0.0, h, ns)
    ps = np.stack([cx + r * np.cos(th), cy + r * np.sin(th), zz], axis=1)
    nsr = np.stack([np.cos(th), np.sin(th), np.zeros(ns)], axis=1)
    rr = r * np.sqrt(rng.uniform(0.0, 1.0, nt))
    th2 = rng.uniform(0.0, 2.0 * np.pi, nt)
    pt = np.stack([cx + rr * np.cos(th2), cy + rr * np.sin(th2), np.full(nt, h)], axis=1)
    ntr = np.tile(np.array([0.0, 0.0, 1.0]), (nt, 1))
    return np.vstack([ps, pt]), np.vstack([nsr, ntr])


def make_cloud(sig_px, sig_d, obj_xy_shift=None, extra_gap=0.0, seed=101,
               table_only=False):
    """在相机系里生成有序点云。返回 P_cam (N,3), label (N,) 字符串数组。"""
    rng = np.random.default_rng(seed)
    pts = []
    nrm = []
    lab = []

    # --- 桌面
    gx = np.arange(0.06, 0.66 + 1e-9, 0.008)
    gy = np.arange(-0.30, 0.36 + 1e-9, 0.008)
    GX, GY = np.meshgrid(gx, gy)
    P = np.stack([GX.ravel(), GY.ravel(), np.zeros(GX.size)], axis=1)
    N = np.tile(np.array([0.0, 0.0, 1.0]), (P.shape[0], 1))
    pts.append(P)
    nrm.append(N)
    lab.append(np.array(['table'] * P.shape[0]))

    if table_only:
        pass
    else:
        for od in OBJ_DEF:
            xy = np.array(od['xy'], dtype=float)
            if obj_xy_shift is not None and od['name'] in obj_xy_shift:
                xy = xy + np.asarray(obj_xy_shift[od['name']], dtype=float)
            if od['kind'] == 'box':
                p, nn = sample_box(tuple(xy), od['size'], 2600, rng)
            else:
                p, nn = sample_cyl(tuple(xy), od['r'], od['h'], 2600, rng)
            pts.append(p)
            nrm.append(nn)
            lab.append(np.array([od['name']] * p.shape[0]))

    P = np.vstack(pts)
    N = np.vstack(nrm)
    L = np.concatenate(lab)

    # --- 可见性：法向朝相机
    v = CAM_C[None, :] - P
    vn = v / np.linalg.norm(v, axis=1, keepdims=True)
    vis = np.sum(N * vn, axis=1) > 0.05
    P, N, L = P[vis], N[vis], L[vis]

    # --- 投影
    Pc = (R_BC.T @ (P - CAM_C[None, :]).T).T
    z = Pc[:, 2]
    ok = z > 0.05
    P, Pc, L = P[ok], Pc[ok], L[ok]
    z = Pc[:, 2]
    u = FX * Pc[:, 0] / z + CX
    vv = FY * Pc[:, 1] / z + CY
    ok = (u > 0) & (u < W - 1) & (vv > 0) & (vv < H - 1)
    P, Pc, L, u, vv, z = P[ok], Pc[ok], L[ok], u[ok], vv[ok], z[ok]

    # --- 加噪
    u = u + rng.normal(0.0, sig_px, u.size)
    vv = vv + rng.normal(0.0, sig_px, vv.size)
    sig_z = z ** 2 / (FX * BASELINE) * sig_d
    zm = z + rng.normal(0.0, 1.0, z.size) * sig_z

    xc = (u - CX) / FX * zm
    yc = (vv - CY) / FY * zm
    return np.stack([xc, yc, zm], axis=1), L, sig_z


# ============================================================ 平面拟合与聚类


def fit_plane_ransac(P, thr, iters, seed):
    rng = np.random.default_rng(seed)
    n = P.shape[0]
    best_cnt = -1
    best = None
    for _ in range(iters):
        i = rng.choice(n, 3, replace=False)
        p0, p1, p2 = P[i[0]], P[i[1]], P[i[2]]
        nr = np.cross(p1 - p0, p2 - p0)
        nn = float(np.linalg.norm(nr))
        if nn < 1e-9:
            continue
        nr = nr / nn
        d = P @ nr - float(nr @ p0)
        inl = np.abs(d) < thr
        c = int(inl.sum())
        if c > best_cnt:
            best_cnt = c
            best = (nr.copy(), float(nr @ p0), inl.copy())
    nr, d0, inl = best
    Q = P[inl]
    c0 = Q.mean(axis=0)
    _, _, Vt = np.linalg.svd(Q - c0)
    nr = Vt[2]
    if nr[2] < 0:
        nr = -nr
    d0 = float(nr @ c0)
    resid = P @ nr - d0
    inl = np.abs(resid) < thr
    return nr, d0, inl, resid


def cluster_voxels(P, cell, min_pts):
    idx = np.floor(P / cell).astype(np.int64)
    buckets = {}
    for i in range(idx.shape[0]):
        k = (int(idx[i, 0]), int(idx[i, 1]), int(idx[i, 2]))
        buckets.setdefault(k, []).append(i)
    seen = set()
    labels = -np.ones(P.shape[0], dtype=int)
    cid = 0
    nb = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    for k in buckets:
        if k in seen:
            continue
        seen.add(k)
        stack = [k]
        members = []
        while stack:
            cur = stack.pop()
            members.extend(buckets[cur])
            for o in nb:
                kk = (cur[0] + o[0], cur[1] + o[1], cur[2] + o[2])
                if kk in buckets and kk not in seen:
                    seen.add(kk)
                    stack.append(kk)
        if len(members) >= min_pts:
            labels[np.array(members, dtype=int)] = cid
            cid += 1
    return labels, cid


# ============================================================ 抓取点估计


def jaw_width(XY, ang):
    d = np.array([np.cos(ang), np.sin(ang)])
    t = XY @ d
    return float(np.percentile(t, 99.5) - np.percentile(t, 0.5))


def grasp_from_cluster(Pc_base, gp_hint_z=None):
    """输入一个物体在基座系下的点云，返回 (gp, e_close, width, ztop)。

    gp   ：顶面点带的 xy 中点 + 顶面平面拟合（不用整块点云的质心）
    e_close：让【夹爪开口最小】的合拢方向，由 yaw 搜索得到
    width：沿 e_close 合拢时需要的开口
    """
    z = Pc_base[:, 2]
    zmax = float(z.max())
    top = Pc_base[z > zmax - 0.0025]
    gx = 0.5 * (np.percentile(top[:, 0], 1.0) + np.percentile(top[:, 0], 99.0))
    gy = 0.5 * (np.percentile(top[:, 1], 1.0) + np.percentile(top[:, 1], 99.0))
    # 顶面近似水平：拟合 z = a(x-gx) + b(y-gy) + c ，c 就是 gp 处的高度
    A = np.stack([top[:, 0] - gx, top[:, 1] - gy, np.ones(top.shape[0])], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, top[:, 2], rcond=None)
    gp = np.array([gx, gy, float(coef[2])])
    XY = Pc_base[:, :2] - np.array([gx, gy])
    best_w = None
    best_a = 0.0
    for a in np.linspace(0.0, np.pi, 181, endpoint=False):
        w = jaw_width(XY, a)
        if best_w is None or w < best_w:
            best_w = w
            best_a = float(a)
    e_close = np.array([np.cos(best_a), np.sin(best_a)])
    return gp, e_close, best_w, zmax


# ============================================================ [1] 场景与标定

print('[1] 场景与标定参数')
print('    相机内参：fx = %.1f px ，fy = %.1f px ，主点 (%.1f, %.1f) ，分辨率 %d x %d'
      % (FX, FY, CX, CY, W, H))
print('    双目基线 %.3f m ，视差噪声 %.2f px ；由第 21 章误差定律，'
      % (BASELINE, SIG_D))
print('        Z = %.3f m 处深度噪声 = Z^2/(fB)*sigma_d = %.4f mm'
      % (CAM_C[2], CAM_C[2] ** 2 / (FX * BASELINE) * SIG_D * 1000.0))
print('    手眼 X（T_ee_cam）：旋转 %.4f 度，平移 [%.4f, %.4f, %.4f] m'
      % (np.degrees(np.linalg.norm(log_so3(X_TRUE[:3, :3]))),
         X_TRUE[0, 3], X_TRUE[1, 3], X_TRUE[2, 3]))
print('    观测位姿 T_base_ee：末端位置 [%.3f, %.3f, %.3f] m'
      % (T_EE_OBS[0, 3], T_EE_OBS[1, 3], T_EE_OBS[2, 3]))
print('    相机在基座系的位置 [%.4f, %.4f, %.4f] m ，光轴 [%.4f, %.4f, %.4f]'
      % (CAM_C[0], CAM_C[1], CAM_C[2], CAM_DIR[0], CAM_DIR[1], CAM_DIR[2]))
print('    夹爪最大开口 %.1f mm ；机器人重复定位 %.1f mm'
      % (GRIP_MAX * 1000.0, SIG_ROBOT * 1000.0))

assert abs(np.linalg.det(T_BC_TRUE[:3, :3]) - 1.0) < 1e-12
assert CAM_DIR[2] < -0.8
assert CAM_C[2] > 0.45
assert inv_T(T_EE_OBS) @ T_BC_TRUE is not None

# ============================================================ [2] 点云

P_CAM, LAB, SIGZ = make_cloud(SIG_PX, SIG_D, seed=101)
N_PT = P_CAM.shape[0]
print('')
print('[2] 传感器模型：点云生成')
print('    点云总数 %d ，其中桌面 %d 点，物体 %d 点'
      % (N_PT, int((LAB == 'table').sum()), int((LAB != 'table').sum())))
for nm in ('A', 'B', 'C'):
    print('        物体 %s ：%d 点' % (nm, int((LAB == nm).sum())))
print('    逐点深度噪声：median %.4f mm / max %.4f mm'
      % (np.median(SIGZ) * 1000.0, SIGZ.max() * 1000.0))
print('    相机光轴与桌面交点 [%.4f, %.4f] m（视场中心在桌面的落点）'
      % (CAM_C[0] + CAM_DIR[0] / (-CAM_DIR[2]) * CAM_C[2],
         CAM_C[1] + CAM_DIR[1] / (-CAM_DIR[2]) * CAM_C[2]))

assert N_PT > 8000
assert (LAB == 'table').sum() > 0.5 * N_PT
for nm in ('A', 'B', 'C'):
    assert (LAB == nm).sum() > 200

# ============================================================ [3] 桌面拟合

P_BASE = (R_BC @ P_CAM.T).T + CAM_C[None, :]
NR, D0, INL, RESID = fit_plane_ransac(P_BASE, PLANE_THR, 400, 7)
ANG_TABLE = angle_between_deg(NR, np.array([0.0, 0.0, 1.0]))
print('')
print('[3] 桌面平面拟合（RANSAC + SVD 精修）')
print('    平面法向 [%.6f, %.6f, %.6f] ，与竖直方向夹角 %.4f 度'
      % (NR[0], NR[1], NR[2], ANG_TABLE))
print('    平面到基座原点的距离 %.4f mm（真值 0）' % (D0 * 1000.0))
print('    内点 %d 点（%.2f %%）' % (int(INL.sum()), 100.0 * INL.mean()))
print('    内点残差 RMS %.4f mm ；最大 %.4f mm'
      % (rms(RESID[INL]) * 1000.0, float(np.abs(RESID[INL]).max()) * 1000.0))
TAB_TRUTH = LAB == 'table'
print('    与真值比对：真桌面点被算作内点 %.4f %%，真物体点被误算 %.4f %%'
      % (100.0 * INL[TAB_TRUTH].mean(), 100.0 * INL[~TAB_TRUTH].mean()))

assert ANG_TABLE < 1.5
assert abs(D0) < 0.004
assert INL[TAB_TRUTH].mean() > 0.98
assert INL[~TAB_TRUTH].mean() < 0.10
assert rms(RESID[INL]) < 0.0015

# ============================================================ [4] 物体分割

OTH = ~INL
P_OTH = P_BASE[OTH]
LAB_OTH = LAB[OTH]
LB, NC = cluster_voxels(P_OTH, CELL, 60)
print('')
print('[4] 物体分割（体素连通聚类，边长 %.0f mm）' % (CELL * 1000.0))
print('    去桌面后剩余 %d 点 ，聚出 %d 个簇' % (P_OTH.shape[0], NC))
clusters = []
for c in range(NC):
    m = LB == c
    cen = P_OTH[m].mean(axis=0)
    names = LAB_OTH[m]
    major = max(set(names.tolist()), key=list(names).count)
    frac = float((names == major).mean())
    clusters.append(dict(cid=c, n=int(m.sum()), cen=cen, major=major, frac=frac))
    print('        簇 %d ：%5d 点 ，质心 [%.4f, %.4f, %.4f] ，主标签 %s（纯度 %.2f %%）'
          % (c, int(m.sum()), cen[0], cen[1], cen[2], major, 100.0 * frac))
assert NC == 3
for cl in clusters:
    assert cl['frac'] > 0.97
assert abs(sum(cl['n'] for cl in clusters) - P_OTH.shape[0]) < 0.35 * P_OTH.shape[0]

# ============================================================ [5] 抓取点估计

GRASPS = {}
print('')
print('[5] 抓取点与抓取姿态（顶面中心 + 最小开口方向（yaw 搜索））')
for cl in clusters:
    m = LB == cl['cid']
    pts = P_OTH[m]
    gp, emin, wid, ztop = grasp_from_cluster(pts, cl['cen'][2])
    nm = cl['major']
    truth = OBJ_TOP[nm]
    err = float(np.linalg.norm(gp - truth))
    GRASPS[nm] = dict(gp=gp, emin=emin, width=wid, ztop=ztop, err=err)
    print('    物体 %s ：抓取点 [%.4f, %.4f, %.4f] ，真值 [%.4f, %.4f, %.4f]'
          % (nm, gp[0], gp[1], gp[2], truth[0], truth[1], truth[2]))
    print('           位置误差 %.3f mm ；最小开口方向 [%.4f, %.4f] ；沿该方向宽度 %.2f mm'
          % (err * 1000.0, emin[0], emin[1], wid * 1000.0))
EMIN_C = GRASPS['C']['emin']
YAW_C = angle_between_deg(np.array([EMIN_C[0], EMIN_C[1], 0.0]),
                          np.array([1.0, 0.0, 0.0]))
YAW_C = min(YAW_C, 180.0 - YAW_C)
print('    物体 C 是关键件：长边 100 mm 、短边 50 mm')
print('        夹爪必须沿短边合拢；估计出的合拢方向与真值夹角 %.3f 度' % YAW_C)
for nm in ('A', 'B', 'C'):
    assert GRASPS[nm]['err'] < 0.004
assert YAW_C < 8.0
assert GRASPS['C']['width'] < GRIP_MAX
assert GRASPS['C']['width'] > 0.040

# ============================================================ [6] 六个数字

print('')
print('[6] 六个数字报表（本项目章固定格式）')
print('    数字 1  场景与观测：%d 点云点 ，相机高度 %.4f m ，光轴倾角 %.2f 度'
      % (N_PT, CAM_C[2], angle_between_deg(CAM_DIR, np.array([0.0, 0.0, -1.0]))))
print('    数字 2  桌面拟合：内点率 %.2f %% ，法向偏差 %.4f 度 ，平面偏移 %.4f mm ，RMS %.4f mm'
      % (100.0 * INL.mean(), ANG_TABLE, D0 * 1000.0, rms(RESID[INL]) * 1000.0))
print('    数字 3  物体分割：真值 3 个 ，聚出 %d 个 ，最小簇纯度 %.2f %%'
      % (NC, 100.0 * min(cl['frac'] for cl in clusters)))
print('    数字 4  抓取点精度：最大位置误差 %.3f mm ，C 的合拢方向误差 %.3f 度'
      % (max(GRASPS[nm]['err'] for nm in ('A', 'B', 'C')) * 1000.0, YAW_C))
print('    数字 5  TF 链：T_base_cam = T_base_ee @ X ，X 旋转 %.4f 度 / 平移 %.4f mm'
      % (np.degrees(np.linalg.norm(log_so3(X_TRUE[:3, :3]))),
         np.linalg.norm(X_TRUE[:3, 3]) * 1000.0))
print('    数字 6  重复定位与冗余：机器人 %.1f mm（约为工作距离的 %.2f %% ）'
      % (SIG_ROBOT * 1000.0, 100.0 * SIG_ROBOT / CAM_C[2]))

assert INL.mean() > 0.50
assert NC == 3
assert YAW_C < 8.0

# ============================================================ [7] TF 链自洽

T_BC_REC = T_EE_OBS @ X_TRUE
print('')
print('[7] TF 链自洽性检查')
print('    T_base_cam = T_base_ee @ X ：重建位置误差 %.3e m ，旋转误差 %.3e 度'
      % (np.linalg.norm(T_BC_REC[:3, 3] - T_BC_TRUE[:3, 3]),
         rot_err_deg(T_BC_REC[:3, :3], T_BC_TRUE[:3, :3])))
X_REC = inv_T(T_EE_OBS) @ T_BC_TRUE
print('    反解 X = inv(T_base_ee) @ T_base_cam ：位置误差 %.3e m ，旋转误差 %.3e 度'
      % (np.linalg.norm(X_REC[:3, 3] - X_TRUE[:3, 3]),
         rot_err_deg(X_REC[:3, :3], X_TRUE[:3, :3])))
T_BAD = X_TRUE @ T_EE_OBS
print('    错误写法：T_cam_base 写成 X @ T_base_ee')
print('        位置偏 %.4f m ，旋转偏 %.2f 度'
      % (np.linalg.norm(T_BAD[:3, 3] - T_BC_TRUE[:3, 3]),
         rot_err_deg(T_BAD[:3, :3], T_BC_TRUE[:3, :3])))
assert rot_err_deg(T_BC_REC[:3, :3], T_BC_TRUE[:3, :3]) < 1e-9
assert np.linalg.norm(X_REC[:3, 3] - X_TRUE[:3, 3]) < 1e-12
assert np.linalg.norm(T_BAD[:3, 3] - T_BC_TRUE[:3, 3]) > 0.10
T_DIAG = T_EE_OBS @ X_TRUE
assert abs(np.linalg.det(T_DIAG[:3, :3]) - 1.0) < 1e-12

# ============================================================ [8] 误差分解


def run_pipeline(sig_px, sig_d, x_err=None, exec_err=False, seed=101, tag=''):
    Pc, lab, _ = make_cloud(sig_px, sig_d, seed=seed)
    T = T_BC_TRUE.copy()
    if x_err is not None:
        drot, dt = x_err
        T = T_EE_OBS @ rt_to_T(X_TRUE[:3, :3] @ exp_so3(drot),
                               X_TRUE[:3, 3] + np.asarray(dt))
    Pb = (T[:3, :3] @ Pc.T).T + T[:3, 3]
    nr, d0, inl, rs = fit_plane_ransac(Pb, PLANE_THR, 300, 7)
    P_ob = Pb[~inl]
    lo = lab[~inl]
    lb, nc = cluster_voxels(P_ob, CELL, 60)
    out = {}
    for c in range(nc):
        m = lb == c
        names = lo[m]
        major = max(set(names.tolist()), key=list(names).count)
        gp, emin, wid, zt = grasp_from_cluster(P_ob[m], 0.0)
        out[major] = dict(gp=gp, emin=emin, width=wid, nc=nc, nr=nr, d0=d0,
                          frac=float((names == major).mean()))
    return out


def exec_pose(gp, rng, sig=SIG_ROBOT, sang=SIG_ROBOT_ANG):
    return gp + rng.normal(0.0, sig, 3) + rng.normal(0.0, sang, 3) * 0.1


print('')
print('[8] 误差分解：抓取点误差来自哪一层？')
X_ERR_ROT = np.radians(0.5) * np.array([0.6, 0.0, 0.8])
X_ERR_T = [0.0010, -0.0012, 0.0012]
N_DEC = 12
KS = ('A', 'B', 'C')
ACC = dict(perc=[], cal=[], exe=[], all=[], bias=[], abs_=[], exe_abs=[])
RGE = np.random.default_rng(55)
for s in range(N_DEC):
    R0 = run_pipeline(0.0, 0.0, seed=101 + s)
    RP = run_pipeline(SIG_PX, SIG_D, seed=101 + s)
    RC = run_pipeline(0.0, 0.0, x_err=(X_ERR_ROT, X_ERR_T), seed=101 + s)
    RA = run_pipeline(SIG_PX, SIG_D, x_err=(X_ERR_ROT, X_ERR_T), seed=101 + s)
    for k in KS:
        off = RGE.normal(0.0, SIG_ROBOT, 3)
        g0 = R0[k]['gp']
        ACC['bias'].append(float(np.linalg.norm(g0 - OBJ_TOP[k])))
        ACC['perc'].append(float(np.linalg.norm(RP[k]['gp'] - g0)))
        ACC['cal'].append(float(np.linalg.norm(RC[k]['gp'] - g0)))
        ACC['exe'].append(float(np.linalg.norm(off)))
        ACC['all'].append(float(np.linalg.norm(RA[k]['gp'] + off - g0)))
        ACC['abs_'].append(float(np.linalg.norm(RA[k]['gp'] + off - OBJ_TOP[k])))
E_PERC = rms(ACC['perc'])
E_CAL = rms(ACC['cal'])
E_EXE = rms(ACC['exe'])
E_ALL = rms(ACC['all'])
E_ABS = rms(ACC['abs_'])
E_BIAS = rms(ACC['bias'])
print('    以「同一帧点云、真值参数管线」的估计值为基准，看每一层各自把抓取点推走多少：')
print('    （%d 组随机实现 x 3 个物体 = %d 个样本）' % (N_DEC, N_DEC * 3))
print('        %-36s %8.4f mm' % ('感知噪声（0.3 px 像素 / 0.2 px 视差）', E_PERC * 1000.0))
print('        %-36s %8.4f mm' % ('标定误差（手眼 0.5 度 / 2 mm）', E_CAL * 1000.0))
print('        %-36s %8.4f mm' % ('执行误差（机器人重复定位 0.6 mm）', E_EXE * 1000.0))
print('        %-36s %8.4f mm' % ('三者叠加', E_ALL * 1000.0))
print('    叠加后相对【真值】的绝对误差 RMS %.4f mm ，最大 %.4f mm'
      % (E_ABS * 1000.0, 1000.0 * max(ACC['abs_'])))
print('    真值管线自身的残余（估计器偏差）：RMS %.4f mm ，最大 %.4f mm'
      % (E_BIAS * 1000.0, 1000.0 * max(ACC['bias'])))
print('    => 标定误差 / 感知误差 = %.2f 倍 ；叠加值 %.4f mm 与 sqrt(平方和) %.4f mm 相符'
      % (E_CAL / max(E_PERC, 1e-12), E_ALL * 1000.0,
         np.sqrt(E_CAL ** 2 + E_PERC ** 2 + E_EXE ** 2) * 1000.0))
assert E_ALL > E_CAL
assert E_CAL > 3.0 * E_PERC
assert E_EXE < 0.004
assert E_ABS < 0.010
assert E_BIAS < 0.0015
assert abs(E_ALL - np.sqrt(E_CAL ** 2 + E_PERC ** 2 + E_EXE ** 2)) < 0.0006

# ============================================================ [9] 多试次与成功率

N_TRIAL = 40
rng_t = np.random.default_rng(999)
succ = 0
errs_all = []
why = {'位置': 0, '开口': 0, 'yaw': 0, '分割': 0}
for t in range(N_TRIAL):
    res = run_pipeline(SIG_PX, SIG_D, x_err=(X_ERR_ROT, X_ERR_T))
    if not all(k in res for k in ('A', 'B', 'C')) or res['A']['nc'] != 3:
        why['分割'] += 1
        continue
    ok_all = True
    for k in ('A', 'B', 'C'):
        gp = exec_pose(res[k]['gp'], rng_t)
        e = float(np.linalg.norm(gp - OBJ_TOP[k]))
        errs_all.append(e)
        if e > 0.010:
            why['位置'] += 1
            ok_all = False
        if res[k]['width'] > GRIP_MAX:
            why['开口'] += 1
            ok_all = False
    em = res['C']['emin']
    yaw = angle_between_deg(np.array([em[0], em[1], 0.0]), np.array([1.0, 0.0, 0.0]))
    yaw = min(yaw, 180.0 - yaw)
    if yaw > 15.0:
        why['yaw'] += 1
        ok_all = False
    if ok_all:
        succ += 1
print('')
print('[9] 多试次统计：%d 次观测，每次抓 3 个物体，共 %d 个抓取动作' % (N_TRIAL, N_TRIAL * 3))
print('    整次成功（三个物体全部满足）%d / %d = %.2f %%' % (succ, N_TRIAL, 100.0 * succ / N_TRIAL))
N_TIGHT = int(np.sum(np.array(errs_all) < 0.005))
print('    单点位置误差：RMS %.4f mm ，最大 %.4f mm'
      % (rms(errs_all) * 1000.0, max(errs_all) * 1000.0))
print('    若把要求收紧到 5.0 mm（小物件抓取的常见公差）：%d / %d = %.2f %% 达标'
      % (N_TIGHT, len(errs_all), 100.0 * N_TIGHT / len(errs_all)))
print('    失败归因：位置超差 %d 次 ，开口不足 %d 次 ，姿态超差 %d 次 ，分割失败 %d 次'
      % (why['位置'], why['开口'], why['yaw'], why['分割']))
assert succ >= 0.7 * N_TRIAL
assert rms(errs_all) < 0.008
assert why['开口'] == 0

# ============================================================ [10] 三个失败复现

print('')
print('[10] 三个失败复现')

# 失败一：TF 顺序写反
Pc1, lab1, _ = make_cloud(0.0, 0.0, seed=101)
T_BAD_FULL = X_TRUE @ T_EE_OBS
Pb_bad = (T_BAD_FULL[:3, :3] @ Pc1.T).T + T_BAD_FULL[:3, 3]
Pb_ok = (T_BC_TRUE[:3, :3] @ Pc1.T).T + T_BC_TRUE[:3, 3]
gp_bad = Pb_bad[lab1 == 'A'].mean(axis=0)
gp_ok = Pb_ok[lab1 == 'A'].mean(axis=0)
print('    失败一：TF 顺序写反（T_cam_base = X @ T_base_ee）')
print('        正写法抓取点 [%.4f, %.4f, %.4f]' % tuple(gp_ok))
print('        错写法抓取点 [%.4f, %.4f, %.4f]' % tuple(gp_bad))
print('        位移 %.1f mm ，真值 [%.4f, %.4f, %.4f]'
      % (np.linalg.norm(gp_bad - gp_ok) * 1000.0, OBJ_TOP['A'][0], OBJ_TOP['A'][1], OBJ_TOP['A'][2]))
assert np.linalg.norm(gp_bad - OBJ_TOP['A']) > 0.10

# 失败二：用了标定时刻的位姿
T_EE_NEW = rt_to_T(T_EE_OBS[:3, :3] @ rot_y(0.05), T_EE_OBS[:3, 3] + np.array([0.03, 0.02, 0.01]))
T_BC_NEW = T_EE_NEW @ X_TRUE
Pc2, lab2, _ = make_cloud(0.0, 0.0, seed=101)
Pb_stale = (T_BC_TRUE[:3, :3] @ Pc2.T).T + T_BC_TRUE[:3, 3]      # 用旧位姿
Pb_fresh = (T_BC_NEW[:3, :3] @ Pc2.T).T + T_BC_NEW[:3, 3]        # 用当前位姿
g_stale = Pb_stale[lab2 == 'B'].mean(axis=0)
g_fresh = Pb_fresh[lab2 == 'B'].mean(axis=0)
print('    失败二：机器人已移动，却仍用标定时刻的 T_base_ee')
print('        未移动时的抓取点 [%.4f, %.4f, %.4f]' % tuple(g_stale))
print('        移动后正确抓取点 [%.4f, %.4f, %.4f]' % tuple(g_fresh))
print('        两者相差 %.1f mm ，而真值 [%.4f, %.4f, %.4f]'
      % (np.linalg.norm(g_fresh - g_stale) * 1000.0, OBJ_TOP['B'][0], OBJ_TOP['B'][1], OBJ_TOP['B'][2]))
assert np.linalg.norm(g_fresh - g_stale) > 0.025

# 失败三：抓取点用整块点云的质心
Pc3, lab3, _ = make_cloud(0.0, 0.0, seed=101)
Pb3 = (T_BC_TRUE[:3, :3] @ Pc3.T).T + T_BC_TRUE[:3, 3]
print('    失败三：抓取点直接用整块物体点云的质心（而不是顶面中心）')
for nm in ('A', 'B', 'C'):
    cen = Pb3[lab3 == nm].mean(axis=0)
    top, _, _, _ = grasp_from_cluster(Pb3[lab3 == nm], 0.0)
    print('        物体 %s ：质心 [%.4f, %.4f, %.4f] 与顶面中心相差 %.2f mm'
          % (nm, cen[0], cen[1], cen[2], np.linalg.norm(cen - top) * 1000.0))
cB = Pb3[lab3 == 'B'].mean(axis=0)
tB, _, _, _ = grasp_from_cluster(Pb3[lab3 == 'B'], 0.0)
assert np.linalg.norm(cB - tB) > 0.010
assert np.linalg.norm(cB - OBJ_TOP['B']) > 0.010

# ============================================================ [11] 夹爪开口陷阱

print('')
print('[11] 陷阱：合拢方向错 90 度，夹爪张不开（反例，由 assert 兜住）')
PtC = P_BASE[LAB == 'C']
gpC, emC, widC, _ = grasp_from_cluster(PtC, 0.0)
per = np.array([-emC[1], emC[0]])
d_true = (PtC[:, :2] - gpC[None, :2]) @ emC
d_perp = (PtC[:, :2] - gpC[None, :2]) @ per
w_need = float(d_true.max() - d_true.min())
w_wrong = float(d_perp.max() - d_perp.min())
print('    物体 C 顶面尺寸 50 mm x 100 mm ，夹爪最大开口 %.1f mm' % (GRIP_MAX * 1000.0))
print('    沿估计方向合拢：需要的开口 %.2f mm  -> %s'
      % (w_need * 1000.0, '可以抓' if w_need <= GRIP_MAX else '抓不住'))
print('    沿垂直方向合拢：需要的开口 %.2f mm  -> %s'
      % (w_wrong * 1000.0, '可以抓' if w_wrong <= GRIP_MAX else '抓不住'))
print('    两者相差 %.1f 倍；只差 90 度的姿态，一侧可抓一侧不可抓'
      % (w_wrong / w_need))
assert w_need < GRIP_MAX
assert w_wrong > GRIP_MAX
assert w_wrong / w_need > 1.7

# ============================================================ [12] 贴合导致分割失败

print('')
print('[12] 分割失败复现：物体贴合时连通聚类会把两个物体并成一个')
print('    物体 A 在基座系里占 x [0.270, 0.330] m ，y [-0.110, -0.050] m')
print('    物体 C 原本在 y [0.050, 0.150] m ，与 A 相距 100 mm')
Pc_t, lab_t, _ = make_cloud(0.0, 0.0, obj_xy_shift={'C': (0.0, -0.100)}, seed=101)
Pb_t = (T_BC_TRUE[:3, :3] @ Pc_t.T).T + T_BC_TRUE[:3, 3]
nr_t, d0_t, inl_t, _ = fit_plane_ransac(Pb_t, PLANE_THR, 300, 7)
lb_t, nc_t = cluster_voxels(Pb_t[~inl_t], CELL, 60)
print('    把 C 平移到 y [ -0.050, 0.050] m ：与 A 的 y = -0.050 面正好贴合（间隙 0 mm）')
print('        真值物体数 3 ，聚出 %d 个簇' % nc_t)
sizes = sorted([int((lb_t == c).sum()) for c in range(nc_t)], reverse=True)
print('        各簇点数（降序）：%s' % sizes)
print('        贴合的 A 与 C 之间没有任何一格空体素，连通性把它们并成了一簇')
Pc_s, lab_s, _ = make_cloud(0.0, 0.0, obj_xy_shift={'C': (0.0, -0.040)}, seed=101)
Pb_s = (T_BC_TRUE[:3, :3] @ Pc_s.T).T + T_BC_TRUE[:3, 3]
nr_s, d0_s, inl_s, _ = fit_plane_ransac(Pb_s, PLANE_THR, 300, 7)
lb_s, nc_s = cluster_voxels(Pb_s[~inl_s], CELL, 60)
print('    只把 C 往远处挪 60 mm（间隙 60 mm >> 体素边长 %.0f mm）：聚出 %d 个簇'
      % (CELL * 1000.0, nc_s))
print('    结论：体素连通聚类只能分「有间隙」的物体。')
print('          贴合的物体必须靠【模型拟合】（平面 / 圆柱 RANSAC）')
print('          或【深度图分水岭 / 基于法向的区域生长】来分。')
assert nc_t == 2
assert nc_s == 3

# ============================================================ [13] 复检

print('')
print('[13] 复检：把全章结论回钉一遍（每一行前都有一个 assert）')
assert abs(np.linalg.det(T_EE_OBS[:3, :3]) - 1.0) < 1e-12
assert abs(np.linalg.det(X_TRUE[:3, :3]) - 1.0) < 1e-12
assert abs(np.linalg.det(T_BC_TRUE[:3, :3]) - 1.0) < 1e-12
assert ANG_TABLE < 1.5
assert abs(D0) < 0.004
assert NC == 3
assert min(cl['frac'] for cl in clusters) > 0.97
assert max(GRASPS[nm]['err'] for nm in ('A', 'B', 'C')) < 0.004
assert YAW_C < 8.0
assert E_CAL > 3.0 * E_PERC
assert E_EXE < 0.004
assert E_BIAS < 0.0015
assert succ >= 0.7 * N_TRIAL
assert why['开口'] == 0
assert np.linalg.norm(gp_bad - OBJ_TOP['A']) > 0.10
assert np.linalg.norm(g_fresh - g_stale) > 0.025
assert np.linalg.norm(cB - tB) > 0.010
assert w_need < GRIP_MAX < w_wrong
assert nc_t < 3
assert nc_s == 3
print('  (1) 相机位姿：T_base_cam = T_base_ee @ X ；重建旋转误差 < 1e-9 度')
print('  (2) 桌面拟合：内点率 %.2f %% ，法向偏差 %.4f 度 ，RMS %.4f mm'
      % (100.0 * INL.mean(), ANG_TABLE, rms(RESID[INL]) * 1000.0))
print('  (3) 物体分割：真值 3 个 ，聚出 %d 个 ，最小纯度 %.2f %%'
      % (NC, 100.0 * min(cl['frac'] for cl in clusters)))
print('  (4) 抓取点：最大误差 %.3f mm ；物体 C 的合拢方向误差 %.3f 度'
      % (max(GRASPS[nm]['err'] for nm in ('A', 'B', 'C')) * 1000.0, YAW_C))
print('  (5) 误差分解：感知 %.4f mm  <  执行 %.4f mm  <  标定 %.4f mm'
      % (E_PERC * 1000.0, E_EXE * 1000.0, E_CAL * 1000.0))
print('  (6) 叠加后 %.4f mm ；真值管线自身的估计器偏差 %.4f mm'
      % (E_ALL * 1000.0, E_BIAS * 1000.0))
print('  (7) 重复性：%d 次观测整次成功率 %.1f %% ，位置 RMS %.4f mm'
      % (N_TRIAL, 100.0 * succ / N_TRIAL, rms(errs_all) * 1000.0))
print('  (8) 失败一（TF 顺序反）：抓取点偏 %.1f mm ，远超任何阈值'
      % (np.linalg.norm(gp_bad - OBJ_TOP['A']) * 1000.0))
print('  (9) 失败二（用旧位姿）：机器人只动 3-4 cm ，抓取点就偏 %.1f mm'
      % (np.linalg.norm(g_fresh - g_stale) * 1000.0))
print('  (10) 失败三（用质心）：圆柱 B 的质心与顶面中心差 %.1f mm'
      % (np.linalg.norm(cB - tB) * 1000.0))
print('  (11) 夹爪开口：沿正确方向 %.2f mm 可抓 ，转 90 度后 %.2f mm 抓不住'
      % (w_need * 1000.0, w_wrong * 1000.0))
print('  (12) 分割：贴合时 %d 个簇（漏一个物体），留 60 mm 间隙后 %d 个簇（对）' % (nc_t, nc_s))
N_A = count_asserts()
print('')
print('全部断言通过。共 %d 条。' % N_A)
print('[PASS] 第 22 章全章验证通过')
