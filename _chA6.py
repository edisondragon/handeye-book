# -*- coding: utf-8 -*-
# 补课 A6 · 工程工具链 —— 本章自证脚本（第一分片：[0]–[5]）
# 只用 numpy，不用 cv2 / scipy / matplotlib。
import sys
import time

import numpy as np

np.set_printoptions(precision=6, suppress=True)
np.random.seed(20261244)


# ---------------------------------------------------------------- [0] 工具区
def hdr(k, s):
    print('')
    print('=' * 72)
    print('[%d] %s' % (k, s))
    print('=' * 72)


def skew(w):
    w = np.asarray(w, dtype=float)
    return np.array([[0.0, -w[2], w[1]],
                     [w[2], 0.0, -w[0]],
                     [-w[1], w[0], 0.0]])


def expSO3(w, dtype=float):
    w = np.asarray(w, dtype=dtype)
    th = float(np.linalg.norm(w))
    K = skew(w).astype(dtype)
    I = np.eye(3, dtype=dtype)
    if th < 1e-7:                      # θ→0：用二阶截断，避开 sinθ/θ 的 0/0
        return I + K + 0.5 * (K @ K)
    return I + (np.sin(th) / th) * K + ((1.0 - np.cos(th)) / th ** 2) * (K @ K)


def logSO3(R):
    """θ 用 atan2(sin θ, cos θ) 求：近 π 处比 arccos 准得多。"""
    R = np.asarray(R, dtype=float)
    c = (np.trace(R) - 1.0) / 2.0
    c = min(1.0, max(-1.0, c))
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = 0.5 * float(np.linalg.norm(vee))        # s = sin θ
    th = float(np.arctan2(s, c))
    if th < 1e-7:                               # θ→0：R−Rᵀ 已经是 2[w]×
        return vee / 2.0
    if s < 1e-8 and c < 0.0:                    # θ→π：R−Rᵀ 退化，改从 (R+I)/2 取轴
        S = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(S)))
        v = S[:, i] / np.sqrt(S[i, i])
        v = v / np.linalg.norm(v)
        if np.dot(v, vee) < 0.0:
            v = -v
        return th * v
    return (th / (2.0 * s)) * vee


def logSO3_arccos(R):
    """反面教材：用 arccos 求 θ，近 π 处精度掉到 1e-10。"""
    R = np.asarray(R, dtype=float)
    c = min(1.0, max(-1.0, (np.trace(R) - 1.0) / 2.0))
    th = float(np.arccos(c))
    vee = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-7:
        return vee / 2.0
    return (th / (2.0 * np.sin(th))) * vee


def quat_from_R(R):
    """返回 (w, x, y, z)。"""
    R = np.asarray(R, dtype=float)
    tr = np.trace(R)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([s / 4.0, (R[2, 1] - R[1, 2]) / s,
                      (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2.0
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = s / 4.0
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


def R_from_quat(q):
    w, x, y, z = np.asarray(q, dtype=float)
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mk_T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def apply_T(T, P):
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return P @ T[:3, :3].T + T[:3, 3]


# ------------------------------------------------------------ [1] 环境与刻度
hdr(1, '环境与数值刻度')
print('  numpy 版本        =', np.__version__)
print('  python 版本       =', sys.version.split()[0])
print('  本章种子          = 20261244')
print('  机器字节序        =', sys.byteorder)
print('  float64 eps       = %.6e' % np.finfo(np.float64).eps)
print('  float32 eps       = %.6e' % np.finfo(np.float32).eps)
print('  float64 可表示的整数上限 = %.6e' % (2.0 ** 53))
assert np.finfo(np.float64).eps < 2.3e-16
assert np.finfo(np.float32).eps > 1.1e-7
assert np.finfo(np.float32).max > 3.0e38


# ---------------------------------------- [2] 广播与 @ 的轴规则（最常写错）
hdr(2, '广播与 @ 的轴规则：为什么 (N,3) 要点乘 R.T')
R0 = expSO3(np.array([0.20, -0.35, 0.10]))
P = np.random.randn(6, 3)
loop = np.array([R0 @ p for p in P])
batch = P @ R0.T
print('  R0 =')
print(R0)
print('  前两个点 P[0:2] =')
print(P[:2])
print('  循环 R0 @ p 的前两行 =')
print(loop[:2])
d_batch = float(np.max(np.abs(batch - loop)))
print('  逐点循环 与 P @ R.T 的最大差 = %.3e' % d_batch)
assert d_batch < 1e-15

wrong = P @ R0
ang = np.degrees(np.arccos(
    np.clip(np.sum(loop * wrong, axis=1) /
            (np.linalg.norm(loop, axis=1) * np.linalg.norm(wrong, axis=1)), -1, 1)))
th0 = float(np.linalg.norm(logSO3(R0)))
print('  P @ R0（少了 .T）与正确结果的每点夹角 =', ang)
print('  理论值 2θ = %.6f deg' % np.degrees(2 * th0))
print('  P @ R0 是否等于逐点 R0.T @ p = %s'
      % np.allclose(wrong, np.array([R0.T @ p for p in P])))
axis = logSO3(R0) / th0
perp = np.cross(axis, [0.31, 0.52, 0.79])
perp = perp / np.linalg.norm(perp)
a_perp = np.degrees(np.arccos(
    np.clip((R0 @ perp) @ (R0.T @ perp) /
            (np.linalg.norm(R0 @ perp) * np.linalg.norm(R0.T @ perp)), -1, 1)))
print('  与转轴垂直的点：夹角 = %.6f deg（等于 2θ 的上界）' % a_perp)
assert np.allclose(wrong, np.array([R0.T @ p for p in P]))
assert np.all(ang <= np.degrees(2 * th0) + 1e-9)
assert abs(a_perp - np.degrees(2 * th0)) < 1e-9

raised = False
try:
    R0 @ P
except ValueError as e:
    raised = True
    msg = str(e)
print('  (3,3) @ (N,3) 是否报错 =', raised)
print('  报错原文 =', msg if raised else '(没报错!)')
assert raised

Rn = np.random.randn(4, 3, 3)
Pn = np.random.randn(4, 3)
out = np.einsum('nij,nj->ni', Rn, Pn)
loop2 = np.array([Rn[i] @ Pn[i] for i in range(4)])
print('  einsum 批量 (4,3,3)@(4,3) 与循环的最大差 = %.3e'
      % float(np.max(np.abs(out - loop2))))
assert np.max(np.abs(out - loop2)) < 1e-15
print('  结论：批量左乘写成 P @ R.T，批量右乘写成 R @ P，'
      '「每点一个矩阵」用 einsum 的 nij,nj->ni')


# ---------------------------------------------------- [3] 内存布局与视图
hdr(3, '内存布局：reshape 什么时候是视图、什么时候偷偷复制')
C = np.ascontiguousarray(np.random.randn(4, 4))
F = np.asfortranarray(C)
print('  C 序数组 flags: C_CONTIGUOUS=%s  F_CONTIGUOUS=%s'
      % (C.flags.c_contiguous, C.flags.f_contiguous))
print('  F 序数组 flags: C_CONTIGUOUS=%s  F_CONTIGUOUS=%s'
      % (F.flags.c_contiguous, F.flags.f_contiguous))
sh_c = np.shares_memory(C, C.reshape(-1))
sh_f = np.shares_memory(F, F.reshape(-1))
sh_fk = np.shares_memory(F, F.ravel(order='K'))
print('  shares_memory(C, C.reshape(-1))        =', sh_c)
print('  shares_memory(F, F.reshape(-1))        =', sh_f)
print('  shares_memory(F, F.ravel(order="K"))   =', sh_fk)
print('  C.reshape(-1) 前四个 =', C.reshape(-1)[:4])
print('  F.reshape(-1) 前四个 =', F.reshape(-1)[:4])
print('  F.ravel(order="K") 前四个 =', F.ravel(order='K')[:4])
assert sh_c is True
assert sh_f is False
assert sh_fk is True
assert np.allclose(F.reshape(-1, order='F'), F.ravel(order='K'))

buf = C.reshape(-1)
buf[0] = 12345.0
print('  改 C.reshape(-1)[0] 之后 C[0,0] =', C[0, 0])
assert C[0, 0] == 12345.0
print('  结论：reshape 默认按 C 序，对 F 序数组会复制（改了不回头）；'
      '想保持内存序用 ravel(order="K")')


# ------------------------------------------- [4] einsum 与循环的真实倍率
hdr(4, 'einsum / 批量矩阵乘 与 python 循环的真实倍率')
N = 3000
Rs = np.array([expSO3(np.random.randn(3) * 0.2) for _ in range(N)])
Ps = np.random.randn(N, 3)

t0 = time.perf_counter()
res_loop = np.empty((N, 3))
for i in range(N):
    res_loop[i] = Rs[i] @ Ps[i]
t_loop = time.perf_counter() - t0

t0 = time.perf_counter()
res_ein = np.einsum('nij,nj->ni', Rs, Ps)
t_ein = time.perf_counter() - t0

t0 = time.perf_counter()
res_ein2 = np.einsum('nij,nj->ni', Rs, Ps, optimize=True)
t_ein2 = time.perf_counter() - t0

t0 = time.perf_counter()
res_man = (Rs @ Ps[:, :, None])[:, :, 0]
t_man = time.perf_counter() - t0

print('  N =', N)
print('  python 循环            = %.6f s' % t_loop)
print('  einsum 默认            = %.6f s  (快 %.2f 倍)' % (t_ein, t_loop / t_ein))
print('  einsum optimize=True   = %.6f s  (快 %.2f 倍)' % (t_ein2, t_loop / t_ein2))
print('  (Rs @ Ps[...,None])    = %.6f s  (快 %.2f 倍)' % (t_man, t_loop / t_man))
print('  einsum 与循环最大差    = %.3e' % float(np.max(np.abs(res_ein - res_loop))))
print('  三维 @ 与循环最大差    = %.3e' % float(np.max(np.abs(res_man - res_loop))))
assert np.max(np.abs(res_ein - res_loop)) < 1e-15
assert np.max(np.abs(res_man - res_loop)) < 1e-15
assert np.max(np.abs(res_ein2 - res_ein)) < 1e-15
assert t_loop > 5 * t_ein, (t_loop, t_ein)
print('  结论：批量形式不只是「好看」，在本机快 5 倍以上；'
      '但批量的轴顺序必须自己想清楚（P @ R.T）')


# ------------------------------------------------ [5] dtype 与误差放大
hdr(5, 'float32 vs float64：累积漂移与条件数放大')
w_small = np.array([1.0e-3, 2.0e-3, -1.5e-3])
n_iter = 200000
R64 = np.eye(3)
R32 = np.eye(3, dtype=np.float32)
E64 = expSO3(w_small)
E32 = expSO3(w_small, dtype=np.float32)
for _ in range(n_iter):
    R64 = R64 @ E64
    R32 = R32 @ E32
oth64 = float(np.max(np.abs(R64.T @ R64 - np.eye(3))))
oth32 = float(np.max(np.abs(R32.T.astype(float) @ R32.astype(float) - np.eye(3))))
print('  迭代 %d 次小旋转 (‖w‖=%.3e rad)' % (n_iter, np.linalg.norm(w_small)))
print('  float64 正交性偏差 max|RᵀR−I| = %.3e' % oth64)
print('  float32 正交性偏差 max|RᵀR−I| = %.3e' % oth32)
print('  倍数 = %.1f' % (oth32 / max(oth64, 1e-300)))
assert oth32 > 1e3 * oth64

A6 = np.random.randn(6, 6)
Q, _ = np.linalg.qr(A6)
sv = np.array([1.0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5])
H = Q @ np.diag(sv ** 2) @ Q.T
H = (H + H.T) / 2.0
print('  cond(H) = %.6e' % np.linalg.cond(H))
inv64 = np.linalg.inv(H)
inv32 = np.linalg.inv(H.astype(np.float32)).astype(float)
err64 = float(np.max(np.abs(inv64 @ H - np.eye(6))))
err32 = float(np.max(np.abs(inv32 @ H - np.eye(6))))
print('  float64: max|inv(H)·H − I| = %.3e  （还剩 %.1f 位有效数字）'
      % (err64, -np.log10(err64)))
print('  float32: max|inv(H)·H − I| = %.3e  （还剩 %.1f 位有效数字）'
      % (err32, -np.log10(err32)))
print('  倍数 = %.1f' % (err32 / max(err64, 1e-300)))
assert err64 < 1e-6
assert err32 > 1e2 * err64
print('  结论：旋转链每步只乘一次，float32 也会慢慢丢掉正交性；'
      '求逆/解方程在 cond≥1e10 时 float32 直接不可用')



# -*- coding: utf-8 -*-
# 补课 A6 · 工程工具链 —— 本章自证脚本（第二分片：[6]–[7]）


# -------------------------------------------------- [6] 工具库自检
hdr(6, '位姿工具库自检：往返、边界、四元数与逆')
n_rt = 2000
dirs = np.random.randn(n_rt, 3)
dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
th_all = np.random.uniform(1e-9, np.pi - 1e-3, n_rt)
Ws = dirs * th_all[:, None]
err_at = 0.0
err_ac = 0.0
err_at_small = 0.0
err_at_big = 0.0
for i in range(n_rt):
    Ri = expSO3(Ws[i])
    d_at = float(np.linalg.norm(logSO3(Ri) - Ws[i]))
    d_ac = float(np.linalg.norm(logSO3_arccos(Ri) - Ws[i]))
    err_at = max(err_at, d_at)
    err_ac = max(err_ac, d_ac)
    if th_all[i] <= np.pi / 2.0:
        err_at_small = max(err_at_small, d_at)
    else:
        err_at_big = max(err_at_big, d_at)
print('  exp/log 往返 %d 组，θ ∈ [1e-9, π−1e-3]' % n_rt)
print('    atan2 版 max‖log(exp(w)) − w‖ = %.3e' % err_at)
print('      其中 θ ≤ π/2 = %.3e ；θ > π/2 = %.3e' % (err_at_small, err_at_big))
print('    arccos 版同一批数据         = %.3e' % err_ac)
print('    arccos 比 atan2 差 %.1f 倍' % (err_ac / max(err_at, 1e-300)))
print('    近 π 的固有下限 ≈ eps·θ/(2 sin θ) = %.3e'
      % (np.finfo(float).eps * np.pi / (2 * np.sin(1e-3))))
assert err_at < 1e-13
assert err_at_small < 1e-15
assert err_ac > 100.0 * err_at

err_back = 0.0
for i in range(0, n_rt, 4):
    Ri = expSO3(Ws[i])
    err_back = max(err_back, float(np.max(np.abs(expSO3(logSO3(Ri)) - Ri))))
print('  max‖exp(log(R)) − R‖ = %.3e' % err_back)
assert err_back < 1e-13

R_I = np.eye(3)
c_I = (np.trace(R_I) - 1.0) / 2.0
th_I = float(np.arccos(min(1.0, max(-1.0, c_I))))
with np.errstate(invalid='ignore', divide='ignore'):
    direct_zero = th_I / (2.0 * np.sin(th_I))
print('  R = I 时：th = %.1f，直接公式 th/(2 sin th) = %s' % (th_I, direct_zero))
print('  logSO3(I) =', logSO3(R_I))
assert np.isnan(direct_zero)
assert np.all(logSO3(R_I) == 0.0)

th_near_pi = np.pi - 1.0e-4
w_np = np.array([0.6, -0.5, 0.6244997998398398])
w_np = w_np / np.linalg.norm(w_np) * th_near_pi
R_np = expSO3(w_np)
c_np = (np.trace(R_np) - 1.0) / 2.0
th_est = float(np.arccos(min(1.0, max(-1.0, c_np))))
vee = np.array([R_np[2, 1] - R_np[1, 2], R_np[0, 2] - R_np[2, 0],
                R_np[1, 0] - R_np[0, 1]])
w_direct = th_est / (2.0 * np.sin(th_est)) * vee
e_direct = float(np.max(np.abs(w_direct - w_np)))
e_branch = float(np.max(np.abs(logSO3(R_np) - w_np)))
print('  θ = π − 1e-4 时：')
print('    手算 arccos 直接公式的还原误差 = %.3e' % e_direct)
print('    atan2 + (R+I)/2 分支的误差    = %.3e' % e_branch)
print('    ‖召回向量‖ = %.6f  （真值 %.6f）'
      % (np.linalg.norm(w_direct), np.linalg.norm(w_np)))
assert e_branch < 1e-12
assert e_direct > 100.0 * e_branch

err_q = 0.0
for i in range(n_rt):
    Ri = expSO3(Ws[i])
    err_q = max(err_q, float(np.max(np.abs(R_from_quat(quat_from_R(Ri)) - Ri))))
print('  四元数 (w,x,y,z) 往返误差 = %.3e' % err_q)
assert err_q < 1e-12
R_t = expSO3(np.array([0.3, 0.4, -0.5]))
q_t = quat_from_R(R_t)
print('  quat_from_R(R) 的首元素（实部 w）= %.6f' % q_t[0])
print('  R_from_quat(q) 与 R_from_quat(−q) 相同 = %s'
      % np.allclose(R_from_quat(q_t), R_from_quat(-q_t)))
assert q_t[0] >= 0.0
assert np.allclose(R_from_quat(q_t), R_from_quat(-q_t))

n_inv = 500
err_invT = 0.0
err_invnp = 0.0
for i in range(n_inv):
    Ti = mk_T(expSO3(np.random.randn(3) * 1.2), np.random.randn(3) * 1.5)
    err_invT = max(err_invT, float(np.max(np.abs(inv_T(Ti) @ Ti - np.eye(4)))))
    err_invnp = max(err_invnp, float(np.max(np.abs(np.linalg.inv(Ti) @ Ti - np.eye(4)))))
print('  %d 组随机 T：' % n_inv)
print('    inv_T 的 max|T⁻¹T − I|      = %.3e' % err_invT)
print('    np.linalg.inv 的同一个量   = %.3e' % err_invnp)
assert err_invT < 1e-14
assert err_invnp < 1e-13

T_bg = mk_T(expSO3([0.05, -0.1, 0.02]), [0.4, -0.2, 0.9])
T_gc = mk_T(expSO3([0.3, 0.2, -0.1]), [0.02, 0.05, -0.01])
P1 = np.random.randn(20, 3)
left = apply_T(T_bg @ T_gc, P1)
right = apply_T(T_bg, apply_T(T_gc, P1))
print('  链式：T_bg @ T_gc 与先做 T_gc 再做 T_bg 的最大差 = %.3e'
      % float(np.max(np.abs(left - right))))
assert np.max(np.abs(left - right)) < 1e-15

Rb = T_bg[:3, :3]
tb = T_bg[:3, 3]
R_pert = Rb + 1e-9 * np.random.randn(3, 3)
T_pert = mk_T(R_pert, tb)
invnp = np.linalg.inv(T_pert)
oth_invnp = float(np.max(np.abs(invnp[:3, :3].T @ invnp[:3, :3] - np.eye(3))))
invt = inv_T(T_pert)
oth_invt = float(np.max(np.abs(invt[:3, :3].T @ invt[:3, :3] - np.eye(3))))
print('  R 被扰动 1e-9 后（此时 R 已经不是旋转矩阵）：')
print('    np.linalg.inv 逆的旋转块偏离正交 = %.3e' % oth_invnp)
print('    inv_T（转置）的同一个量          = %.3e' % oth_invt)
print('    两者差 = %.3e  （转置不修复非正交性）'
      % abs(oth_invnp - oth_invt))
U, _, Vt = np.linalg.svd(R_pert)
R_orth = U @ Vt
if np.linalg.det(R_orth) < 0.0:
    R_orth[:, 2] = -R_orth[:, 2]
oth_orth = float(np.max(np.abs(R_orth.T @ R_orth - np.eye(3))))
d_orth = float(np.max(np.abs(R_orth - Rb)))
print('    先 SVD 投影回 SO(3) 再求逆       = %.3e' % oth_orth)
print('    投影后与真值 R 的差               = %.3e' % d_orth)
assert abs(oth_invnp - oth_invt) < 1e-12
assert oth_orth < 1e-15
assert d_orth < 1e-8

n_speed = 2000
Ts = [mk_T(expSO3(np.random.randn(3) * 0.5), np.random.randn(3))
      for _ in range(n_speed)]
t0 = time.perf_counter()
for T in Ts:
    inv_T(T)
t_cf = time.perf_counter() - t0
t0 = time.perf_counter()
for T in Ts:
    np.linalg.inv(T)
t_np = time.perf_counter() - t0
print('  %d 次「单个 4×4」求逆：inv_T = %.6f s，np.linalg.inv = %.6f s'
      % (n_speed, t_cf, t_np))
print('    闭式/通用 = %.2f （>1 表示闭式更慢）' % (t_cf / t_np))

Tarr = np.array(Ts)
t0 = time.perf_counter()
inv_np_batch = np.linalg.inv(Tarr)
t_np_b = time.perf_counter() - t0
t0 = time.perf_counter()
Rb_all = Tarr[:, :3, :3]
tb_all = Tarr[:, :3, 3]
Rt_all = Rb_all.transpose(0, 2, 1)
inv_cf_batch = np.zeros_like(Tarr)
inv_cf_batch[:, 3, 3] = 1.0
inv_cf_batch[:, :3, :3] = Rt_all
inv_cf_batch[:, :3, 3] = -np.einsum('nij,nj->ni', Rt_all, tb_all)
t_cf_b = time.perf_counter() - t0
print('  批量 (2000,4,4)：np.linalg.inv = %.6f s，闭式 einsum = %.6f s'
      % (t_np_b, t_cf_b))
print('    闭式/通用 = %.2f' % (t_cf_b / t_np_b))
print('    两种结果最大差 = %.3e'
      % float(np.max(np.abs(inv_cf_batch - inv_np_batch))))
assert t_np < 2.0 * t_cf
assert t_cf_b < t_np_b
assert np.max(np.abs(inv_cf_batch - inv_np_batch)) < 1e-14
print('  结论：T 的逆不要用通用求逆。单个小矩阵上闭式未必更快'
      '（LAPACK 很会算 4×4），但批量时闭式明显赢，'
      '而且它让「逆仍是刚体变换」这件事在代码里显式可见；'
      '但如果 R 本身就非正交，转置救不了 —— 正交性要在更早的地方用 SVD 投影保住')


# -------------------------------------------------- [7] 六类约定陷阱
hdr(7, '六类约定陷阱：同一组数，不同约定的后果有多大')
T_bg = mk_T(expSO3([0.1, -0.2, 0.35]), [0.50, 0.10, 0.20])
T_gc = mk_T(expSO3([0.15, 0.25, -0.05]), [0.02, -0.03, 0.15])
T_bc = T_bg @ T_gc
print('  T_base←gripper 的 t =', T_bg[:3, 3])
print('  T_gripper←camera 的 t =', T_gc[:3, 3])
print('  T_base←camera = T_base←gripper @ T_gripper←camera')
print('    t =', T_bc[:3, 3])

p_cam = np.array([0.03, -0.02, 0.50])
p_true = apply_T(T_bc, p_cam)
p_swapped = apply_T(T_gc @ T_bg, p_cam)
d_swap = float(np.linalg.norm(p_true - p_swapped))
print('  (1) 链式顺序写反：p_base 偏离 = %.6f m' % d_swap)
assert d_swap > 0.1

p_base_in = np.array([0.40, 0.20, 0.10])
p_cam_ok = apply_T(inv_T(T_bc), p_base_in)
p_cam_bad = apply_T(T_bc, p_base_in)
d_rev = float(np.linalg.norm(p_cam_ok - p_cam_bad))
print('  (2) 把 T_base←cam 当成 T_cam←base 用，同一个 base 系点：')
print('      正确（用 T_cam←base = inv_T） =', p_cam_ok)
print('      错用 T_base←cam               =', p_cam_bad)
print('      偏离 = %.6f m' % d_rev)
assert d_rev > 0.1

cam_pos_true = -T_bc[:3, :3].T @ T_bc[:3, 3]
cam_pos_wrong = T_bc[:3, 3]
d_cam = float(np.linalg.norm(cam_pos_true - cam_pos_wrong))
print('  (3) 相机在 base 下的位置：')
print('      正确 −Rᵀt =', cam_pos_true, '  ‖·‖ = %.6f m' % np.linalg.norm(cam_pos_true))
print('      错取 t 列 =', cam_pos_wrong, '  ‖·‖ = %.6f m' % np.linalg.norm(cam_pos_wrong))
print('      偏差 = %.6f m' % d_cam)
print('      注意两者模长完全相同（旋转不改变长度），方向差了 '
      '%.1f deg' % np.degrees(np.arccos(np.clip(
          cam_pos_true @ cam_pos_wrong /
          (np.linalg.norm(cam_pos_true) * np.linalg.norm(cam_pos_wrong)), -1, 1))))
assert d_cam > 0.3

R_zxy = expSO3([0, 0, 0.4]) @ expSO3([0.3, 0, 0]) @ expSO3([0, 0.2, 0])
R_xyz = expSO3([0.3, 0, 0]) @ expSO3([0, 0.2, 0]) @ expSO3([0, 0, 0.4])
ang_eul = np.degrees(np.linalg.norm(logSO3(R_zxy.T @ R_xyz)))
print('  (4) 欧拉角顺序 zxy vs xyz（同样的三个角）：相差 %.6f deg' % ang_eul)
assert ang_eul > 5.0

p_in = np.array([1.0, 0.0, 0.0])
q_in = np.array([0.0, 1.0, 0.0])
r_in = np.array([0.0, 0.0, 1.0])
print('  (5) 相机轴约定：')
print('      z 向前/x 右/y 下：光轴方向 = [0,0,1]（相机系）')
print('      x 向前/y 左/z 上：光轴方向 = [1,0,0]（相机系）')
print('      同一个物理光轴在两种约定下的坐标差 90°，'
      '不换算直接喂给同一份代码 = 完全不同的位姿')
u_img = np.array([640.0, 480.0])
du = np.array([1.0, 0.0])
dv = np.array([0.0, 1.0])
print('  (6) 图像 y 向下：右移 1 像素 du =', du, '，下移 1 像素 dv =', dv)
print('      若按数学惯例把 y 当向上，dv 应写成', np.array([0.0, -1.0]),
      '否则整幅图的畸变主点会上下颠倒')

R_half = expSO3([0.0, 0.0, np.pi / 2.0])
T_half = mk_T(R_half, [0.0, 0.0, 0.0])
rot_pt = apply_T(T_half, [[0.10, 0.0, 1.0]])[0, :2]
print('  绕 z 转 +90° 后 (0.10, 0) →', rot_pt, '（图像里是「左移变上移」）')
assert abs(float(rot_pt[0])) < 1e-15 and abs(float(rot_pt[1]) - 0.10) < 1e-15
print('  结论：这六处的共同点是「约定没有对错，只有一致」；'
      '唯一可行的防御是给每个变换起一个方向明确的名字，'
      '并在交接处做一次数值回代')



# -*- coding: utf-8 -*-
# 补课 A6 · 工程工具链 —— 本章自证脚本（第三分片：[8]–[9]）


# ------------------------------------ [8] 复刻 OpenCV calib3d 的投影约定
hdr(8, 'OpenCV calib3d 的约定：rvec / tvec / K / dist 各是什么')


def project_points(K, dist, rvec, tvec, X_world):
    """OpenCV projectPoints 的完整复刻（径向 + 切向，系数顺序 k1,k2,p1,p2,k3）。"""
    R = expSO3(rvec)
    Xc = X_world @ R.T + np.asarray(tvec, dtype=float)
    xn = Xc[:, :2] / Xc[:, 2:3]
    k1, k2, p1, p2, k3 = dist
    r2 = np.sum(xn * xn, axis=1)
    radial = 1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd0 = xn[:, 0] * radial + 2.0 * p1 * xn[:, 0] * xn[:, 1] \
        + p2 * (r2 + 2.0 * xn[:, 0] ** 2)
    xd1 = xn[:, 1] * radial + p1 * (r2 + 2.0 * xn[:, 1] ** 2) \
        + 2.0 * p2 * xn[:, 0] * xn[:, 1]
    u = K[0, 0] * xd0 + K[0, 2]
    v = K[1, 1] * xd1 + K[1, 2]
    return np.stack([u, v], axis=1)


fx = fy = 1200.0
cx, cy = 640.0, 480.0
K_true = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
dist_true = (0.25, -0.08, 0.004, -0.002, 0.0)
rvec_true = np.array([0.10, -0.15, 0.05])
tvec_true = np.array([0.02, -0.01, 0.45])
print('  fx=fy=%.1f  cx,cy=%.1f,%.1f   图像 1280×960' % (fx, cx, cy))
print('  dist_true (k1,k2,p1,p2,k3) =', dist_true)

cols, rows, pitch = 9, 7, 0.02
X_grid = np.array([[i * pitch, j * pitch, 0.0]
                   for j in range(rows) for i in range(cols)])
print('  棋盘内角点 %d×%d，格间距 %.3f m，共 %d 点'
      % (cols, rows, pitch, X_grid.shape[0]))
uv_clean = project_points(K_true, dist_true, rvec_true, tvec_true, X_grid)
uv_meas = uv_clean + 0.2 * np.random.randn(*uv_clean.shape)
in_view = np.all((uv_meas > 0.0) & (uv_meas < np.array([1280.0, 960.0])), axis=1)
print('  投影结果 u ∈ [%.2f, %.2f]  v ∈ [%.2f, %.2f]  全部在画幅内 = %s'
      % (uv_meas[:, 0].min(), uv_meas[:, 0].max(),
         uv_meas[:, 1].min(), uv_meas[:, 1].max(), bool(np.all(in_view))))
assert np.all(in_view)

uv_again = project_points(K_true, dist_true, rvec_true, tvec_true, X_grid)
print('  同一组参数重投影，与 uv_clean 的最大差 = %.3e'
      % float(np.max(np.abs(uv_again - uv_clean))))
assert np.max(np.abs(uv_again - uv_clean)) < 1e-12

theta_rvec = float(np.linalg.norm(rvec_true))
print('  ‖rvec‖ = %.6f rad = %.4f deg，θ(n) = %.6f rad'
      % (theta_rvec, np.degrees(theta_rvec), theta_rvec))
print('  expSO3(rvec) 是否等于 Rodrigues(rvec)  = %s'
      % np.allclose(expSO3(rvec_true), expSO3(theta_rvec * rvec_true / theta_rvec)))
assert abs(np.linalg.norm(theta_rvec * rvec_true / theta_rvec) - theta_rvec) < 1e-15

n_dir = rvec_true / theta_rvec
R_true = expSO3(rvec_true)
print('  把 rvec 当成「欧拉角 xyz」用的后果（同一个方向 n，扫 θ）：')
ang_small = None
ang_large = None
for th_i in (0.187083, 0.6, 1.2, 2.5):
    wv = n_dir * th_i
    R_a = expSO3(wv)
    R_b = expSO3([wv[0], 0, 0]) @ expSO3([0, wv[1], 0]) @ expSO3([0, 0, wv[2]])
    ang_i = np.degrees(float(np.linalg.norm(logSO3(R_a.T @ R_b))))
    print('    θ = %.6f rad (%7.3f deg) → 两种理解差 %8.4f deg'
          % (th_i, np.degrees(th_i), ang_i))
    if th_i == 0.187083:
        ang_small = ang_i
    ang_large = ang_i
assert ang_small < 1.0
assert ang_large > 10.0

C_world = -R_true.T @ tvec_true
resid_center = R_true @ C_world + tvec_true
print('  相机中心（世界系）−Rᵀt =', C_world)
print('  把它代回 X_cam = R·C + t：', resid_center, '（应为 0）')
assert np.max(np.abs(resid_center)) < 1e-16

X_axis = (C_world + R_true.T @ np.array([0.0, 0.0, 0.5]))[None, :]
uv_axis = project_points(K_true, dist_true, rvec_true, tvec_true, X_axis)
print('  光轴上 Z=0.5 m 的点投影到 =', uv_axis[0], '（应为主点 %.1f,%.1f）' % (cx, cy))
assert np.max(np.abs(uv_axis[0] - np.array([cx, cy]))) < 1e-9

uv_mm = project_points(K_true, dist_true, rvec_true, tvec_true * 1000.0, X_grid)
rms_mm = float(np.sqrt(np.mean(np.sum((uv_mm - uv_meas) ** 2, axis=1))))
print('  tvec 单位写错（米当成毫米，×1000 后）：重投影 RMS = %.4f px' % rms_mm)
assert rms_mm > 100.0

g_uv = np.linspace(-0.35, 0.35, 20)
gu, gv = np.meshgrid(g_uv, g_uv)
Z_field = 0.60
Xn_field = np.stack([gu.ravel() * Z_field, gv.ravel() * Z_field,
                     np.full(gu.size, Z_field)], axis=1)
X_field = (Xn_field - tvec_true) @ R_true
uv_field_clean = project_points(K_true, dist_true, rvec_true, tvec_true, X_field)
uv_field = uv_field_clean + 0.2 * np.random.randn(*uv_field_clean.shape)
in_field = np.all((uv_field > 0.0) & (uv_field < np.array([1280.0, 960.0])), axis=1)
print('  覆盖全视场的点阵：%d 点，u ∈ [%.1f, %.1f]  v ∈ [%.1f, %.1f]'
      % (gu.size, uv_field[:, 0].min(), uv_field[:, 0].max(),
         uv_field[:, 1].min(), uv_field[:, 1].max()))
print('    全部在画幅内 = %s' % bool(np.all(in_field)))
assert np.all(in_field)


def rms_field(dist):
    uv = project_points(K_true, dist, rvec_true, tvec_true, X_field)
    return float(np.sqrt(np.mean(np.sum((uv - uv_field) ** 2, axis=1))))


rms_clean = rms_field(dist_true)
rms_swap = rms_field((dist_true[2], dist_true[3],
                      dist_true[0], dist_true[1], dist_true[4]))
rms_radial = rms_field((dist_true[0], dist_true[1], 0.0, 0.0, dist_true[4]))
rms_nodist = rms_field((0.0, 0.0, 0.0, 0.0, 0.0))
print('  用错畸变模型时的重投影 RMS（观测本身带 0.2 px 噪声）：')
print('    顺序正确                       = %.4f px' % rms_clean)
print('    (p1,p2,k1,k2,k3) 当成正确顺序 = %.4f px' % rms_swap)
print('    只留径向、丢掉切向             = %.4f px' % rms_radial)
print('    完全忽略畸变                   = %.4f px' % rms_nodist)
assert rms_clean < 0.3
assert rms_swap > 10.0
assert rms_radial > 1.0
assert rms_nodist > 10.0
print('  结论：K 是像素、X 与 tvec 同单位（这里是米）、rvec 是 θ·n、'
      '畸变顺序是 k1,k2,p1,p2,k3；这四件事错任何一件，'
      '重投影残差都会从 0.2 px 级跳到 1 px 甚至几十 px')


# ------------------------------- [9] stereoCalibrate 的 R,T 方向与角度单位
hdr(9, 'stereoCalibrate 的 R,T 是哪个方向，以及「度 / 弧度」的代价')
W_sc = np.array([0.02, 0.35, -0.01])          # R 的旋转向量（模长 = θ）
T_c2_c1_true = mk_T(expSO3(W_sc), [0.12, -0.005, 0.01])
R_sc = T_c2_c1_true[:3, :3]
T_sc = T_c2_c1_true[:3, 3]
print('  stereoCalibrate 返回的 R,T 满足 X_c2 = R·X_c1 + T：把 cam1 系的点变到 cam2 系')
print('    （即「cam1 相对于 cam2」的位姿：T = cam1 原点在 cam2 系下的坐标）')
print('    R =')
print(R_sc)
print('    T =', T_sc)
p_c1 = np.array([0.03, -0.02, 0.80])
p_c2 = R_sc @ p_c1 + T_sc
p_c2_alt = apply_T(T_c2_c1_true, p_c1)[0]
print('  用两种写法算同一个点，最大差 = %.3e' % float(np.max(np.abs(p_c2 - p_c2_alt))))
assert np.max(np.abs(p_c2 - p_c2_alt)) < 1e-16

c2_in_c1 = -R_sc.T @ T_sc                     # cam2 原点在 cam1 系下
print('  cam1 原点在 cam2 系下 = T         =', T_sc)
print('  cam2 原点在 cam1 系下 = −RᵀT      =', c2_in_c1)
print('    两者模长都 = %.6f m（= 基线 %.6f m，旋转不改变长度）'
      % (np.linalg.norm(c2_in_c1), np.linalg.norm(T_sc)))
axis = W_sc / np.linalg.norm(W_sc)
theta_R = np.degrees(np.linalg.norm(W_sc))
axis_angle_deg = np.degrees(np.arccos(np.clip(
    axis @ T_sc / np.linalg.norm(T_sc), -1, 1)))
ang_tt = np.degrees(np.arccos(np.clip(
    c2_in_c1 @ T_sc / (np.linalg.norm(c2_in_c1) * np.linalg.norm(T_sc)), -1, 1)))
print('  若把 T 当成「cam1 系里的基线方向」直接用：与 −RᵀT 夹角 %.2f deg'
      % ang_tt)
print('    θ(R) = %.2f deg，T 与转轴夹角 %.2f deg（基本垂直）⇒ 180 − θ(R) = %.2f deg'
      % (theta_R, axis_angle_deg, 180.0 - theta_R))
d_base = float(np.linalg.norm(c2_in_c1 - T_sc))
print('    位置偏差 = %.6f m' % d_base)
assert abs(np.linalg.norm(c2_in_c1) - np.linalg.norm(T_sc)) < 1e-15
assert d_base > 0.05

theta_deg = 20.0
R_deg = expSO3(np.array([0.0, 0.0, theta_deg]))
R_rad = expSO3(np.array([0.0, 0.0, np.radians(theta_deg)]))
ang_mix = np.degrees(float(np.linalg.norm(logSO3(R_rad.T @ R_deg))))
print('  把 20 deg 当成 20 rad 传给罗德里格斯：与正确旋转差 %.4f deg' % ang_mix)
print('    20 rad 折回 [0,2π) = %.4f rad = %.4f deg（原来的 20 deg 已经无影无踪）'
      % (np.fmod(20.0, 2 * np.pi), np.degrees(np.fmod(20.0, 2 * np.pi))))
assert ang_mix > 40.0

print('  小角度下的剂量：把 1 deg 写成 1 rad 时，'
      '实际转过的角是 %.4f deg（差 %.4f deg）'
      % (np.degrees(1.0), np.degrees(1.0) - 1.0))
print('    → 在 Z=1 m 处，1 deg 的旋转造成的位置误差 = %.4f mm'
      % (1000.0 * np.tan(np.radians(1.0))))
print('  结论：R,T 把 cam1 系的点变到 cam2 系（X_c2 = R·X_c1 + T），'
      'T 是「cam1 原点在 cam2 系下」；要在 cam1 系里表示基线要用 −RᵀT。'
      '角度单位混用在小角度下不会报错，只会让结果悄悄偏掉 ~57 倍')



# -*- coding: utf-8 -*-
# 补课 A6 · 工程工具链 —— 本章自证脚本（第四分片：[10]–[12]）


# ------------------------------------------- [10] Eigen 的四个固定习惯
hdr(10, 'Eigen 的四个固定习惯：列主序、四元数 w 在前、Isometry、原地归一化')
M = np.arange(1.0, 13.0).reshape(3, 4)
row_flat = M.reshape(-1)
col_flat = M.reshape(-1, order='F')
print('  M =')
print(M)
print('  Eigen 默认列主序，内存里依次是        =', col_flat)
print('  numpy 默认行主序，内存里依次是       =', row_flat)
print('  把列主序缓冲按 numpy 默认读回来       =')
print(col_flat.reshape(3, 4))
print('  正确的读法（order="F"）=')
print(col_flat.reshape(3, 4, order='F'))
assert np.allclose(col_flat.reshape(3, 4, order='F'), M)
assert not np.allclose(col_flat.reshape(3, 4), M)
assert np.allclose(col_flat[:3], M[:, 0])
print('  结论：Eigen 的 double* 直接 memcpy 给 numpy，'
      '要么用 order="F"，要么在 Eigen 侧用 RowMajor')
print('')

R_q = expSO3(np.array([0.40, -0.30, 0.60]))
q_wxyz = quat_from_R(R_q)
q_wrong = np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
R_wrong = R_from_quat(q_wrong)
ang_q = np.degrees(float(np.linalg.norm(logSO3(R_q.T @ R_wrong))))
print('  Eigen 的四元数构造是 Quaterniond(w, x, y, z)：w 在最前面')
print('    正确的 q(w,x,y,z) =', q_wxyz)
print('    把 (x,y,z,w) 当 (w,x,y,z) 用：旋转差 %.4f deg' % ang_q)
assert ang_q > 10.0
assert abs(np.linalg.norm(q_wxyz) - 1.0) < 1e-15

q_unnorm = q_wxyz * 1.7
R_unnorm = R_from_quat(q_unnorm)
print('  四元数长度不是 1（乘了 1.7）时，'
      'R_from_quat 里的归一化把误差压到 %.3e'
      % float(np.max(np.abs(R_unnorm - R_q))))
assert np.max(np.abs(R_unnorm - R_q)) < 1e-15
R_from_raw = np.array([
    [1 - 2 * (q_unnorm[2] ** 2 + q_unnorm[3] ** 2), 0.0, 0.0],
    [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
print('    若不归一化直接套公式，R[0,0] = 1−2(y²+z²) = %.4f'
      '（正确 %.4f，偏差 %.4f，而旋转矩阵元素本该落在 [−1,1]）'
      % (R_from_raw[0, 0], R_q[0, 0], R_from_raw[0, 0] - R_q[0, 0]))
assert abs(R_from_raw[0, 0] - R_q[0, 0]) > 0.3

Rb = expSO3(np.array([0.1, 0.2, -0.3]))
tb = np.array([0.5, -0.1, 0.2])
T_rigid = mk_T(Rb, tb)
S_affine = mk_T(1.5 * Rb, tb)
inv_affine_true = np.linalg.inv(S_affine)
inv_as_isometry = inv_T(S_affine)
d_aff = float(np.max(np.abs(inv_affine_true - inv_as_isometry)))
print('  Isometry3d 的逆是「转置」，Affine3d 的逆是「通用求逆」')
print('    带 1.5 倍缩放的 4×4：真逆 与 当成刚体求的逆 差 %.6f' % d_aff)
print('    （Eigen 的 Isometry3d 不允许有缩放，'
      '所以这个错误通常发生在「从别的库搬数据过来」时）')
assert d_aff > 0.5
print('  结论：Eigen 侧的四个固定习惯是列主序、w 在前、Isometry 无缩放、'
      'normalize() 是原地改名、normalized() 才返回新对象')


# ---------------------------------- [11] ROS 2 TF 的方向、链、时间戳
hdr(11, 'ROS 2 TF：lookupTransform 的方向、变换链、时间戳与单位')
T_odom_base = mk_T(expSO3([0.0, 0.0, 0.40]), np.array([1.00, 0.50, 0.0]))
T_base_cam = mk_T(expSO3([0.10, -0.20, 0.05]), np.array([0.15, 0.02, 0.30]))
T_odom_cam = T_odom_base @ T_base_cam
p_cam = np.array([0.04, -0.03, 0.55])
p_odom_true = apply_T(T_odom_cam, p_cam)[0]
p_odom_rev = apply_T(inv_T(T_odom_cam), p_cam)[0]
d_tf = float(np.linalg.norm(p_odom_true - p_odom_rev))
print('  tf2 的 lookupTransform(target="odom", source="camera") 返回 T_odom←camera')
print('    点在 camera 系 =', p_cam)
print('    正确（T_odom←camera）  =', p_odom_true)
print('    写反（T_camera←odom）  =', p_odom_rev)
print('    偏差 = %.6f m' % d_tf)
assert d_tf > 0.5

T_tf_wrong = mk_T(T_odom_cam[:3, :3], T_odom_cam[:3, 3])
print('  camera 原点在 odom 系下的位置：')
print('    从 T_odom←camera 取 −Rᵀt =',
      -T_odom_cam[:3, :3].T @ T_odom_cam[:3, 3])
print('    直接取 t 列（最容易犯的错）=', T_tf_wrong[:3, 3])
d_cam_pos = float(np.linalg.norm(
    (-T_odom_cam[:3, :3].T @ T_odom_cam[:3, 3]) - T_tf_wrong[:3, 3]))
print('    偏差 = %.6f m' % d_cam_pos)
assert d_cam_pos > 0.5

v_x, w_z = 0.30, 0.20
T_move = mk_T(expSO3([0.0, 0.0, w_z * 0.05]), np.array([v_x * 0.05, 0.0, 0.0]))
T_odom_base_t1 = T_odom_base @ T_move
T_odom_cam_t1 = T_odom_base_t1 @ T_base_cam
p_now = apply_T(T_odom_cam, p_cam)[0]
p_later_ok = apply_T(T_odom_cam_t1, p_cam)[0]
p_later_stale = apply_T(T_odom_cam, p_cam)[0]
d_stale = float(np.linalg.norm(p_later_ok - p_later_stale))
print('  时间戳：机器人以 %.2f m/s 平移、%.2f rad/s 旋转，'
      'Δt = 0.05 s' % (v_x, w_z))
print('    平移贡献 = %.6f m，旋转贡献 ≈ %.6f m'
      % (v_x * 0.05, np.linalg.norm(T_odom_cam[:3, 3]) * w_z * 0.05))
print('    用旧时刻的 TF 处理新时刻的点：偏差 = %.6f m' % d_stale)
assert d_stale > 0.010

T_rpy = expSO3([0, 0, 0.20]) @ expSO3([0, 0.10, 0]) @ expSO3([0.05, 0, 0])
T_ryp = expSO3([0, 0.10, 0]) @ expSO3([0, 0, 0.20]) @ expSO3([0.05, 0, 0])
ang_rpy = np.degrees(float(np.linalg.norm(logSO3(T_rpy[:3, :3].T @ T_ryp[:3, :3]))))
print('  static_transform_publisher 的 yaw-pitch-roll 对应 Rz·Ry·Rx')
print('    如果按 pitch-yaw-roll 顺序拼：旋转差 %.6f deg' % ang_rpy)
assert ang_rpy > 1.0

print('  TF 的单位：长度米、角度弧度、时间秒')
t_sec = 1700000000.0
t_as_ms = t_sec * 1000.0
print('    把秒当毫秒：%.1f → %.1f（差 %.1f 秒 = %.1f 小时）'
      % (t_sec, t_as_ms, t_as_ms - t_sec, (t_as_ms - t_sec) / 3600.0))
print('  结论：TF 的三个高频 bug 是「方向反」「用错时间戳」「单位混用」，'
      '它们都不会报错，只会在结果里体现为米级或小时级的偏差')


# --------------------------- [12] 调试：残差统计、离群点、协方差、跳变
hdr(12, '调试三件套：残差的分位数、鲁棒的 σ、以及跳变检测')
n_obs = 300
sigma_obs = 0.20
res = sigma_obs * np.random.randn(n_obs, 2)
n_out = 30
res[:n_out] += 3.5 * sigma_obs * (np.random.rand(n_out, 2) - 0.5) * 4.0
r_norm = np.linalg.norm(res, axis=1)
qs = np.percentile(r_norm, [50, 90, 95, 99, 100])
print('  %d 个残差，其中 %d 个被人为污染（%d%%）' % (n_obs, n_out, 100 * n_out // n_obs))
print('    分位数 p50/p90/p95/p99/max = '
      + '  '.join('%.4f' % q for q in qs))
print('    RMS = %.4f px' % float(np.sqrt(np.mean(r_norm ** 2))))
sigma_std = float(np.std(r_norm))
sigma_mad = float(1.4826 * np.median(np.abs(r_norm - np.median(r_norm))))
print('    用 std 估 σ          = %.4f px（被离群点抬高）' % sigma_std)
print('    用 1.4826×MAD 估 σ   = %.4f px（真值 0.2×√2 ≈ %.4f）'
      % (sigma_mad, sigma_obs * np.sqrt(2.0)))
assert sigma_std > 1.5 * sigma_mad

rx = res[:, 0]
sigma_x_std = float(np.std(rx))
sigma_x_mad = float(1.4826 * np.median(np.abs(rx - np.median(rx))))
print('  只看 x 分量（单个自由度）：')
print('    np.std 估 σ        = %.4f px（被离群点抬高）' % sigma_x_std)
print('    1.4826×MAD 估 σ    = %.4f px（真值 %.4f）' % (sigma_x_mad, sigma_obs))
assert sigma_x_std > 1.3 * sigma_x_mad
assert abs(sigma_x_mad - sigma_obs) < 0.08

thr_mad = 3.0 * sigma_x_mad
n_flag = int(np.sum(np.abs(rx) > thr_mad))
print('    |x| > 3×MAD (%.4f) 的点数 = %d（注入 %d 个）'
      % (thr_mad, n_flag, n_out))
assert n_flag >= n_out // 2

chi2_all = np.sum((res / sigma_obs) ** 2, axis=1)
chi2_clean = np.sum((res[n_out:] / sigma_obs) ** 2, axis=1)
q_all = float(np.percentile(chi2_all, 95))
q_clean = float(np.percentile(chi2_clean, 95))
print('  chi²（2 自由度）p95：全部样本 = %.4f，剔掉污染后 = %.4f'
      '（理论 5.9915）' % (q_all, q_clean))
assert q_all > 3.0 * 5.9915
assert abs(q_clean - 5.9915) < 2.0

pts = np.random.randn(400, 2) @ np.array([[1.0, 0.0], [0.0, 1.0]]) * 0.5
pts[:, 1] += 0.8 * pts[:, 0]
cov_pts = np.cov(pts.T)
w_eig, V_eig = np.linalg.eigh(cov_pts)
print('  协方差椭圆：Σ =')
print(cov_pts)
print('    特征值 =', w_eig, ' 主轴长(2√λ) =', 2.0 * np.sqrt(w_eig))
print('    主轴方向 =', V_eig[:, 1], '（与 x 轴夹角 %.2f deg）'
      % np.degrees(np.arctan2(V_eig[1, 1], V_eig[0, 1])))
assert w_eig[0] > 0.0 and w_eig[1] > w_eig[0]
assert 20.0 < np.degrees(np.arctan2(V_eig[1, 1], V_eig[0, 1])) < 70.0

n_frame = 200
T_frames = []
cur = mk_T(np.eye(3), np.zeros(3))
for i in range(n_frame):
    step = mk_T(expSO3([0.002, -0.001, 0.003]), np.array([0.01, 0.002, 0.0]))
    cur = cur @ step
    T_frames.append(cur)
BAD_FRAME = 137
T_frames[BAD_FRAME] = T_frames[BAD_FRAME] @ mk_T(
    expSO3([0.0, 0.0, np.radians(8.0)]), np.array([0.05, 0.0, 0.0]))
T_frames = np.array(T_frames)
rel = np.array([inv_T(T_frames[i]) @ T_frames[i + 1] for i in range(n_frame - 1)])
jump_t = np.array([np.linalg.norm(T[:3, 3]) for T in rel])
jump_r = np.array([np.degrees(np.linalg.norm(logSO3(T[:3, :3]))) for T in rel])
print('  轨迹跳变检测：%d 帧，在第 %d 帧注入 8 deg + 5 cm 的跳变'
      % (n_frame, BAD_FRAME))
print('    每帧平移增量：中位数 %.6f m，最大 %.6f m（第 %d 条边上）'
      % (np.median(jump_t), jump_t.max(), int(np.argmax(jump_t))))
print('    每帧旋转增量：中位数 %.6f deg，最大 %.6f deg（第 %d 条边上）'
      % (np.median(jump_r), jump_r.max(), int(np.argmax(jump_r))))
print('    边 i 连接帧 i 与 i+1，所以第 %d 帧的跳变出现在第 %d 条边上'
      % (BAD_FRAME, BAD_FRAME - 1))
assert int(np.argmax(jump_t)) == BAD_FRAME - 1
assert int(np.argmax(jump_r)) == BAD_FRAME - 1
print('  结论：调试不是「看图像」，而是「把残差变成一个数再看它的分布」；'
      '分位数、MAD、chi²、协方差特征值、log(ΔT) 的模长，这五个量先跑一遍，'
      '90% 的拼接错误会自己跳出来')



# -*- coding: utf-8 -*-
# 补课 A6 · 工程工具链 —— 本章自证脚本（第五分片：[13] 汇总）


# ------------------------------- [13] 断言汇总：用一组新数据再走一遍
hdr(13, '断言汇总：把全章结论用一组新数据再走一遍')
import ast
import io
import os

R_c = expSO3(np.array([0.31, -0.22, 0.47]))
P_c = np.random.randn(5, 3)
d_c = float(np.max(np.abs(P_c @ R_c.T - np.array([R_c @ p for p in P_c]))))
print('  (1) 批量左乘 P @ R.T 与逐点循环：%.3e' % d_c)
assert d_c < 1e-15

A_c = np.asfortranarray(np.random.randn(3, 3))
print('  (2) F 序数组：ravel(order="K") 是视图 = %s，reshape(-1) 是视图 = %s'
      % (np.shares_memory(A_c, A_c.ravel(order='K')),
         np.shares_memory(A_c, A_c.reshape(-1))))
assert np.shares_memory(A_c, A_c.ravel(order='K'))
assert not np.shares_memory(A_c, A_c.reshape(-1))

w_c = np.array([0.9, -1.1, 0.7])
d_rl = float(np.linalg.norm(logSO3(expSO3(w_c)) - w_c))
print('  (3) exp/log 往返（θ = %.4f rad）：%.3e' % (np.linalg.norm(w_c), d_rl))
assert d_rl < 1e-15

T_c = mk_T(expSO3(np.array([0.2, 0.3, -0.1])), np.array([1.0, -2.0, 3.0]))
d_inv = float(np.max(np.abs(inv_T(T_c) @ T_c - np.eye(4))))
print('  (4) 闭式逆 inv_T：max|T⁻¹T − I| = %.3e' % d_inv)
assert d_inv < 1e-15

P5 = np.random.randn(4, 3)
d_ch = float(np.max(np.abs(apply_T(T_c @ T_c, P5)
                           - apply_T(T_c, apply_T(T_c, P5)))))
print('  (5) 链式变换与两次单步：%.3e' % d_ch)
assert d_ch < 1e-14

d_pj = float(np.max(np.abs(project_points(K_true, dist_true, rvec_true,
                                          tvec_true, X_grid) - uv_clean)))
print('  (6) project_points 自洽：%.3e' % d_pj)
assert d_pj < 1e-12

print('  (7) 畸变顺序错时的重投影 RMS = %.4f px（> 10）' % rms_swap)
assert rms_swap > 10.0

print('  (8) TF 方向写反的偏差 = %.6f m（> 0.5）' % d_tf)
assert d_tf > 0.5

print('  (9) 鲁棒 σ：std = %.4f，MAD = %.4f（std 更大 = %s）'
      % (sigma_x_std, sigma_x_mad, sigma_x_std > sigma_x_mad))
assert sigma_x_std > sigma_x_mad

print('  (10) 跳变定位：argmax 在第 %d 条边，注入帧 %d'
      % (int(np.argmax(jump_r)), BAD_FRAME))
assert int(np.argmax(jump_r)) == BAD_FRAME - 1

src = io.open(os.path.abspath(__file__), encoding='utf-8').read()
n_assert = sum(1 for nd in ast.walk(ast.parse(src)) if isinstance(nd, ast.Assert))
print('')
print('全部断言通过。共 %d 条。' % n_assert)
print('[PASS] 补课 A6 全部自证通过')
