"""
Реализация алгоритмов оценки ориентации по данным гироскопа и акселерометра.

Соглашения
----------
* Кватернион q = (w, x, y, z), ||q|| = 1, задаёт поворот "связанная -> земная":
  r_world = R(q) r_body,  R(q) = qmat(q).
* Гироскоп измеряет угловую скорость omega в связанной СК.
* Акселерометр измеряет удельную силу. В покое
      a = G * up_body,   up_body = R(q)^T e_z,   g_world = (0, 0, -G),
  т.е. a = -R(q)^T g_world (в земной СК ось z направлена вверх).

Все функции возвращают массив кватернионов (n, 4) на временах IMU-выборки.
"""
import numpy as np

from loader import (G, euler_to_quat, q_log, qconj, qexp, qmat, qmul, qnorm,
                    quat_to_euler)

E_Z = np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- вспомогательное
def skew(v):
    """Кососимметрическая матрица [v]x для одного вектора."""
    v = np.asarray(v, float)
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def up_body(q):
    """Единичный вектор "вверх" (против гравитации) в связанной СК."""
    q = np.atleast_2d(q)
    R = qmat(q)
    return np.einsum('nji,j->ni', R, E_Z)


def qslerp(qa, qb, s):
    """Сферическая интерполяция (кратчайшая дуга)."""
    qa = qnorm(qa); qb = qnorm(qb)
    d = float(np.dot(qa, qb))
    if d < 0.0:
        qb = -qb; d = -d
    d = min(d, 1.0)
    if d > 0.9995:
        return qnorm(qa + s * (qb - qa))
    th = np.arccos(d)
    return qnorm((np.sin((1 - s) * th) * qa + np.sin(s * th) * qb) / np.sin(th))


def error_decomp(q_est, q_gt):
    """
    Разложение ошибки ориентации на наклон и курс.

    Вектор ошибки вычисляется в земной СК:  r = log(q_gt ⊗ q_est^-1).
    Курс -- вертикальная составляющая r_z, наклон -- норма горизонтальной части.
    Возвращает (tilt_deg, head_deg, total_deg).
    """
    q_est = np.atleast_2d(qnorm(q_est)); q_gt = np.atleast_2d(qnorm(q_gt))
    qe = qmul(q_gt, qconj(q_est))
    qe = np.where(qe[:, :1] < 0, -qe, qe)
    r = q_log(qe)                                # (n,3), |r| <= pi
    head = np.degrees(r[:, 2])
    tilt = np.degrees(np.linalg.norm(r[:, :2], axis=1))
    total = np.degrees(np.linalg.norm(r, axis=1))
    return tilt, head, total


# ---------------------------------------------------------------- базовые методы
def propagate(q0, gyro, dt, bias=None):
    """Чистое интегрирование гироскопа: q_{k+1} = q_k ⊗ exp(dt/2 (w - b))."""
    n = len(gyro)
    w = gyro - (0.0 if bias is None else bias)
    inc = qexp(0.5 * dt[1:, None] * w[1:])
    q = np.empty((n, 4))
    cur = qnorm(q0)
    q[0] = cur
    for k in range(n - 1):
        cur = qmul(cur, inc[k])
        cur /= np.linalg.norm(cur)
        q[k + 1] = cur
    return q


def gyro_integration(imu, q0=None, bias=None, dt=None):
    """Базовая линия: интегрирование гироскопа без коррекции."""
    dt = np.gradient(imu['t']) if dt is None else dt
    if q0 is None:
        q0 = np.array([1.0, 0.0, 0.0, 0.0])
    return propagate(q0, imu['gyro'], dt, bias)


def accel_angles(acc):
    """Крен и тангаж из показаний акселерометра (u = a/|a| = R^T e_z)."""
    u = acc / np.linalg.norm(acc, axis=1, keepdims=True)
    pitch = -np.arcsin(np.clip(u[:, 0], -1, 1))
    roll = np.arctan2(u[:, 1], u[:, 2])
    return roll, pitch


def inclinometer(imu):
    """Оценка наклона напрямую по акселерометру (курс не наблюдается, yaw = 0)."""
    roll, pitch = accel_angles(imu['acc'])
    return euler_to_quat(np.stack([roll, pitch, np.zeros(len(roll))], -1))


# ---------------------------------------------------------------- комплементарный
def complementary(imu, tau=0.5, bias=None, dt=None, q0=None):
    """
    Комплементарный фильтр в кватернионной форме (корректно при больших углах):

        q_gyro = q ⊗ exp(dt/2 (w - b))
        q_acc  = наклон по акселерометру (курс взят из q_gyro)
        q      = slerp(q_gyro, q_acc, K),   K = Ts / (tau + Ts)

    При K -> 0 фильтр вырождается в интегрирование гироскопа,
    при K -> 1 -- в чистый инклинометр.
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro'] - (0.0 if bias is None else bias)
    a = imu['acc']
    u_meas = a / np.linalg.norm(a, axis=1, keepdims=True)
    if q0 is None:
        q0 = inclinometer(dict(acc=a[:1]))[0]
    n = len(t)
    q = np.empty((n, 4))
    q[0] = qnorm(q0)
    cur = q[0].copy()
    for k in range(1, n):
        Ts = dt[k]
        K = Ts / (tau + Ts)
        cur = qmul(cur, qexp(0.5 * Ts * gyro[k]))
        cur /= np.linalg.norm(cur)
        y = quat_to_euler(cur)[2]
        um = u_meas[k]
        r_a = np.arctan2(um[1], um[2])
        p_a = -np.arcsin(np.clip(um[0], -1, 1))
        q_acc = euler_to_quat([r_a, p_a, y])
        cur = qslerp(cur, q_acc, K)
        q[k] = cur
    return q


def complementary_euler(imu, tau=0.5, bias=None, dt=None, q0=None, unwrap=True):
    """
    "Наивная" скалярная форма из лекции:
        x(k) = (1-K)[x(k-1) + Ts*w(k)] + K*x_acc(k),  K = Ts/(tau+Ts),
    где w(k) подставляется как производная угла. Приводится для сравнения:
    корректен только при малых углах наклона.
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro'] - (0.0 if bias is None else bias)
    roll_a, pitch_a = accel_angles(imu['acc'])
    if q0 is None:
        roll, pitch, yaw = roll_a[0], pitch_a[0], 0.0
    else:
        roll, pitch, yaw = quat_to_euler(q0)
    n = len(t)
    q = np.empty((n, 4))
    q[0] = euler_to_quat([roll, pitch, yaw])
    for k in range(1, n):
        Ts = dt[k]
        K = Ts / (tau + Ts)
        # представитель измерения крена, ближайший к прогнозу (переход через +-180 deg)
        if unwrap:
            z_roll = roll_a[k] + 2 * np.pi * round((roll - roll_a[k]) / (2 * np.pi))
        else:
            z_roll = roll_a[k]
        roll = (1 - K) * (roll + Ts * gyro[k, 0]) + K * z_roll
        pitch = (1 - K) * (pitch + Ts * gyro[k, 1]) + K * pitch_a[k]
        yaw = yaw + Ts * gyro[k, 2]
        q[k] = euler_to_quat([roll, pitch, yaw])
    return q


# ---------------------------------------------------------------- Mahony / Madgwick
def mahony(imu, kp=0.5, ki=0.02, bias=None, dt=None, q0=None):
    """
    Явный комплементарный фильтр на SO(3). Ошибка e = a x u (вектор в связанной СК);
    коррекция q <- q ⊗ exp(dt kp e),  ḃ = -ki e.
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro']
    a = imu['acc'] / np.linalg.norm(imu['acc'], axis=1, keepdims=True)
    if q0 is None:
        q0 = inclinometer(dict(acc=imu['acc'][:1]))[0]
    n = len(t)
    q = np.empty((n, 4))
    q[0] = qnorm(q0)
    cur = q[0].copy()
    b = np.zeros(3) if bias is None else np.asarray(bias, float).copy()
    for k in range(1, n):
        Ts = dt[k]
        cur = qmul(cur, qexp(0.5 * Ts * (gyro[k] - b)))
        cur /= np.linalg.norm(cur)
        R = qmat(cur)
        u = R.T @ E_Z
        e = np.cross(a[k], u)
        if ki > 0:
            b -= ki * e * Ts
        cur = qmul(cur, qexp(Ts * kp * e))
        cur /= np.linalg.norm(cur)
        q[k] = cur
    return q


def madgwick(imu, beta=0.05, bias=None, dt=None, q0=None, scale_by_rate=True):
    """
    Фильтр Маджвика: шаг градиентного спуска по невязке направления гравитации.
        g = u x a,   q <- q ⊗ exp(-dt/2 * beta * ĝ)
    Как в лекции, шаг масштабируется нормой угловой скорости:
        beta_eff = beta (1 + |w|).
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro'] - (0.0 if bias is None else bias)
    a = imu['acc'] / np.linalg.norm(imu['acc'], axis=1, keepdims=True)
    if q0 is None:
        q0 = inclinometer(dict(acc=imu['acc'][:1]))[0]
    n = len(t)
    q = np.empty((n, 4))
    q[0] = qnorm(q0)
    cur = q[0].copy()
    for k in range(1, n):
        Ts = dt[k]
        cur = qmul(cur, qexp(0.5 * Ts * gyro[k]))
        cur /= np.linalg.norm(cur)
        R = qmat(cur)
        u = R.T @ E_Z
        g = np.cross(u, a[k])
        ng = np.linalg.norm(g)
        if ng > 1e-9:
            be = beta * ((1.0 + np.linalg.norm(gyro[k])) if scale_by_rate else 1.0)
            cur = qmul(cur, qexp(-0.5 * be * Ts * g / ng))
        cur /= np.linalg.norm(cur)
        q[k] = cur
    return q


# ---------------------------------------------------------------- error-state EKF
def eskf(imu, sigma_g=2e-2, sigma_bg=1e-4, sigma_a=0.1, gate=None,
         P0_theta_deg=5.0, P0_bias_dps=0.5, q0=None, dt=None, adapt_R=False):
    """
    Error-state EKF: состояние ошибки dx = [dtheta(3), dbg(3)].

    sigma_g   -- СКО шума гироскопа на отсчёт, рад/с
    sigma_bg  -- СКО случайного блуждания смещения, рад/с/sqrt(s)
    sigma_a   -- СКО шума направления гравитации (безразмерное, на компоненту)
    gate      -- порог | |a| - G | (м/с^2); при превышении коррекция пропускается
    adapt_R   -- увеличивать R пропорционально отклонению |a| от G
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro']
    acc = imu['acc']
    an = np.linalg.norm(acc, axis=1, keepdims=True)
    a_hat = acc / an
    n = len(t)
    if q0 is None:
        q0 = inclinometer(dict(acc=acc[:1]))[0]

    q = np.empty((n, 4))
    b_hist = np.zeros((n, 3))
    cur = qnorm(q0)
    bg = np.zeros(3)
    P = np.diag([(np.deg2rad(P0_theta_deg) ** 2)] * 3 +
                [(np.deg2rad(P0_bias_dps) ** 2)] * 3)
    Q = np.diag([sigma_g ** 2] * 3 + [sigma_bg ** 2] * 3)
    I3 = np.eye(3)
    I6 = np.eye(6)
    q[0] = cur
    for k in range(1, n):
        d = dt[k]
        w = gyro[k] - bg
        cur = qmul(cur, qexp(0.5 * d * w))
        cur /= np.linalg.norm(cur)

        F = np.zeros((6, 6))
        F[:3, :3] = I3 - skew(w) * d
        F[:3, 3:] = -I3 * d
        F[3:, 3:] = I3
        P = F @ P @ F.T + Q * d

        dev = abs(float(an[k]) - G)
        if gate is None or dev <= gate:
            Rk = sigma_a ** 2
            if adapt_R:
                Rk *= 1.0 + (dev / 0.3) ** 2
            R = qmat(cur)
            u = R.T @ E_Z
            H = np.hstack([skew(u), np.zeros((3, 3))])
            S = H @ P @ H.T + Rk * I3
            K = P @ H.T @ np.linalg.inv(S)
            r = a_hat[k] - u
            dx = K @ r
            P = (I6 - K @ H) @ P
            P = 0.5 * (P + P.T)
            cur = qmul(cur, qexp(dx[:3]))
            cur /= np.linalg.norm(cur)
            bg = bg + dx[3:]
        q[k] = cur
        b_hist[k] = bg
    return q, b_hist


# ---------------------------------------------------------------- UKF
def ukf(imu, sigma_g=2e-2, sigma_bg=1e-4, sigma_a=0.1, q0=None, dt=None,
        alpha=1e-2, beta=2.0, kappa=0.0, gate=None):
    """
    UKF для состояния x = [q(4), bg(3)]: 13 сигма-точек строятся как
    q ⊗ exp(dtheta), bg + dbg; модель измерения -- направление гравитации.
    Все операции над сигма-точками векторизованы.
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro']
    acc = imu['acc']
    an = np.linalg.norm(acc, axis=1, keepdims=True)
    a_hat = acc / an
    n = len(t)
    if q0 is None:
        q0 = inclinometer(dict(acc=acc[:1]))[0]
    nx = 6
    m = 2 * nx + 1
    lam = alpha ** 2 * (nx + kappa) - nx
    wm = np.full(m, 0.5 / (nx + lam))
    wc = wm.copy()
    wm[0] = lam / (nx + lam)
    wc[0] = lam / (nx + lam) + (1 - alpha ** 2 + beta)
    P = np.diag([np.deg2rad(5.0) ** 2] * 3 + [np.deg2rad(0.5) ** 2] * 3)
    Q = np.diag([sigma_g ** 2] * 3 + [sigma_bg ** 2] * 3)
    Rn = sigma_a ** 2 * np.eye(3)
    q = np.empty((n, 4))
    b_hist = np.zeros((n, 3))
    cur = qnorm(q0)
    bg = np.zeros(3)
    q[0] = cur
    I6 = np.eye(nx)
    # постоянная матрица "весов" для восстановления моментов
    off = np.zeros(m)
    for i in range(nx):
        off[1 + i] = 1.0
        off[1 + nx + i] = -1.0
    for k in range(1, n):
        d = dt[k]
        try:
            L = np.linalg.cholesky((nx + lam) * P)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky((nx + lam) * (P + 1e-12 * I6))
        X = np.empty((m, nx))
        X[0] = 0.0
        X[1:nx + 1] = L.T
        X[nx + 1:] = -L.T
        # --- предсказание (векторизовано)
        dth_p = X[:, :3]
        bgp = bg[None, :] + X[:, 3:]
        wb = gyro[k][None, :] - bgp               # (m,3)
        qs = qmul(qmul(cur[None, :], qexp(dth_p)), qexp(0.5 * d * wb))
        qs /= np.linalg.norm(qs, axis=1, keepdims=True)
        qm = qnorm((wm[:, None] * qs).sum(0))
        dth = q_log(qmul(qconj(qm)[None, :], qs))
        bm = (wm[:, None] * bgp).sum(0)
        dx = np.hstack([dth, bgp - bm[None, :]])
        Pp = (wc[:, None, None] * (dx[:, :, None] * dx[:, None, :])).sum(0) + Q * d
        # --- измерение: направление "вверх" в связанной СК
        Rall = qmat(qs)                          # (m,3,3)
        Z = np.einsum('mji,j->mi', Rall, E_Z)
        zm = (wm[:, None] * Z).sum(0)
        dz = Z - zm
        S = (wc[:, None, None] * (dz[:, :, None] * dz[:, None, :])).sum(0) + Rn
        Pxz = (wc[:, None, None] * (dx[:, :, None] * dz[:, None, :])).sum(0)
        cur, bg = qm, bm
        if gate is None or abs(float(an[k]) - G) <= gate:
            Kg = Pxz @ np.linalg.inv(S)
            dxk = Kg @ (a_hat[k] - zm)
            cur = qmul(cur, qexp(dxk[:3]))
            cur /= np.linalg.norm(cur)
            bg = bg + dxk[3:]
            P = Pp - Kg @ S @ Kg.T
            P = 0.5 * (P + P.T)
        else:
            P = Pp
        q[k] = cur
        b_hist[k] = bg
    return q, b_hist


# ---------------------------------------------------------------- линейный КФ
def kf_linear(imu, q0=None, sigma_w=0.02, sigma_b=1e-4, sigma_a=0.03,
              dt=None, use_acc_gain=True, bias_fixed=None):
    """
    Классический линейный фильтр Калмана для углов крена и тангажа.

    Модель (на каждую ось, как в лекции):
        состояние x = [theta, b],  theta' = omega_m - b,  b' = 0
        F = [[1, -dt], [0, 1]],  Q = diag(sigma_w^2*dt, sigma_b^2*dt)
        измерение z = theta_acc (по акселерометру), H = [1, 0], R = sigma_theta^2

    Модель измерения дополнена коэффициентом усиления шума 1/cos(theta)
    (из лекции: погрешность угла растёт как 1/cos(theta)); при use_acc_gain=False
    используется постоянное R.

    Рыскание наблюдать нечем, поэтому оно интегрируется по гироскопу
    (с вычитанием bias_fixed, если он задан).

    Возвращает (q, b_hist, K_hist, innov), где K_hist[:, 0] -- усиление по
    измерению для крена, K_hist[:, 1] -- для тангажа, innov -- невязки
    z - theta_hat по крену и тангажу (рад).
    """
    t = imu['t']
    dt = np.gradient(t) if dt is None else dt
    gyro = imu['gyro'].copy()
    if bias_fixed is not None:
        gyro = gyro - np.asarray(bias_fixed, float)
    roll_a, pitch_a = accel_angles(imu['acc'])
    n = len(t)
    if q0 is None:
        roll, pitch, yaw = roll_a[0], pitch_a[0], 0.0
    else:
        roll, pitch, yaw = quat_to_euler(q0)

    q = np.empty((n, 4))
    b_hist = np.zeros((n, 3))
    K_hist = np.zeros((n, 2))
    innov = np.zeros((n, 2))
    q[0] = euler_to_quat([roll, pitch, yaw])

    # ковариации: [угол, смещение] для крена и тангажа
    P = [np.diag([1e-4, 1e-6]), np.diag([1e-4, 1e-6])]
    b = [0.0, 0.0]
    ang = [roll, pitch]
    for k in range(1, n):
        d = dt[k]
        w = gyro[k]
        for i, wm in enumerate((w[0], w[1])):
            # --- прогноз
            ang[i] += (wm - b[i]) * d
            P[i] = np.array([[1.0, -d], [0.0, 1.0]]) @ P[i] @ np.array([[1.0, 0.0], [-d, 1.0]]) \
                + np.diag([sigma_w ** 2 * d, sigma_b ** 2 * d])
            # --- коррекция
            z = roll_a[k] if i == 0 else pitch_a[k]
            if use_acc_gain:
                c = max(np.cos(ang[1]), 0.05)
                R = (sigma_a / 9.81 / c) ** 2
            else:
                R = (sigma_a / 9.81) ** 2
            # выбор представителя измерения, ближайшего к прогнозу
            if i == 0:
                z = z + 2 * np.pi * round((ang[i] - z) / (2 * np.pi))
            S = P[i][0, 0] + R
            K0, K1 = P[i][0, 0] / S, P[i][1, 0] / S
            r = z - ang[i]
            innov[k, i] = r
            ang[i] += K0 * r
            b[i] += K1 * r
            P[i] = np.array([[(1 - K0) * P[i][0, 0], (1 - K0) * P[i][0, 1]],
                             [P[i][1, 0] - K1 * P[i][0, 0], P[i][1, 1] - K1 * P[i][0, 1]]])
            K_hist[k, i] = K0
        yaw += w[2] * d
        q[k] = euler_to_quat([ang[0], ang[1], yaw])
        b_hist[k] = [b[0], b[1], 0.0]
    return q, b_hist, K_hist, innov
