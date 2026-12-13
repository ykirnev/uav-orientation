"""Загрузка и подготовка реальной телеметрии EuRoC MAV (V1_01_easy)."""
import numpy as np, hashlib, os

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')

def _read_csv_cols(path):
    with open(path) as f:
        hdr = f.readline()
    names = [h.strip().lstrip('#').strip() for h in hdr.split(',')]
    arr = np.loadtxt(path, delimiter=',', skiprows=1)
    return names, arr

def load_imu():
    names, arr = _read_csv_cols(os.path.join(DATA, 'imu0_data.csv'))
    t = arr[:, 0] * 1e-9
    return dict(t=t, gyro=arr[:, 1:4], acc=arr[:, 4:7], names=names)

def load_gt():
    names, arr = _read_csv_cols(os.path.join(DATA, 'state_groundtruth_estimate0_data.csv'))
    t = arr[:, 0] * 1e-9
    q = arr[:, 4:8]                    # w,x,y,z  (S -> R)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    return dict(t=t, p=arr[:, 1:4], q=q, v=arr[:, 8:11],
                bg=arr[:, 11:14], ba=arr[:, 14:17], names=names)

# ---------- кватернионная алгебра (w,x,y,z) ----------
def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw*bw - ax*bx - ay*by - az*bz,
                     aw*bx + ax*bw + ay*bz - az*by,
                     aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw], axis=-1)

def qconj(q):
    q = np.asarray(q); out = q.copy(); out[..., 1:] *= -1; return out

def qnorm(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)

def qexp(rotvec):
    """exp: R^3 -> S^3, вектор осевого угла -> единичный кватернион."""
    rotvec = np.asarray(rotvec, dtype=float)
    th = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * th
    small = th < 1e-8
    ths = np.where(small, 1.0, th)
    w = np.where(small, 1.0 - th**2 / 8.0, np.cos(half))
    v = np.where(small, 0.5 - th**2 / 48.0, np.sin(half) / ths) * rotvec
    return np.concatenate([w, v], axis=-1)

def q_log(q):
    q = qnorm(q)
    w = np.clip(q[..., 0], -1.0, 1.0)[..., None]
    v = q[..., 1:]
    nv = np.linalg.norm(v, axis=-1, keepdims=True)
    small = nv < 1e-8
    ang = 2.0 * np.arctan2(nv, w)          # [0, 2*pi)
    ang = np.where(ang > np.pi, ang - 2*np.pi, ang)   # кратчайший поворот
    s = np.where(small, 2.0 / np.where(w > 0, 1.0, -1.0), ang / np.where(small, 1.0, nv))
    return s * v

def qmat(q):
    """Матрица R(q): r_R = R r_S."""
    q = qnorm(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1),
        np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
        np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], -2)

def mat2quat(R):
    R = np.asarray(R, float)
    if R.ndim == 2: R = R[None]
    tr = np.trace(R, axis1=-2, axis2=-1)
    q = np.zeros((len(R), 4))
    for i, M in enumerate(R):
        if tr[i] > 0:
            s = np.sqrt(tr[i] + 1.0) * 2
            q[i] = [0.25*s, (M[2,1]-M[1,2])/s, (M[0,2]-M[2,0])/s, (M[1,0]-M[0,1])/s]
        else:
            k = int(np.argmax(np.diag(M)))
            if k == 0:
                s = np.sqrt(1 + M[0,0]-M[1,1]-M[2,2]) * 2
                q[i] = [(M[2,1]-M[1,2])/s, 0.25*s, (M[0,1]+M[1,0])/s, (M[0,2]+M[2,0])/s]
            elif k == 1:
                s = np.sqrt(1 + M[1,1]-M[0,0]-M[2,2]) * 2
                q[i] = [(M[0,2]-M[2,0])/s, (M[0,1]+M[1,0])/s, 0.25*s, (M[1,2]+M[2,1])/s]
            else:
                s = np.sqrt(1 + M[2,2]-M[0,0]-M[1,1]) * 2
                q[i] = [(M[1,0]-M[0,1])/s, (M[0,2]+M[2,0])/s, (M[1,2]+M[2,1])/s, 0.25*s]
    return qnorm(q)

def quat_to_euler(q):
    """Углы Эйлера (roll, pitch, yaw), ZYX-последовательность (yaw->pitch->roll)."""
    w, x, y, z = np.moveaxis(qnorm(q), -1, 0)
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    sp = np.clip(2*(w*y - z*x), -1, 1)
    pitch = np.arcsin(sp)
    yaw = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.stack([roll, pitch, yaw], -1)

def euler_to_quat(rpy):
    rpy = np.asarray(rpy, float)
    r, p, y = np.moveaxis(rpy, -1, 0)
    cr, sr = np.cos(r/2), np.sin(r/2)
    cp, sp = np.cos(p/2), np.sin(p/2)
    cy, sy = np.cos(y/2), np.sin(y/2)
    return np.stack([cr*cp*cy + sr*sp*sy,
                     sr*cp*cy - cr*sp*sy,
                     cr*sp*cy + sr*cp*sy,
                     cr*cp*sy - sr*sp*cy], -1)

def ang_err(q1, q2):
    """Угол geodesic между ориентациями (в градусах)."""
    d = qmul(qconj(qnorm(q1)), qnorm(q2))
    d = np.abs(d[..., 0])
    return np.degrees(2*np.arccos(np.clip(d, -1, 1)))

def wrap(x):
    return (x + np.pi) % (2*np.pi) - np.pi

G = 9.81
