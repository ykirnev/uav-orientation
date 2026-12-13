"""Общие утилиты: загрузка, интерполяция эталона, метрики."""
import numpy as np
from loader import load_imu, load_gt, qnorm, qmat
import orient as O

FS = 200.0
G = 9.81

_STATE = {}


def get_data():
    if 'imu' not in _STATE:
        imu = load_imu()
        gt = load_gt()
        t0 = imu['t'][0]
        imu['t'] = imu['t'] - t0
        gt['t'] = gt['t'] - t0
        gt['q'] = qnorm(gt['q'])
        # эталон, интерполированный на сетку IMU
        tg = gt['t']
        qgi = np.stack([np.interp(imu['t'], tg, gt['q'][:, i]) for i in range(4)], -1)
        qgi = qnorm(qgi)
        overlap = (imu['t'] >= tg[0]) & (imu['t'] <= tg[-1])
        px = np.stack([np.interp(imu['t'], tg, gt['p'][:, i]) for i in range(3)], -1)
        vx = np.stack([np.interp(imu['t'], tg, gt['v'][:, i]) for i in range(3)], -1)
        bgx = np.stack([np.interp(imu['t'], tg, gt['bg'][:, i]) for i in range(3)], -1)
        bax = np.stack([np.interp(imu['t'], tg, gt['ba'][:, i]) for i in range(3)], -1)
        dt = np.gradient(imu['t'])
        # истинное линейное ускорение в связанной СК (численная производная скорости)
        a_lin = np.stack([np.gradient(vx[:, i], imu['t']) for i in range(3)], -1)
        a_lin_body = np.einsum('nji,nj->ni', qmat(qgi), a_lin)
        _STATE.update(imu=imu, gt=gt, qg=qgi, overlap=overlap, dt=dt,
                      p=px, v=vx, bg=bgx, ba=bax, a_lin_body=a_lin_body)
    return _STATE


def metrics(q, mask, qg):
    """Метрики ошибки (tilt/head/total), градусы."""
    ti, hd, to = O.error_decomp(np.atleast_2d(q)[mask], qg[mask])
    return dict(tilt_rms=float(np.sqrt(np.mean(ti ** 2))),
                tilt_mean=float(np.mean(ti)),
                tilt_max=float(np.max(ti)),
                tilt_p95=float(np.percentile(ti, 95)),
                head_rms=float(np.sqrt(np.mean(hd ** 2))),
                head_mean=float(np.mean(np.abs(hd))),
                head_final=float(hd[-1]),
                total_rms=float(np.sqrt(np.mean(to ** 2))))


def static_window(t, lo=0.2, hi=5.0):
    return (t >= lo) & (t < hi)
