"""Этап 1: разведочный анализ данных и идентификация модели шумов."""
import json, os
import numpy as np
from scipy import signal
from common import get_data, static_window, FS, G
from loader import qmat
import orient as O

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(OUT, exist_ok=True)


def welch_nd(x, fs):
    """Односторонняя PSD и оценка спектральной плотности шума (в полосе 20..90 Гц)."""
    f, P = signal.welch(x, fs=fs, nperseg=256, detrend='constant')
    band = (f > 20) & (f < 90)
    nd = float(np.sqrt(np.median(P[band])))
    return f, P, nd


def main():
    d = get_data()
    imu, gt, qg = d['imu'], d['gt'], d['qg']
    t = imu['t']
    res = {}

    # --- общая информация
    res['n_imu'] = int(len(t))
    res['duration'] = float(t[-1] - t[0])
    res['fs'] = float(1.0 / np.median(np.diff(t)))
    res['t_gt_start'] = float(gt['t'][0] - t[0])
    res['t_gt_end'] = float(gt['t'][-1] - t[0])
    res['dt_min'] = float(np.diff(t).min()); res['dt_max'] = float(np.diff(t).max())
    res['n_gt'] = int(len(gt['t']))
    res['n_overlap'] = int(np.sum((t >= gt['t'][0]) & (t <= gt['t'][-1])))
    res['speed_max'] = float(np.linalg.norm(gt['v'], axis=1).max())
    res['speed_mean'] = float(np.linalg.norm(gt['v'], axis=1).mean())
    res['z_min'] = float(gt['p'][:, 2].min()); res['z_max'] = float(gt['p'][:, 2].max())
    res['w_max'] = float(np.linalg.norm(imu['gyro'], axis=1).max())
    res['w_rms'] = float(np.sqrt(np.mean(np.sum(imu['gyro'] ** 2, 1))))
    res['acc_norm_mean'] = float(np.linalg.norm(imu['acc'], axis=1).mean())
    nmin = min(len(t), len(gt['t']))
    Rg = qmat(gt['q'][:nmin])
    res['acc_world'] = np.einsum('nij,nj->ni', Rg, imu['acc'][:nmin]).mean(0).tolist()

    # --- статический участок: смещение -- по всему окну, шум -- по "спокойному" подинтервалу
    m = static_window(t)
    mq = (t >= 1.6) & (t < 4.2)
    g_all, a_all = imu['gyro'][m], imu['acc'][m]
    gst, ast = imu['gyro'][mq], imu['acc'][mq]
    res['static'] = dict(t0=0.2, t1=5.0, tq0=1.6, tq1=4.2, n=int(m.sum()), nq=int(mq.sum()),
                         gyro_mean=g_all.mean(0).tolist(),
                         gyro_std=g_all.std(0).tolist(),
                         gyro_std_all=g_all.std(0).tolist(),
                         gyro_std_quiet=gst.std(0).tolist(),
                         gyro_mad=float(np.median(1.4826 * np.abs(gst - np.median(gst, 0)))),
                         gyro_mad_axis=(1.4826 * np.median(np.abs(gst - np.median(gst, 0)), 0)).tolist(),
                         acc_mean=a_all.mean(0).tolist(),
                         acc_std=ast.std(0).tolist(),
                         acc_std_quiet=ast.std(0).tolist(),
                         acc_norm=float(np.linalg.norm(ast, axis=1).mean()))
    j = m
    res['static']['gt_bg'] = gt['bg'][np.searchsorted(gt['t'], t[j])].mean(0).tolist()
    res['static']['gt_ba'] = gt['ba'][np.searchsorted(gt['t'], t[j])].mean(0).tolist()
    res['static']['gt_bg_std'] = gt['bg'][m[:len(gt['t'])] if len(gt['t']) == len(t) else
                                          np.searchsorted(gt['t'], t[m])].std(0).tolist() \
        if False else None

    # --- PSD / спектральная плотность шума
    psd = {}
    for i, ax in enumerate('xyz'):
        f, P, nd = welch_nd(gst[:, i] - gst[:, i].mean(), FS)
        psd['gyro_' + ax] = dict(nd=nd, f=f.tolist(), P=P.tolist())
        f, P, nd = welch_nd(ast[:, i] - ast[:, i].mean(), FS)
        psd['acc_' + ax] = dict(nd=nd, f=f.tolist(), P=P.tolist())
    res['psd'] = {k: dict(nd=v['nd']) for k, v in psd.items()}
    np.savez(os.path.join(OUT, 'psd.npz'), **{k: np.array(v) for k, v in psd.items()})

    # --- паспортные значения (sensor.yaml)
    res['datasheet'] = dict(
        gyro_nd=1.6968e-4, gyro_rw=1.9393e-5,
        acc_nd=2.0e-3, acc_rw=3.0e-3,
        gyro_sigma_sample=1.6968e-4 * np.sqrt(FS / 2),
        acc_sigma_sample=2.0e-3 * np.sqrt(FS / 2))

    # --- квантование
    qz = {}
    for i, ax in enumerate('xyz'):
        u = np.unique(np.round(imu['acc'][mq][:, i], 9))
        qz['acc_' + ax] = float(np.diff(u).min()) if len(u) > 1 else 0.0
        u = np.unique(np.round(imu['gyro'][mq][:, i], 9))
        qz['gyro_' + ax] = float(np.diff(u).min()) if len(u) > 1 else 0.0
    res['quant'] = qz

    # --- насколько акселерометр "доверяет" гравитации (динамическая погрешность)
    u_true = O.up_body(qg)
    u_meas = imu['acc'] / np.linalg.norm(imu['acc'], axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((u_true * u_meas).sum(1), -1, 1)))
    an = np.linalg.norm(imu['acc'], axis=1)
    dev = np.abs(an - G)
    res['acc_trust'] = dict(
        angle_mean=float(ang.mean()), angle_med=float(np.median(ang)),
        angle_p95=float(np.percentile(ang, 95)), angle_max=float(ang.max()),
        frac_dev_gt_05=float((dev > 0.5).mean()), frac_dev_gt_10=float((dev > 1.0).mean()),
        frac_dev_gt_20=float((dev > 2.0).mean()))
    # корреляция угла и | |a|-G |
    res['acc_trust']['corr'] = float(np.corrcoef(ang[::10], dev[::10])[0, 1])
    np.savez(os.path.join(OUT, 'acc_trust.npz'),
             ang=ang[::5], dev=dev[::5], a_lin=np.linalg.norm(d['a_lin_body'], axis=1)[::5],
             ton=t[::5], an=an[::5])

    # --- дрейф чистого интегрирования: сравнение с теорией
    bias = np.array(res['static']['gyro_mean'])
    qg0 = qg[0]
    q_raw = O.gyro_integration(imu, q0=qg0)
    q_b = O.gyro_integration(imu, q0=qg0, bias=bias)
    ti_r, hd_r, to_r = O.error_decomp(q_raw, qg)
    ti_b, hd_b, to_b = O.error_decomp(q_b, qg)
    # теоретические оценки: sigma_eta*sqrt(t), b*t
    nd_g = np.sqrt(np.mean([res['psd']['gyro_%s' % a]['nd'] ** 2 for a in 'xyz']))
    bnorm = float(np.linalg.norm(bias))
    tt = t[1:] - t[0]
    res['drift'] = dict(
        nd_gyro=nd_g, bias_norm=bnorm,
        theory_sigma=float(nd_g * np.sqrt(t[-1])),      # рад
        theory_bias=float(bnorm * t[-1]),               # рад
        meas_tilt_raw_end=float(ti_r[1:][-1]), meas_tilt_b_end=float(ti_b[1:][-1]))
    np.savez(os.path.join(OUT, 'drift.npz'), t=tt,
             tilt_raw=ti_r[1:], tilt_b=ti_b[1:], head_raw=hd_r[1:], head_b=hd_b[1:],
             theory_sigma=np.degrees(nd_g * np.sqrt(tt)),
             theory_bias=np.degrees(bnorm * tt))

    # --- статистика данных для рисунков
    np.savez(os.path.join(OUT, 'raw.npz'), t=t, gyro=imu['gyro'], acc=imu['acc'],
             gtq=qg, tg=gt['t'], gt_rpy=np.degrees(O.quat_to_euler(gt['q']))
             if hasattr(O, 'quat_to_euler') else np.zeros((len(gt['t']), 3)))
    from loader import quat_to_euler
    np.savez(os.path.join(OUT, 'raw.npz'), t=t, gyro=imu['gyro'], acc=imu['acc'],
             gtq=qg, tg=gt['t'] - t[0], gt_rpy=np.degrees(quat_to_euler(gt['q'])),
             gt_p=gt['p'], gt_v=gt['v'], gt_bg=gt['bg'], gt_ba=gt['ba'])

    with open(os.path.join(OUT, 'stage1.json'), 'w') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != 'psd'}, indent=1, ensure_ascii=False)[:4000])


if __name__ == '__main__':
    main()
