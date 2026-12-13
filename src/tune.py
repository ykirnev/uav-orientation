"""Этап 2: подбор параметров фильтров (сеточный поиск, параллельно)."""
import itertools, json, os, sys, time
import numpy as np
from multiprocessing import Pool, cpu_count
from common import get_data, metrics
import orient as O

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
_D = None


def _init():
    global _D
    _D = get_data()


def _run(job):
    kind, params = job
    d = _D
    imu, qg, mask, q0, bias = d['imu'], d['qg'], d['overlap'], d['qg'][0], d['static_bias']
    try:
        if kind == 'compl':
            q = O.complementary(imu, tau=params['tau'],
                                bias=bias if params.get('use_bias') else None, q0=q0)
        elif kind == 'compl_euler':
            q = O.complementary_euler(imu, tau=params['tau'],
                                      bias=bias if params.get('use_bias') else None, q0=q0)
        elif kind == 'mahony':
            q = O.mahony(imu, kp=params['kp'], ki=params['ki'], q0=q0)
        elif kind == 'madgwick':
            q = O.madgwick(imu, beta=params['beta'], q0=q0,
                           scale_by_rate=params.get('scale_by_rate', True))
        elif kind == 'eskf':
            q, _ = O.eskf(imu, sigma_g=params['sigma_g'], sigma_bg=params['sigma_bg'],
                          sigma_a=params['sigma_a'], gate=params.get('gate'),
                          adapt_R=params.get('adapt_R', False), q0=q0)
        elif kind == 'ukf':
            q, _ = O.ukf(imu, sigma_g=params['sigma_g'], sigma_bg=params['sigma_bg'],
                         sigma_a=params['sigma_a'], q0=q0)
        else:
            raise ValueError(kind)
        m = metrics(q, mask, qg)
        return dict(kind=kind, params=params, **m)
    except Exception as e:
        return dict(kind=kind, params=params, error=str(e))


def build_jobs():
    jobs = []
    for tau in [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0, 3.0, 5.0]:
        for ub in [True, False]:
            jobs.append(('compl', dict(tau=tau, use_bias=ub)))
    for tau in [0.1, 0.5, 1.0, 2.0]:
        jobs.append(('compl_euler', dict(tau=tau, use_bias=True)))
    for kp in [0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0]:
        for ki in [0.0, 0.005, 0.02, 0.05]:
            jobs.append(('mahony', dict(kp=kp, ki=ki)))
    for beta in [0.1, 0.2, 0.3, 0.5, 0.8, 1.2]:
        for sr in [True, False]:
            jobs.append(('madgwick', dict(beta=beta, scale_by_rate=sr)))
    for sa in [0.05, 0.1, 0.2, 0.3]:
        for sbg in [1e-5, 1e-4]:
            for gate in [None, 0.5]:
                for ar in [False, True]:
                    jobs.append(('eskf', dict(sigma_g=1.5e-2, sigma_bg=sbg, sigma_a=sa,
                                              gate=gate, adapt_R=ar,
                                              P0_theta_deg=5.0, P0_bias_dps=0.5)))
    for sa in [0.05, 0.2]:
        for sbg in [1e-4]:
            jobs.append(('ukf', dict(sigma_g=1.5e-2, sigma_bg=sbg, sigma_a=sa)))
    return jobs


if __name__ == '__main__':
    t0 = time.time()
    d = get_data()
    globals()['_D'] = d
    d['static_bias'] = np.array(np.mean(d['imu']['gyro'][(d['imu']['t'] >= 0.2) & (d['imu']['t'] < 5.0)], 0))
    jobs = build_jobs()
    print('jobs:', len(jobs), flush=True)
    res = []
    for i, j in enumerate(jobs):
        res.append(_run(j))
        if (i + 1) % 10 == 0:
            print('%d/%d  %.0fs' % (i + 1, len(jobs), time.time() - t0), flush=True)
    with open(os.path.join(OUT, 'tune.json'), 'w') as f:
        json.dump(res, f)
    # лучшие параметры
    best = {}
    for kind in ['compl', 'compl_euler', 'mahony', 'madgwick', 'eskf', 'ukf']:
        rs = [r for r in res if r['kind'] == kind and 'error' not in r]
        rs.sort(key=lambda r: r['tilt_rms'])
        best[kind] = rs[0]
        print(kind, 'best tilt_rms %.3f' % rs[0]['tilt_rms'], rs[0]['params'])
    with open(os.path.join(OUT, 'best.json'), 'w') as f:
        json.dump(best, f, indent=1)
    print('total %.0fs' % (time.time() - t0))
