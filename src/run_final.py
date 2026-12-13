"""Этап 3: финальные прогоны с оптимальными параметрами, метрики, рисунки."""
import json, os, time
G = 9.81
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import get_data, metrics
import orient as O
from loader import quat_to_euler, qmat, qmul, qconj, qnorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
FIG = os.path.join(ROOT, 'report', 'fig')
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.grid': True,
    'grid.alpha': 0.3, 'figure.dpi': 130, 'savefig.dpi': 130,
    'axes.titlesize': 9.5, 'axes.labelsize': 9, 'legend.fontsize': 7.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'lines.linewidth': 1.0,
})

C = dict(raw='#999999', gyro='#7f7f7f', incl='#e6a000', compl='#1f77b4',
         mahony='#2ca02c', madgwick='#9467bd', eskf='#d62728', ukf='#8c564b')

d = get_data()
imu, qg, mask, t = d['imu'], d['qg'], d['overlap'], d['imu']['t']
dt = d['dt']
q0 = qg[0]
bias_st = np.mean(imu['gyro'][(t >= 0.2) & (t < 5.0)], 0)
print('static bias', bias_st)

with open(os.path.join(RES, 'best.json')) as f:
    best = json.load(f)
print({k: (round(v['tilt_rms'], 3), v['params']) for k, v in best.items()})

# ---------------------------------------------------------------- прогоны
runs, times, params_used = {}, {}, {}


def add(name, fn, **params):
    t0 = time.perf_counter()
    q = fn()
    el = time.perf_counter() - t0
    if isinstance(q, tuple):
        q, extra = q[0], q[1:]
        runs[name + '_bias'] = extra[0]
        if len(extra) > 1:
            runs[name + '_K'] = extra[1]
        if len(extra) > 2:
            runs[name + '_innov'] = extra[2]
    runs[name] = q
    times[name] = 1000.0 * el / len(t)
    params_used[name] = params
    print('%-22s %6.1f ms  tilt_rms %5.2f' % (name, times[name],
          metrics(q, mask, qg)['tilt_rms']))


add('gyro_raw', lambda: O.gyro_integration(imu, q0=q0))
add('gyro_bias', lambda: O.gyro_integration(imu, q0=q0, bias=bias_st), bias=bias_st.tolist())
add('inclinometer', lambda: O.inclinometer(imu))

p = best['compl']['params']
add('compl', lambda: O.complementary(imu, tau=p['tau'],
                                    bias=bias_st if p.get('use_bias') else None, q0=q0), **p)
_cwb = sorted([r for r in json.load(open(os.path.join(RES, 'tune.json')))
               if r['kind'] == 'compl' and r.get('params', {}).get('use_bias')], 
              key=lambda r: r['tilt_rms'])[0]['params']
add('compl_b', lambda: O.complementary(imu, tau=_cwb['tau'], bias=bias_st, q0=q0),
    tau=_cwb['tau'], use_bias=True)
pe = best['compl_euler']['params']
add('compl_euler', lambda: O.complementary_euler(imu, tau=pe['tau'], bias=bias_st, q0=q0), **pe)
add('compl_euler_naive', lambda: O.complementary_euler(imu, tau=pe['tau'], bias=bias_st,
                                                       q0=q0, unwrap=False), **pe)

p = best['mahony']['params']
add('mahony', lambda: O.mahony(imu, kp=p['kp'], ki=p['ki'], q0=q0), **p)
p = best['madgwick']['params']
add('madgwick', lambda: O.madgwick(imu, beta=p['beta'], q0=q0,
                                   scale_by_rate=p.get('scale_by_rate', True)), **p)
p = best['eskf']['params']
add('eskf', lambda: O.eskf(imu, q0=q0, **p), **p)
p_gate = dict(p); p_gate['gate'] = 0.5; p_gate['adapt_R'] = False
add('eskf_gate', lambda: O.eskf(imu, q0=q0, **p_gate), **p_gate)
p = best['ukf']['params']
add('ukf', lambda: O.ukf(imu, q0=q0, **p), **p)

# ---------------------------------------------------------------- линейный КФ (часть II)
kf_grid = [dict(sigma_w=sw, sigma_b=sb, sigma_a=sa)
           for sw in (0.005, 0.01, 0.02, 0.05)
           for sb in (1e-5, 1e-4, 1e-3)
           for sa in (0.01, 0.02, 0.05)]
kf_sweep = []
for kw in kf_grid:
    q, bh, kh, _ = O.kf_linear(imu, q0=q0, bias_fixed=None, **kw)
    m = metrics(q, mask, qg)
    kf_sweep.append(dict(params=kw, tilt_rms=m['tilt_rms'], head_rms=m['head_rms']))
kf_sweep.sort(key=lambda r: r['tilt_rms'])
kf_best = kf_sweep[0]['params']
print('KF best', kf_best, round(kf_sweep[0]['tilt_rms'], 3))

KF_CFG = dict(sigma_w=0.02, sigma_b=1e-5, sigma_a=0.05)
add('kf', lambda: O.kf_linear(imu, q0=q0, bias_fixed=None, **KF_CFG), **KF_CFG)
add('kf_constR', lambda: O.kf_linear(imu, q0=q0, bias_fixed=None,
                                     use_acc_gain=False, **KF_CFG), **KF_CFG)
add('kf_cal', lambda: O.kf_linear(imu, q0=q0, bias_fixed=bias_st, **KF_CFG), **KF_CFG)

# --- проверка эквивалентности установившегося КФ комплементарному фильтру
Khist = runs['kf_K']
Kin = float(np.mean(Khist[-4000:, 0]))
tau_eq = 0.005 * (1 - Kin) / Kin
q_eq = O.complementary_euler(imu, tau=tau_eq, bias=bias_st, q0=q0)
m_eq = metrics(q_eq, mask, qg)
EQUIV = dict(K_inf=Kin, tau_eq=tau_eq, tau_best=pe['tau'],
             tilt_compl_eq=m_eq['tilt_rms'])

# --- ESKF с известным смещением акселерометра (компенсация по эталону)
imu_cal = dict(imu)
imu_cal['acc'] = imu['acc'] - d['ba']
p = dict(best['eskf']['params'])
add('eskf_cal', lambda: O.eskf(imu_cal, q0=q0, **p), **p)

# --- ESKF без оценки смещения гироскопа (демонстрация пользы оценки bg)
p_nobias = dict(best['eskf']['params']); p_nobias['P0_bias_dps'] = 1e-6
add('eskf_nobias', lambda: O.eskf(imu, q0=q0, **p_nobias), **p_nobias)

# ---------------------------------------------------------------- метрики
table = {}
for k, q in runs.items():
    if k.endswith('_bias') and k[:-5] in runs:
        continue
    if k.endswith('_K') or k.endswith('_innov'):
        continue
    m = metrics(q, mask, qg)
    m['ms_per_sample'] = times[k]
    m['params'] = params_used.get(k, {})
    table[k] = m
print(json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items() if kk != 'params'}
                  for k, v in table.items()}, indent=1))

np.savez_compressed(os.path.join(RES, 'runs.npz'),
                    **{k: v for k, v in runs.items()})
with open(os.path.join(RES, 'final.json'), 'w') as f:
    json.dump(table, f, indent=1)

# --- контролируемый эксперимент: вклад смещения нуля акселерометра
imu_c = dict(imu); imu_c['acc'] = imu['acc'] - d['ba']
STM = (t >= 0.2) & (t < 5.0) & mask
floor = {}
for nm, src in [('nominal', imu), ('acc_cal', imu_c)]:
    qq, _ = O.eskf(src, q0=q0, sigma_g=1.5e-2, sigma_bg=1e-4, sigma_a=0.1, gate=0.5)
    ti = np.array(O.error_decomp(qq, qg)[0])
    qi = O.inclinometer(src)
    tii = np.array(O.error_decomp(qi, qg)[0])
    floor[nm] = dict(eskf_static_rms=float(np.sqrt((ti[STM] ** 2).mean())),
                     eskf_static_mean=float(ti[STM].mean()),
                     eskf_flight_rms=float(np.sqrt((ti[mask] ** 2).mean())),
                     incl_static_rms=float(np.sqrt((tii[STM] ** 2).mean())),
                     incl_flight_rms=float(np.sqrt((tii[mask] ** 2).mean())))
table['floor'] = floor
table['equiv'] = dict(EQUIV, tilt_kf=table['kf']['tilt_rms'],
                      tilt_compl_best=table['compl_euler']['tilt_rms'],
                      K_mean_roll=float(np.mean(runs['kf_K'][:, 0])),
                      K_mean_pitch=float(np.mean(runs['kf_K'][:, 1])))
table['kf_sweep'] = kf_sweep
table['kf_bias_end'] = [float(x) for x in runs['kf_bias'][-1]]
table['kf_head_final'] = float(table['kf']['head_final'])
print('floor', json.dumps(floor, indent=1))
with open(os.path.join(RES, 'final.json'), 'w') as f:
    json.dump(table, f, indent=1)

# ---------------------------------------------------------------- рисунки
S1 = json.load(open(os.path.join(RES, 'stage1.json')))
TG = d['gt']['t']
RPY = np.degrees(quat_to_euler(d['gt']['q']))
STATIC = (t >= 0.2) & (t < 5.0)


def shade(ax):
    ax.axvspan(0.2, 5.0, color='#cfe2f3', alpha=0.7, lw=0, zorder=0)


# --- Рис. 1: сырые данные
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
for i, ax in enumerate('xyz'):
    axs[0].plot(t, imu['gyro'][:, i], lw=0.6, label=r'$\omega_%s$' % ax)
axs[0].set_ylabel('угл. скорость, рад/с')
axs[0].legend(ncol=3, loc='upper right')
axs[0].set_title('Гироскоп: показания $\\omega_m$ (200 Гц, 145.6 с)')
for i, ax in enumerate('xyz'):
    axs[1].plot(t, imu['acc'][:, i], lw=0.6, label='$a_%s$' % ax)
axs[1].set_ylabel('ускорение, м/с$^2$')
axs[1].set_xlabel('время, с')
axs[1].legend(ncol=3, loc='lower right')
axs[1].set_title('Акселерометр: показания $a_m$')
for a in axs:
    shade(a)
axs[0].annotate('покой\n(калибровка)', xy=(2.6, 0.75), fontsize=7, ha='center', color='#1c4587')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig01_raw.pdf')); fig.savefig(os.path.join(FIG, 'fig01_raw.png'))
plt.close(fig)

# --- Рис. 2: эталонная ориентация и режим движения
u_gt = O.up_body(qg)          # вертикаль в связанной СК
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True)
for i, lab in enumerate(['$u_x$', '$u_y$', '$u_z$']):
    axs[0].plot(t, u_gt[:, i], lw=0.9, label=lab)
axs[0].set_ylabel('компонента $\\mathbf{u}$')
axs[0].legend(ncol=3, fontsize=7)
axs[0].set_title('Эталон Vicon: направление вертикали в связанной СК и режим движения')
axs[1].plot(t, np.linalg.norm(imu['gyro'], axis=1), lw=0.6, color='#444',
            label='$|\\omega_m|$, рад/с')
axs[1].plot(t, np.interp(t, TG, np.linalg.norm(d['gt']['v'], axis=1)),
            lw=1.0, color='#cc0000', label='$|v|$, м/с (эталон)')
axs[1].set_ylabel('рад/с; м/с'); axs[1].set_xlabel('время, с'); axs[1].legend(ncol=2)
for a in axs:
    shade(a)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig02_gt.pdf')); fig.savefig(os.path.join(FIG, 'fig02_gt.png'))
plt.close(fig)

# --- Рис. 3: статический участок, оценка смещения
fig, axs = plt.subplots(2, 1, figsize=(7.2, 3.9), sharex=True)
ts = t[STATIC]
for i, ax in enumerate('xyz'):
    axs[0].plot(ts, imu['gyro'][STATIC, i], lw=0.6, label=r'$\omega_%s$' % ax)
    axs[0].axhline(bias_st[i], ls='--', lw=0.8,
                   color=axs[0].lines[-1].get_color(), alpha=0.8)
axs[0].axhline(0, color='k', lw=0.6)
axs[0].set_ylabel('рад/с'); axs[0].legend(ncol=3, loc='upper right')
axs[0].axvspan(1.6, 4.2, color='#e2efda', alpha=0.8, lw=0, zorder=0)
axs[0].set_title('Смещение нуля гироскопа: оценка $\\hat b$ и эталон $b_{gt}$')
axs[1].plot(ts, np.degrees(imu['gyro'][STATIC] - bias_st), lw=0.6)
axs[1].set_ylabel('остаток, град/с'); axs[1].set_xlabel('время, с')
axs[1].set_title('Остаток после вычитания оценки смещения (шум + вибрация)')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig03_static.pdf')); fig.savefig(os.path.join(FIG, 'fig03_static.png'))
plt.close(fig)

# --- Рис. 4: PSD и сравнение с паспортом
from scipy import signal
PSD = {}
for ch, sig in (('gyro', imu['gyro'][STATIC]), ('acc', imu['acc'][STATIC])):
    for i, ax in enumerate('xyz'):
        f_, P_ = signal.welch(sig[:, i] - sig[:, i].mean(), fs=1.0 / 0.005,
                              nperseg=256, detrend='constant')
        PSD['%s_%s' % (ch, ax)] = (f_, P_)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
for i, ax in enumerate('xyz'):
    f, P = PSD['gyro_%s' % ax]
    axs[0].loglog(f[1:], np.sqrt(P[1:]), lw=0.8, label=ax)
axs[0].axhline(S1['datasheet']['gyro_nd'], color='k', ls='--', lw=1.0,
               label='паспорт 1.7e-4')
axs[0].set_title('Гироскоп: $\\sqrt{PSD}$, рад/с/$\\sqrt{Гц}$')
axs[0].set_xlabel('частота, Гц'); axs[0].legend(fontsize=7)
for i, ax in enumerate('xyz'):
    f, P = PSD['acc_%s' % ax]
    axs[1].loglog(f[1:], np.sqrt(P[1:]), lw=0.8, label=ax)
axs[1].axhline(S1['datasheet']['acc_nd'], color='k', ls='--', lw=1.0,
               label='паспорт 2e-3')
axs[1].set_title('Акселерометр: $\\sqrt{PSD}$, м/с$^2$/$\\sqrt{Гц}$')
axs[1].set_xlabel('частота, Гц'); axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig04_psd.pdf')); fig.savefig(os.path.join(FIG, 'fig04_psd.png'))
plt.close(fig)

# --- Рис. 5: одномерный эксперимент по дрейфу + насыщение ошибки наклона
u_true = O.up_body(qg)
Rg_ = qmat(qg)
_cand = [np.abs(np.einsum('nij,j->ni', Rg_, np.eye(3)[i])[:, 2]).mean() for i in range(3)]
_axis = np.eye(3)[int(np.argmin(_cand))]
_h = np.einsum('nij,j->ni', Rg_, _axis); _h[:, 2] = 0.0
_yaw = np.unwrap(np.arctan2(_h[:, 1], _h[:, 0]))


def yaw_drift(gyro):
    r = np.einsum('ni,ni->n', gyro, u_true)
    th = np.concatenate([[0.0], np.cumsum(r[1:] * dt[1:])])
    return (th - th[0]) - (_yaw - _yaw[0])


dth_raw = yaw_drift(imu['gyro'])
dth_cal = yaw_drift(imu['gyro'] - bias_st)
u_bar = u_true.mean(0)
slope_th = float(np.degrees(bias_st @ u_bar / np.dot(u_bar, u_bar)))
sig_s = float(np.sqrt(np.mean([S1['psd']['gyro_%s' % a]['nd'] ** 2 for a in 'xyz'])) * np.sqrt(200 / 2))
sig_t = np.degrees(sig_s * np.sqrt(dt[1:] * t[1:]))
fit = np.polyfit(t, dth_raw, 1)
res_rw = float(np.degrees(np.std(dth_raw - np.polyval(fit, t))))
drift_stats = dict(slope_meas=float(np.degrees(fit[0])), slope_theory=slope_th,
                   final_meas=float(np.degrees(dth_raw[-1])),
                   sigma_theory_end=float(sig_t[-1]), resid_rw=res_rw,
                   sigma_s=sig_s, u_bar=u_bar.tolist(),
                   slope_meas_cal=float(np.degrees(np.polyfit(t, dth_cal, 1)[0])))
table['drift1d'] = drift_stats
with open(os.path.join(RES, 'final.json'), 'w') as f:
    json.dump(table, f, indent=1)
print('drift1d', json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in drift_stats.items()}))

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
axs[0].plot(t, np.degrees(dth_raw), lw=1.0, color=C['gyro'], label='измерение')
axs[0].plot(t, slope_th * t, 'k--', lw=1.0, label='теория: $(\\hat b\\cdot\\bar u)\\,t$')
axs[0].fill_between(t[1:], slope_th * t[1:] - sig_t, slope_th * t[1:] + sig_t,
                    color='#cc0000', alpha=0.35, lw=0, label='$\\pm\\sigma_\\eta\\sqrt{t}$')
axs[0].plot(t, np.degrees(dth_cal), lw=0.8, color=C['eskf'], label='после вычитания $\\hat b$')
axs[0].set_xlabel('время, с'); axs[0].set_ylabel('накопленный угол, град')
axs[0].set_title('Одномерный дрейф угла')
axs[0].legend(fontsize=6.5, loc='lower left')
axi = axs[0].inset_axes([0.55, 0.62, 0.42, 0.33])
_res = np.degrees(dth_raw - np.polyval(fit, t))
axi.plot(t, _res, lw=0.5, color=C['gyro'])
axi.plot(t[1:], sig_t, lw=0.8, color='r', ls='--')
axi.plot(t[1:], -sig_t, lw=0.8, color='r', ls='--')
axi.set_title('остаток после линейного тренда', fontsize=6)
axi.tick_params(labelsize=5.5)
axi.set_ylim(-1.6, 1.6)
for k, lab, col in [('gyro_raw', 'без компенсации $b$', C['gyro']),
                    ('gyro_bias', 'с $\\hat b$ из статики', C['eskf'])]:
    ti, hd, to = O.error_decomp(runs[k], qg)
    axs[1].semilogy(t, np.maximum(ti, 1e-2), lw=1.0, color=col, label=lab)
axs[1].set_xlabel('время, с'); axs[1].set_ylabel('ошибка наклона, град')
axs[1].set_title('Ошибка наклона (насыщается)')
axs[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig05_drift.pdf')); fig.savefig(os.path.join(FIG, 'fig05_drift.png'))
plt.close(fig)

# --- Рис. 6: ошибки наклона всех фильтров
order = [('gyro_raw', 'интегрирование гироскопа', C['gyro']),
         ('gyro_bias', 'гироскоп + $\\hat b$ (статика)', '#666666'),
         ('inclinometer', 'акселерометр (инклинометр)', C['incl']),
         ('compl', 'комплементарный', C['compl']),
         ('mahony', 'Маджони (Mahony)', C['mahony']),
         ('madgwick', 'Маджвика', C['madgwick']),
         ('eskf', 'ESKF', C['eskf']),
         ('ukf', 'UKF', C['ukf'])]
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
for k, lab, col in order[:3]:
    ti, hd, to = O.error_decomp(runs[k], qg)
    axs[0].plot(t, ti, lw=0.8, color=col, label=lab)
axs[0].set_ylabel('ошибка наклона, град'); axs[0].legend(fontsize=7)
axs[0].set_title('Базовые методы: интегрирование гироскопа и инклинометр')
axs[0].set_ylim(0, 40)
for k, lab, col in order[3:]:
    ti, hd, to = O.error_decomp(runs[k], qg)
    axs[1].plot(t, ti, lw=0.8, color=col, label=lab)
axs[1].set_ylabel('ошибка наклона, град'); axs[1].set_xlabel('время, с')
axs[1].set_ylim(0, 12); axs[1].legend(ncol=3, fontsize=7)
axs[1].set_title('Фильтры: ошибка наклона относительно эталона Vicon')
for a in axs:
    shade(a)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig06_tilt.pdf')); fig.savefig(os.path.join(FIG, 'fig06_tilt.png'))
plt.close(fig)

# --- Рис. 7: сводная диаграмма
keys = ['gyro_raw', 'gyro_bias', 'inclinometer', 'compl_euler', 'compl', 'compl_b',
        'madgwick', 'mahony', 'eskf', 'eskf_gate', 'ukf', 'eskf_cal']
labels = ['гироскоп', 'гироскоп+$\\hat b$', 'инклинометр', 'компл. (Эйлер)',
          'компл., $\\tau$=1.2', 'компл.+$\\hat b$', 'Маджвик', 'Маджони', 'ESKF',
          'ESKF+гейт', 'UKF', 'ESKF (калибр. $b_a$)']
vals = [table[k]['tilt_rms'] for k in keys]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
bars = ax.bar(range(len(keys)), vals,
              color=['#999', '#777', C['incl'], '#c5b0d5', C['compl'], '#4a7ebb',
                     C['madgwick'], C['mahony'], C['eskf'], '#ff9896', C['ukf'], '#8b0000'])
ax.set_yscale('log')
ax.set_ylim(1.2, 300)
ax.set_xticks(range(len(keys)))
ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=7.5)
ax.set_ylabel('СКО наклона, град')
ax.set_title('Точность оценки наклона (СКО по всему полёту, логарифмическая шкала)')
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v * 1.07, '%.2f' % v, ha='center', fontsize=7)
ax.grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig07_bar.pdf')); fig.savefig(os.path.join(FIG, 'fig07_bar.png'))
plt.close(fig)

# --- Рис. 8: сходимость смещения гироскопа (ESKF)
bh = runs['eskf_bias']
fig, axs = plt.subplots(3, 1, figsize=(7.2, 4.2), sharex=True)
for i, (ax, lab) in enumerate(zip(axs, 'xyz')):
    ax.plot(t, bh[:, i] * 1000, lw=0.9, color=C['eskf'], label='оценка ESKF')
    ax.plot(TG, d['gt']['bg'][:, i] * 1000, lw=0.9, color='k', ls='--', label='эталон (Vicon)')
    ax.set_ylabel('$b_{g,%s}$, мрад/с' % lab)
    if i == 0:
        ax.legend(); ax.set_title('Оценивание смещения нуля гироскопа в ESKF')
axs[-1].set_xlabel('время, с')
for a in axs:
    shade(a)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig08_bias.pdf')); fig.savefig(os.path.join(FIG, 'fig08_bias.png'))
plt.close(fig)

# --- Рис. 9: чувствительность параметров
with open(os.path.join(RES, 'tune.json')) as f:
    TUNE = json.load(f)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
rs = [r for r in TUNE if r['kind'] == 'compl' and 'error' not in r]
for ub, lab, col in [(False, 'без калибровки $b$', C['compl']),
                     (True, 'с $\\hat b$ из статики', C['eskf'])]:
    rr = sorted([r for r in rs if r['params']['use_bias'] == ub],
                key=lambda r: r['params']['tau'])
    axs[0].semilogx([r['params']['tau'] for r in rr], [r['tilt_rms'] for r in rr],
                    'o-', ms=3, lw=1.0, color=col, label=lab)
axs[0].set_xlabel('$\\tau$, с'); axs[0].legend(fontsize=7)
axs[0].set_ylabel('СКО ошибки наклона, град')
axs[0].set_title('Комплементарный фильтр: выбор $\\tau$')
for ki, col in [(0.0, '#bbbbbb'), (0.005, C['mahony']), (0.05, '#cc0000')]:
    rr = sorted([r for r in TUNE if r['kind'] == 'mahony' and 'error' not in r
                 and abs(r['params']['ki'] - ki) < 1e-9], key=lambda r: r['params']['kp'])
    axs[1].semilogx([r['params']['kp'] for r in rr], [r['tilt_rms'] for r in rr],
                    'o-', ms=3, lw=1.0, color=col, label='$k_i$=%.3f' % ki)
axs[1].set_xlabel('$k_p$ (Маджони)'); axs[1].legend(fontsize=7)
axs[1].set_title('Маджони: выбор $k_p$, $k_i$')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig09_tune.pdf')); fig.savefig(os.path.join(FIG, 'fig09_tune.png'))
plt.close(fig)

# --- Рис. 10: доверие к акселерометру
AZ = np.load(os.path.join(RES, 'acc_trust.npz'))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
axs[0].plot(AZ['ton'], AZ['ang'], lw=0.5, color='#1f77b4', label='угол $\\angle(a_m, g)$')
axs[0].plot(AZ['ton'], np.degrees(np.arctan(AZ['dev'] / G)), lw=0.5, color='#cc0000',
            alpha=0.7, label='$\\arcsin(||a_m|-g|/g)$')
axs[0].set_xlabel('время, с'); axs[0].set_ylabel('град')
axs[0].set_title('Динамическая погрешность акселерометра')
axs[0].legend(fontsize=7)
axs[1].hist(AZ['ang'], bins=60, color='#1f77b4', alpha=0.8)
axs[1].axvline(np.percentile(AZ['ang'], 95), color='r', ls='--', lw=0.9,
               label='95%%: %.1f$^\\circ$' % np.percentile(AZ['ang'], 95))
axs[1].set_xlabel('угол между $a_m$ и истинной вертикалью, град')
axs[1].set_ylabel('отсчётов'); axs[1].legend(fontsize=7)
axs[1].set_title('Распределение погрешности')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig10_trust.pdf')); fig.savefig(os.path.join(FIG, 'fig10_trust.png'))
plt.close(fig)

# --- Рис. 11: переходный процесс при начальном рассогласовании
mis = np.deg2rad(30.0)
q_wrong = qmul(q0, np.array([np.cos(mis / 2), np.sin(mis / 2), 0, 0]))
tr = {}
tr['eskf'] = O.eskf(imu, q0=q_wrong, **best['eskf']['params'])[0]
tr['compl'] = O.complementary(imu, tau=best['compl']['params']['tau'], q0=q_wrong)
tr['mahony'] = O.mahony(imu, kp=best['mahony']['params']['kp'],
                        ki=best['mahony']['params']['ki'], q0=q_wrong)
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for k, lab, col in [('compl', 'комплементарный', C['compl']),
                    ('mahony', 'Маджони', C['mahony']),
                    ('eskf', 'ESKF', C['eskf'])]:
    ti, hd, to = O.error_decomp(tr[k], qg)
    ax.plot(t, ti, lw=1.0, color=col, label=lab)
ax.set_xlim(0, 30); ax.set_xlabel('время, с'); ax.set_ylabel('ошибка наклона, град')
ax.set_title('Выход на режим при начальном рассогласовании 30$^\\circ$')
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig11_transient.pdf')); fig.savefig(os.path.join(FIG, 'fig11_transient.png'))
plt.close(fig)

# --- Рис. 12: курс всех фильтров
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for k, lab, col in order:
    ti, hd, to = O.error_decomp(runs[k], qg)
    ax.plot(t, hd, lw=0.7, color=col, label=lab)
ax.set_xlabel('время, с'); ax.set_ylabel('ошибка курса, град')
ax.set_ylim(-120, 120)
ax.legend(ncol=4, fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, -0.17),
          frameon=False)
ax.set_title('Ошибка курса: без магнитометра курс принципиально не наблюдается')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig12_heading.pdf')); fig.savefig(os.path.join(FIG, 'fig12_heading.png'))
plt.close(fig)

print('figures done')

# ---------------------------------------------------------------- часть II: КФ
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for k, lab, col in [('kf', 'линейный фильтр Калмана', '#d62728'),
                    ('compl_euler', 'комплементарный (скалярный)', C['compl']),
                    ('compl', 'комплементарный (кватернионный)', '#2ca02c'),
                    ('eskf', 'ESKF (для сравнения)', '#7f7f7f')]:
    ti, hd, to = O.error_decomp(runs[k], qg)
    ax.plot(t, ti, lw=0.8, color=col, label=lab)
ax.set_xlabel('время, с'); ax.set_ylabel('ошибка наклона, град')
ax.set_ylim(0, 16); ax.legend(ncol=2, fontsize=7)
ax.set_title('Фильтр Калмана и комплементарные фильтры на одних и тех же данных')
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig13_kf_vs_compl.pdf')); fig.savefig(os.path.join(FIG, 'fig13_kf_vs_compl.png'))
plt.close(fig)

BKF = runs['kf_bias']; INN = runs['kf_innov']
fig, ax = plt.subplots(figsize=(7.2, 2.8))
for i, (lab, col) in enumerate(zip(['$b_{g,x}$', '$b_{g,y}$'], ['#1f77b4', '#e6a000'])):
    ax.plot(t, BKF[:, i] * 1000, lw=0.9, color=col, label='оценка КФ: ' + lab)
    ax.plot(TG, d['gt']['bg'][:, i] * 1000, lw=0.9, color=col, ls='--',
            label='эталон: ' + lab)
ax.set_ylabel('смещение, мрад/с'); ax.set_xlabel('время, с')
ax.legend(fontsize=6.8, ncol=2)
ax.set_title('Смещение нуля гироскопа: оценка фильтром Калмана (без предварительной калибровки)')
shade(ax)
fig.tight_layout()
fig.savefig(os.path.join(FIG, 'fig14_kf_bias.pdf')); fig.savefig(os.path.join(FIG, 'fig14_kf_bias.png'))
plt.close(fig)

# --- усиление шума измерения 1/cos(theta)
from loader import quat_to_euler as _q2e
_rpy_gt = _q2e(qg)
_ra, _pa = O.accel_angles(imu['acc'])
_c = np.mean(np.cos(_rpy_gt[:, 1]))
sig_acc = float(np.mean([S1['psd']['acc_%s' % a]['nd'] for a in 'xyz'])) * np.sqrt(200 / 2)
acc_noise = dict(
    std_roll=float(np.degrees(np.std(np.angle(np.exp(1j * (_ra - _rpy_gt[:, 0])))))),
    std_pitch=float(np.degrees(np.std(_pa - _rpy_gt[:, 1]))),
    inv_cos=float(1.0 / _c), mean_abs_pitch=float(np.degrees(np.mean(np.abs(_rpy_gt[:, 1])))),
    sigma_acc=sig_acc, theory=float(np.degrees(sig_acc / 9.81 / _c)),
    theory_no_gain=float(np.degrees(sig_acc / 9.81)))
table['acc_noise'] = acc_noise
with open(os.path.join(RES, 'final.json'), 'w') as f:
    json.dump(table, f, indent=1)
print('acc_noise', json.dumps(acc_noise))
print('part II figures done')
