# -*- coding: utf-8 -*-
"""
analytic_model.py v2 — 变压器油路集中参数解析模型（液感-液容网络）
========================================================================
物理链: 绕组呼吸排量 Q(t) → 油腔(液容 C) + 管道(液感 L + 非线性阻力 R) → 继电器管流速

网络拓扑(全模量纲, SI):
  P1 油箱节点: C1 = V_oil/K × (1+beta_tank)      beta_tank=油箱壁柔度倍率(0=刚性)
  支路1 继电器管: P1 -[L1, a1·q+b1·q|q|]- 油枕自由面(P=0)
  支路2/3 散热器环路(可选): P1 -[La]- P2(散热器液容 C2) -[Lb]- P1
  源: Q(t) 注入 P1

模式:
  可压缩   : RK4 积分完整 ODE
  不可压缩 : C→0 解析极限, q1(t) = Q(t) 恒等(质量守恒), 压力=推动代价
             (散热器环路在不可压+刚性时不改变净流, 只分内部环流)

定标(08-12决策: 时域波形整段对拟):
  python analytic_model.py results.csv --calibrate
  网格搜索 gamma1(有效管长倍率 1.2~3.0) × K_minor(局部损失系数 0.2~8)
  目标 = min RMS(u_model - u_csv) / RMS(u_csv)

results.csv 接口(SPEC §8): t_ms,u_avg_signed,mdot_half,mdot_full,p_avg,V_dy,V_gy,...
  Q_full(t) = MASS_SCALE · d(V_dy+V_gy)/dt   (MASS_SCALE=2, 半模广延量×2)

置信度声明:
  - 几何参数来自 1_STATE.md v3; 未定标前 gamma1=2.0 (先验 1.5~2.5), 峰值有 ±40% 级不确定
  - 合成源 Q(t) 仅锚定 110 不可压实测峰 4.06e-4 m³/s, 波形为 i(t)² 拟合, 相位细节不可信
  - 100 机组源强按端饼力比 0.1 缩放, 置信度低, 结论只作量级判断
"""
import sys, json, argparse
import numpy as np

RHO   = 861.624          # kg/m3 (OperatingDensity 定案)
K_OIL = 1.4e9            # Pa, c=1274.7 m/s
MU    = 5.96e-3          # Pa·s (60C 定案)

UNITS = {
    '110': dict(V_oil=2.0,  d_pipe=0.08, l_pipe=2.45, has_rad=True,
                V_rad=2.0, d_rad=0.16, l_rad_a=2.35, l_rad_b=2.35,
                q_peak=4.063e-4,     # 锚点: ②实测 0.0799 m/s × A_mon 5.0847e-3 m2
                A_mon=5.08472e-3),   # 监测面实测面积(全模)=2×0.00254236, 与几何差1.2%
    '100': dict(V_oil=0.27, d_pipe=0.05, l_pipe=0.9,  has_rad=False,
                q_peak=4.063e-5),   # 110 × 端饼力比0.1, 低置信, 可用 --qpeak 覆盖
}
U_ACTION = 0.8           # m/s 继电器动作阈值

def pipe_LRab(d, l_geo, gamma, k_minor):
    A = np.pi * (d/2)**2
    L = RHO * l_geo * gamma / A
    a = 128.0 * MU * l_geo * gamma / (np.pi * d**4)
    b = k_minor * RHO / (2.0 * A*A)
    return A, L, a, b

# ---------------- 源项 Q(t) ----------------
def q_synthetic(unit, T, dt, tau=0.060, q_peak=None):
    """i(t)=cos(2*pi*50 t)-exp(-t/tau), F~i^2 准静态, Q = k dF/dt, 峰值锚定 q_peak"""
    t = np.arange(0.0, T, dt)
    i = np.cos(2*np.pi*50*t) - np.exp(-t/tau)
    F = i*i
    dF = np.gradient(F, dt)
    qp = q_peak if q_peak else UNITS[unit]['q_peak']
    Q = dF / np.max(np.abs(dF)) * qp
    return t, Q

def q_from_csv(path, mass_scale=2.0):
    import csv as _csv
    lines = [l for l in open(path, encoding='utf-8-sig') if not l.lstrip().startswith('#')]
    rows = list(_csv.DictReader(lines))
    t  = np.array([float(r['t_ms']) for r in rows]) * 1e-3
    V  = np.array([float(r['V_dy']) + float(r['V_gy']) for r in rows])
    u  = np.array([float(r['u_avg_signed']) for r in rows])
    # 符号: 绕组固体膨胀 -> 流体域缩小(dV<0) -> 油被推向油枕(u>0, SIGN已含在u列)
    # 故源项 Q = -MASS_SCALE·dV/dt (2026-08-14 实测 corr 定号)
    Q  = -mass_scale * np.gradient(V, t)
    Q  = _smooth(Q, 5)
    return t, Q, u

def _smooth(x, w):
    xp = np.pad(x, w//2, mode='reflect')
    ker = np.ones(w) / w
    return np.convolve(xp, ker, mode='valid')

# ---------------- 求解器 ----------------
def solve_compressible(unit, t_src, Q_src, gamma1=2.0, k_minor=2.0,
                       beta_tank=0.0, radiator=False, gamma_rad=1.5,
                       T=None, dt=2e-5, C1_override=None, V_rad_override=None):
    g = UNITS[unit]
    A1, L1, a1, b1 = pipe_LRab(g['d_pipe'], g['l_pipe'], gamma1, k_minor)
    # C1_override 用于"油不可压+油箱柔性"模式: C1 = beta·C_oil (只剩油箱壁液容)
    C1 = C1_override if C1_override is not None else g['V_oil'] / K_OIL * (1.0 + beta_tank)
    rad = radiator and g.get('has_rad', False)
    if rad:
        Aa, La, aa, ba = pipe_LRab(g['d_rad'], g['l_rad_a'], gamma_rad, k_minor)
        Ab, Lb, ab, bb = pipe_LRab(g['d_rad'], g['l_rad_b'], gamma_rad, k_minor)
        # V_rad_override (SPEC 2a 纯增量扩展, 2026-08-18): 默认 None 时逐位等同原行为;
        # 给出时用连续散热器容积覆盖 UNITS 表值。V_rad->0 使 C2->0, dP2=(qa-qb)/C2 除零, 故守门。
        V_rad_eff = g['V_rad'] if V_rad_override is None else float(V_rad_override)
        if not V_rad_eff > 0.0:
            raise ValueError('V_rad 必须 > 0 (C2 = V_rad/K_OIL 为零会除零奇点): 收到 %r' % (V_rad_eff,))
        C2 = V_rad_eff / K_OIL
    T = T or t_src[-1]
    n = int(T/dt)
    tq = t_src; Qq = Q_src
    def Qf(tt):
        return np.interp(tt, tq, Qq, left=0.0, right=0.0)
    # 状态 y = [P1,q1] (+ [P2,qa,qb])
    y = np.zeros(5 if rad else 2)
    out_t = np.zeros(n); out_u = np.zeros(n); out_p = np.zeros(n)
    def deriv(tt, y):
        if rad:
            P1, q1, P2, qa, qb = y
            dP1 = (Qf(tt) - q1 - qa + qb) / C1
            dq1 = (P1 - a1*q1 - b1*q1*abs(q1)) / L1
            dP2 = (qa - qb) / C2
            dqa = (P1 - P2 - aa*qa - ba*qa*abs(qa)) / La
            dqb = (P2 - P1 - ab*qb - bb*qb*abs(qb)) / Lb
            return np.array([dP1, dq1, dP2, dqa, dqb])
        else:
            P1, q1 = y
            dP1 = (Qf(tt) - q1) / C1
            dq1 = (P1 - a1*q1 - b1*q1*abs(q1)) / L1
            return np.array([dP1, dq1])
    A_mon = g.get('A_mon', A1)   # 监测面实测面积优先(强度量口径与CFD报告一致)
    for i in range(n):
        tt = i*dt
        k1 = deriv(tt, y); k2 = deriv(tt+dt/2, y+dt/2*k1)
        k3 = deriv(tt+dt/2, y+dt/2*k2); k4 = deriv(tt+dt, y+dt*k3)
        y = y + dt/6*(k1+2*k2+2*k3+k4)
        out_t[i] = tt+dt; out_u[i] = y[1]/A_mon; out_p[i] = y[0]
    fH = 1.0/(2*np.pi*np.sqrt(L1*C1))
    if rad:
        Ceff = C1 + C2
        fH_rad = 1.0/(2*np.pi*np.sqrt(L1*Ceff))
    else:
        fH_rad = None
    return dict(t=out_t, u=out_u, p=out_p, fH=fH, fH_rad=fH_rad, A1=A1, L1=L1)

def solve_incompressible(unit, t_src, Q_src, gamma1=2.0, k_minor=2.0, monitor_frac=0.5):
    g = UNITS[unit]
    A1, L1, a1, b1 = pipe_LRab(g['d_pipe'], g['l_pipe'], gamma1, k_minor)
    q1 = Q_src.copy()                        # 质量守恒强制: 全排量走管
    u  = q1 / g.get('A_mon', A1)
    dq = np.gradient(q1, t_src)
    p_tank = L1*dq + a1*q1 + b1*q1*np.abs(q1)   # 油箱端推动压力
    p_mon  = p_tank * monitor_frac              # 监测点近似取一半惯性程 (粗估)
    # p 统一给油箱节点压力, 与可压模式的 P1 同物理量, 场景表纵向可比
    return dict(t=t_src, u=u, p=p_tank, p_mon=p_mon, p_tank=p_tank, A1=A1, L1=L1)

# ---------------- 峰值摘要 ----------------
def peaks(res, win=(0.0, 0.150)):
    t, u, p = res['t'], res['u'], res['p']
    m = (t >= win[0]) & (t <= win[1])
    iu = np.argmax(np.abs(u[m])); ip = np.argmax(np.abs(p[m]))
    tm = t[m]
    full_iu = np.argmax(np.abs(u))
    return dict(u_peak=float(np.abs(u[m])[iu]), t_u=float(tm[iu]),
                p_peak=float(np.abs(p[m])[ip]), t_p=float(tm[ip]),
                u_peak_full=float(np.abs(u)[full_iu]), t_u_full=float(res['t'][full_iu]))

# ---------------- 定标 ----------------
# 2026-08-13 核查修正: K_minor 在可压工况对速度波形不可辨识(二次损失比惯性项小6个量级),
# 故只定标 gamma1(一维、三轮迭代细化、钳位在文档域 [1.0,3.0]); K_minor 保持先验并显式声明。
def calibrate(csv_path, unit='110', radiator=False, beta_tank=0.0, k_minor=2.0):
    t, Q, u_meas = q_from_csv(csv_path)
    # 定标目标 = 低通(21ms boxcar, 杀100Hz)后的时域波形整段RMS——
    # 全带宽RMS对100Hz相位准不连续敏感(2026-08-13核查), 模型职责本就是包络带传递
    u_lp = _smooth(u_meas, 21)
    def cost(g1):
        r = solve_compressible(unit, t, Q, gamma1=g1, k_minor=k_minor,
                               radiator=radiator, beta_tank=beta_tank, T=t[-1])
        u_mod = _smooth(np.interp(t, r['t'], r['u']), 21)
        return float(np.sqrt(np.mean((u_mod-u_lp)**2)) / (np.sqrt(np.mean(u_lp**2))+1e-30))
    LO, HI = 1.0, 4.0
    lo, hi = LO, HI
    best_g, best_c = None, 1e30
    curve = []
    for rnd in range(3):
        gs = np.linspace(lo, hi, 21)
        for g1 in gs:
            c = cost(float(g1))
            if rnd == 0: curve.append((round(float(g1),4), round(c,6)))
            if c < best_c: best_c, best_g = c, float(g1)
        step = (hi - lo) / 20.0
        lo = max(LO, best_g - 2*step); hi = min(HI, best_g + 2*step)
    out = dict(gamma1=round(best_g,4), rel_RMS=round(best_c,5),
               K_minor_fixed=k_minor,
               K_minor_note='K_minor 对速度波形不可辨识, 未参与定标; 如需定标须用压力波形(不可压工况 p_avg)',
               unit=unit, radiator=radiator, beta_tank=beta_tank, source=csv_path,
               cost_curve_round1=curve)
    json.dump(out, open('calibration.json','w'), indent=2, ensure_ascii=False)
    print('[定标结果]', {k: out[k] for k in ('gamma1','rel_RMS','K_minor_fixed')})
    print('  可辨识性: cost 曲线已写入 calibration.json (round1, 21点)')
    return out

# ---------------- 场景批跑 ----------------
def run_scenarios(gamma1=2.0, k_minor=2.0, T=0.30):
    dt_src = 1e-4
    rows = []
    def add(name, unit, mode, rad, beta=0.0, qpk=None):
        t, Q = q_synthetic(unit, T, dt_src, q_peak=qpk)
        if mode == 'incomp':
            r = solve_incompressible(unit, t, Q, gamma1, k_minor)
        else:
            r = solve_compressible(unit, t, Q, gamma1, k_minor,
                                   beta_tank=beta, radiator=rad, T=T)
        pk = peaks(r)
        fH = r.get('fH'); fHr = r.get('fH_rad')
        rows.append((name, pk, fH, fHr))
        return pk
    add('110 可压 无散热器 (对照①)',      '110', 'comp',   False)
    add('110 不可压 无散热器 (对照②)',    '110', 'incomp', False)
    add('110 可压 +散热器 (预测④)',       '110', 'comp',   True)
    add('110 不可压 +散热器 (预测⑤)',     '110', 'incomp', False)  # 不可压净流不变=②
    add('100 可压 (低置信源强)',           '100', 'comp',   False)
    add('100 不可压 (低置信源强)',         '100', 'incomp', False)
    for beta in (1, 5, 10, 20):
        add(f'110 可压 油箱柔度 beta={beta}', '110', 'comp', False, beta=beta)
    print(f"\n{'场景':38s} {'150ms内u峰[m/s]':>16s} {'@ms':>6s} {'300ms内u峰':>12s} {'p峰[Pa]':>10s} {'f_H[Hz]':>8s}")
    for name, pk, fH, fHr in rows:
        fhs = f"{fH:.2f}" if fH else '  —'
        if fHr: fhs += f"→{fHr:.2f}"
        print(f"{name:38s} {pk['u_peak']:16.5f} {pk['t_u']*1e3:6.0f} {pk['u_peak_full']:12.5f} {pk['p_peak']:10.0f} {fhs:>8s}")
    # 反演: 达到动作阈值需要的源强
    print('\n[动作阈值反演] u=0.8 m/s 所需全模管道体积流量:')
    for unit in ('110','100'):
        A = np.pi*(UNITS[unit]['d_pipe']/2)**2
        need = U_ACTION * A
        have = UNITS[unit]['q_peak']
        print(f"  {unit}机组: 需 Q={need:.3e} m3/s, 现有绕组呼吸源 {have:.3e} m3/s -> 差 {need/have:.0f} 倍 (不可压全导通口径)")
    return rows

# ---------------- 油箱柔度专项研究 (锚定②: 油不可压, 110, 无散热器) ----------------
def tank_study(gamma1=2.0, k_minor=2.0, T=0.30):
    """油箱对继电器流速的影响, 两种油口径并列:
    A 油不可压(②口径): 刚性=0.0799天花板; 柔性油箱是唯一液容 C1=beta·C_oil
    B 油可压(①口径):   C1=(1+beta)·C_oil
    """
    t, Q = q_synthetic('110', T, 1e-4)
    C_oil = UNITS['110']['V_oil'] / K_OIL
    print('β = C_tank/C_oil (油箱壁液容/纯油液容), C_oil = %.3e m3/Pa' % C_oil)
    print(f"\n{'beta':>6s} | {'A 油不可压 u峰[m/s]':>22s} {'f_H[Hz]':>8s} | {'B 油可压 u峰[m/s]':>20s} {'f_H[Hz]':>8s}")
    rigid = UNITS['110']['q_peak'] / UNITS['110']['A_mon']
    print(f"{'0(刚性)':>6s} | {rigid:22.4f} {'—':>8s} | {0.00339:20.5f} {4.59:8.2f}   <- A=②实测锚点, B=场景①")
    for beta in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50):
        rA = solve_compressible('110', t, Q, gamma1, k_minor, T=T,
                                C1_override=beta * C_oil)
        rB = solve_compressible('110', t, Q, gamma1, k_minor, T=T,
                                beta_tank=beta)
        pA, pB = peaks(rA), peaks(rB)
        print(f"{beta:6.2f} | {pA['u_peak']:22.4f} {rA['fH']:8.2f} | {pB['u_peak']:20.5f} {rB['fH']:8.2f}")
    print('\n判读: A列=若油真不可压,油箱柔性把0.0799的天花板往下泄; B列=真实可压油,'
          '\n油箱柔性叠加在油液容上。两列都存在f_H扫过包络带(2~10Hz)的非单调窗口。')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('csv', nargs='?', help='results.csv (SPEC §8 列)')
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--unit', default='110', choices=('110','100'))
    ap.add_argument('--radiator', action='store_true')
    ap.add_argument('--beta-tank', type=float, default=0.0)
    ap.add_argument('--gamma1', type=float, default=2.0)
    ap.add_argument('--k-minor', type=float, default=2.0)
    ap.add_argument('--qpeak', type=float, default=None)
    ap.add_argument('--scenarios', action='store_true')
    ap.add_argument('--tank-study', action='store_true')
    a = ap.parse_args()
    if a.tank_study:
        tank_study(gamma1=a.gamma1, k_minor=a.k_minor); sys.exit(0)
    if a.calibrate:
        if not a.csv: sys.exit('定标需要 results.csv')
        calibrate(a.csv, unit=a.unit, radiator=a.radiator, beta_tank=a.beta_tank, k_minor=a.k_minor)
    elif a.scenarios or not a.csv:
        run_scenarios(gamma1=a.gamma1, k_minor=a.k_minor)
    else:
        t, Q, u = q_from_csv(a.csv)
        r = solve_compressible(a.unit, t, Q, a.gamma1, a.k_minor,
                               beta_tank=a.beta_tank, radiator=a.radiator, T=t[-1])
        pk = peaks(r)
        print('u_peak(150ms) =', pk['u_peak'], 'm/s @', pk['t_u'])
        print('f_H =', r['fH'], 'Hz')
