# -*- coding: utf-8 -*-
"""gen_dataset.py — 用 analytic_model.py 批量造代理模型训练数据 (SPEC §2)

输入 4 维 (拉丁超立方, 分三层采样, 种子固定=42):
    gamma1  有效管长倍率      [1.5, 3.5]        均匀
    beta    油箱柔度倍率      [0.01, 100]       对数均匀 (刚性层取 0)
    V_rad   散热器容积 [m3]   [0.5, 4.0]        均匀 (无散热器层特征记 0)
    s       源幅值缩放        [0.5, 2.0]        均匀 (x 基线 q_peak=4.063e-4)

三层:  连续层 80% (radiator=True) / 无散热器层 15% (radiator=False) / 刚性层 5% (beta=0)

输出 1 维: 150ms 窗内 |u| 峰值 [m/s]; 训练目标用 log(u_peak)。

固定量(与定标口径一致, 不许改): unit='110', K_minor=2.0, 窗口 T=0.30s,
源波形 q_synthetic('110'), 源步长 dt_src=1e-4, 求解步长 dt=2e-5。

用法:
    python surrogate/gen_dataset.py --n 50                 # 冒烟
    python surrogate/gen_dataset.py --n 2000 --jobs -1     # 全量
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analytic_model import UNITS, peaks, q_synthetic, solve_compressible  # noqa: E402

# ---- 固定量(SPEC §2 冻结, 不参与采样) ----
UNIT = '110'
K_MINOR = 2.0
T_WIN = 0.30           # 求解窗口 [s]
DT_SRC = 1e-4          # 源波形步长 [s]
PEAK_WIN = (0.0, 0.150)
BASE_QPEAK = UNITS[UNIT]['q_peak']       # 4.063e-4 m3/s

# ---- 参数域(SPEC §2) ----
GAMMA1_RANGE = (1.5, 3.5)
BETA_LOG10_RANGE = (-2.0, 2.0)           # beta in [1e-2, 1e2] 对数均匀
V_RAD_RANGE = (0.5, 4.0)
S_RANGE = (0.5, 2.0)
V_RAD_MIN = V_RAD_RANGE[0]               # 奇点防守下界

SEED = 42


def lhs(n, d, rng):
    """拉丁超立方: 每维分 n 层, 层内均匀抖动, 逐维独立置换。返回 (n, d) in [0,1)。"""
    u = np.empty((n, d))
    for j in range(d):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return u


def _scale(u, lo, hi):
    return lo + u * (hi - lo)


def build_design(n_total, seed=SEED):
    """三层采样 -> DataFrame(gamma1, beta, V_rad, s, radiator, layer)。"""
    n_cont = int(round(0.80 * n_total))
    n_norad = int(round(0.15 * n_total))
    n_rigid = n_total - n_cont - n_norad
    if n_rigid < 1:
        raise ValueError('N 太小, 刚性层分不到样本; 请用 N >= 20')

    frames = []

    # --- 连续层 (80%): radiator=True, beta 对数均匀 ---
    rng = np.random.default_rng([seed, 0])
    u = lhs(n_cont, 4, rng)
    frames.append(pd.DataFrame(dict(
        gamma1=_scale(u[:, 0], *GAMMA1_RANGE),
        beta=10.0 ** _scale(u[:, 1], *BETA_LOG10_RANGE),
        V_rad=_scale(u[:, 2], *V_RAD_RANGE),
        s=_scale(u[:, 3], *S_RANGE),
        radiator=True, layer='continuous')))

    # --- 无散热器层 (15%): radiator=False, V_rad 特征记 0 ---
    rng = np.random.default_rng([seed, 1])
    u = lhs(n_norad, 3, rng)
    frames.append(pd.DataFrame(dict(
        gamma1=_scale(u[:, 0], *GAMMA1_RANGE),
        beta=10.0 ** _scale(u[:, 1], *BETA_LOG10_RANGE),
        V_rad=0.0,
        s=_scale(u[:, 2], *S_RANGE),
        radiator=False, layer='no_radiator')))

    # --- 刚性油箱层 (5%): beta=0, 其余同连续层 ---
    rng = np.random.default_rng([seed, 2])
    u = lhs(n_rigid, 3, rng)
    frames.append(pd.DataFrame(dict(
        gamma1=_scale(u[:, 0], *GAMMA1_RANGE),
        beta=0.0,
        V_rad=_scale(u[:, 1], *V_RAD_RANGE),
        s=_scale(u[:, 2], *S_RANGE),
        radiator=True, layer='rigid_tank')))

    design = pd.concat(frames, ignore_index=True)
    _assert_domain(design)
    return design


def _assert_domain(df):
    """奇点防守 (SPEC §2): radiator=True 且 V_rad < 0.5 一律禁止 (C2->0 除零)。"""
    bad = df['radiator'] & (df['V_rad'] < V_RAD_MIN)
    assert not bad.any(), (
        'radiator=True 且 V_rad<%.2f 触发 C2->0 除零奇点, 共 %d 行'
        % (V_RAD_MIN, int(bad.sum())))
    assert df['gamma1'].between(*GAMMA1_RANGE).all(), 'gamma1 越域'
    assert df['s'].between(*S_RANGE).all(), 's 越域'
    assert (df['beta'] >= 0).all(), 'beta 为负'
    assert ((~df['radiator']) | df['V_rad'].between(*V_RAD_RANGE)).all(), 'V_rad 越域'


def evaluate(gamma1, beta, V_rad, s, radiator):
    """跑一次解析模型, 返回 150ms 窗内 u 峰值等。

    纯函数: 只依赖入参, 与调用顺序/并行度无关 —— 这是"同种子哈希一致"的前提。
    """
    if radiator:
        assert V_rad >= V_RAD_MIN, 'V_rad=%r < %r, C2->0 除零奇点' % (V_rad, V_RAD_MIN)
    t, Q = q_synthetic(UNIT, T_WIN, DT_SRC, q_peak=BASE_QPEAK * s)
    res = solve_compressible(
        UNIT, t, Q, gamma1=gamma1, k_minor=K_MINOR, beta_tank=beta,
        radiator=bool(radiator), T=T_WIN,
        V_rad_override=(float(V_rad) if radiator else None))
    pk = peaks(res, win=PEAK_WIN)
    return dict(u_peak=pk['u_peak'], t_u=pk['t_u'],
                u_peak_full=pk['u_peak_full'], fH=float(res['fH']))


def dataset_hash(df):
    """对特征+目标做 sha256 (顺序敏感, 位精确) —— 同种子两次运行必须一致。"""
    cols = ['gamma1', 'beta', 'V_rad', 's', 'radiator', 'u_peak']
    h = hashlib.sha256()
    for c in cols:
        h.update(c.encode('utf-8'))
        h.update(np.ascontiguousarray(df[c].to_numpy(dtype=np.float64)).tobytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description='解析模型 -> 代理模型训练集生成')
    ap.add_argument('--n', type=int, default=50, help='样本总数 (冒烟 50, 全量 >=2000)')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--jobs', type=int, default=1, help='joblib 并行进程数, -1=全核')
    ap.add_argument('--out', default=None, help='输出路径 (默认 surrogate/data/dataset.parquet)')
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    out = a.out or os.path.join(here, 'data', 'dataset.parquet')
    os.makedirs(os.path.dirname(out), exist_ok=True)

    design = build_design(a.n, seed=a.seed)
    print('[采样] N=%d  层计数: %s' % (len(design), design['layer'].value_counts().to_dict()))
    print('[采样] 种子=%d  参数域: gamma1%s beta[1e-2,1e2]/0 V_rad%s s%s'
          % (a.seed, GAMMA1_RANGE, V_RAD_RANGE, S_RANGE))

    rows = design.to_dict('records')
    t0 = time.time()
    if a.jobs == 1:
        results = []
        step = max(1, len(rows) // 20)
        for i, r in enumerate(rows):
            results.append(evaluate(r['gamma1'], r['beta'], r['V_rad'], r['s'], r['radiator']))
            if (i + 1) % step == 0:
                el = time.time() - t0
                print('  %d/%d  %.1fs  eta %.1fs'
                      % (i + 1, len(rows), el, el / (i + 1) * (len(rows) - i - 1)), flush=True)
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=a.jobs, verbose=5)(
            delayed(evaluate)(r['gamma1'], r['beta'], r['V_rad'], r['s'], r['radiator'])
            for r in rows)
    elapsed = time.time() - t0

    df = pd.concat([design, pd.DataFrame(results)], axis=1)
    df['log_u_peak'] = np.log(df['u_peak'])

    # ---- 质量闸门 (SPEC §2 完成判据) ----
    assert not df.isna().any().any(), 'dataset 含 NaN'
    assert (df['u_peak'] > 0).all(), 'u_peak 存在非正值, log 目标不可用'
    assert np.isfinite(df['log_u_peak']).all(), 'log_u_peak 非有限'

    digest = dataset_hash(df)
    try:
        df.to_parquet(out, index=False)
    except Exception as e:                      # pyarrow 缺失时退回 csv (SPEC 允许)
        out = os.path.splitext(out)[0] + '.csv'
        print('[警告] parquet 写入失败(%s), 退回 CSV' % e.__class__.__name__)
        df.to_csv(out, index=False)

    meta = dict(n=len(df), seed=a.seed, sha256=digest, elapsed_sec=round(elapsed, 1),
                jobs=a.jobs, unit=UNIT, k_minor=K_MINOR, T_window=T_WIN, dt_src=DT_SRC,
                peak_window_s=list(PEAK_WIN), base_q_peak=BASE_QPEAK,
                layer_counts=design['layer'].value_counts().to_dict(),
                u_peak_min=float(df['u_peak'].min()), u_peak_max=float(df['u_peak'].max()),
                dynamic_range=float(df['u_peak'].max() / df['u_peak'].min()),
                out=os.path.basename(out))
    with open(os.path.join(here, 'data', 'dataset_meta.json'), 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    print('[完成] %s  行数=%d  耗时=%.1fs (%.2fs/样本)'
          % (out, len(df), elapsed, elapsed / len(df)))
    print('[完成] sha256=%s' % digest)
    print('[完成] u_peak 范围 [%.4e, %.4e], 动态范围 %.1f 倍'
          % (meta['u_peak_min'], meta['u_peak_max'], meta['dynamic_range']))
    # 150ms 窗口捕获首峰的独立佐证(README 锚点)
    cap = float(np.isclose(df['u_peak'], df['u_peak_full']).mean())
    print('[核查] 150ms 峰 == 300ms 峰 的比例: %.1f%%' % (100 * cap))


if __name__ == '__main__':
    main()
