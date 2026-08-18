# -*- coding: utf-8 -*-
"""make_figures.py — SPEC §5 出图 (300 dpi)

图1  fig_pred_vs_true.png   训练集/测试集 预测 vs 真值 散点 (GP 与 RF 双面板, 双对数)
图2  fig_response_surface.png  beta x V_rad 二维响应面切片
     (切片固定 gamma1=2.602 定标值, s=1.0, radiator=True;
      叠加粗网格解析模型直算校验点, 标注相对误差)
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gen_dataset import evaluate  # noqa: E402
from surrogate_io import (features_from_frame, load_bundle,  # noqa: E402
                          make_features, predict_u_peak)

CASE4 = dict(gamma1=2.602, beta=0.0, V_rad=2.0, s=1.0)
DPI = 300


# ---- 中文字体探测: 有 CJK 字体就用中文标签, 否则退回英文(避免豆腐块) ----
def _setup_font():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC'):
        if name in have:
            plt.rcParams['font.family'] = [name]
            plt.rcParams['axes.unicode_minus'] = False
            return True
    return False


ZH = _setup_font()


def L(zh, en):
    return zh if ZH else en


def load_data():
    for cand in ('data/dataset.parquet', 'data/dataset.csv'):
        p = os.path.join(HERE, cand)
        if os.path.exists(p):
            df = pd.read_parquet(p) if p.endswith('.parquet') else pd.read_csv(p)
            if df['radiator'].dtype == object:
                df['radiator'] = df['radiator'].astype(str).str.lower().isin(('true', '1'))
            return df
    sys.exit('找不到数据集')


def fig_pred_vs_true(df, bundles, metrics, out):
    with open(os.path.join(HERE, 'models', 'split.json'), encoding='utf-8') as fh:
        idx_te = np.array(json.load(fh)['idx_test'])
    mask_te = np.zeros(len(df), bool)
    mask_te[idx_te] = True
    X = features_from_frame(df)
    u = df['u_peak'].to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, kind in zip(axes, ('GP', 'RF')):
        u_hat = predict_u_peak(bundles[kind], X)
        ax.scatter(u[~mask_te], u_hat[~mask_te], s=14, alpha=0.35, c='#7f9fc4',
                   edgecolors='none', label=L('训练集 (80%)', 'train (80%)'))
        ax.scatter(u[mask_te], u_hat[mask_te], s=26, alpha=0.9, c='#c1272d',
                   edgecolors='none', label=L('测试集 (20%)', 'held-out (20%)'))
        lim = [0.9 * min(u.min(), u_hat.min()), 1.1 * max(u.max(), u_hat.max())]
        ax.plot(lim, lim, 'k--', lw=1, zorder=0)
        ax.set_xscale('log'), ax.set_yscale('log')
        ax.set_xlim(lim), ax.set_ylim(lim)
        ax.set_xlabel(L('解析模型真值 $u_{peak}$ [m/s]', 'analytic truth $u_{peak}$ [m/s]'))
        ax.set_ylabel(L('代理模型预测 [m/s]', 'surrogate prediction [m/s]'))
        m = metrics['models'][kind]
        ax.set_title('%s — %s MAPE %.2f%%  RMSE$_{log}$ %.3f'
                     % (kind, L('测试集', 'held-out'), 100 * m['test_mape'],
                        m['test_rmse_log']))
        ax.xaxis.set_minor_formatter(NullFormatter())   # 双对数轴次刻度标签会互相压叠
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
        ax.grid(alpha=0.25, which='both', lw=0.4)
    fig.suptitle(L('代理模型标定: 预测 vs 解析模型真值 (N=%d, 目标=log u_peak)',
                   'Surrogate parity plot (N=%d, target=log u_peak)') % len(df))
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print('[图1]', out)


def fig_response_surface(df, bundle, kind, out, n_grid=60, n_check=(6, 4)):
    """beta x V_rad 响应面切片 + 粗网格解析直算校验。"""
    beta = np.logspace(-2, 2, n_grid)
    vrad = np.linspace(0.5, 4.0, n_grid)
    B, V = np.meshgrid(beta, vrad)
    Xg = make_features(np.full(B.size, CASE4['gamma1']), B.ravel(), V.ravel(),
                       np.full(B.size, CASE4['s']))
    U = predict_u_peak(bundle, Xg).reshape(B.shape)

    # 粗网格解析直算校验 (每点 ~0.4 s)
    bc = np.logspace(-2, 2, n_check[0])
    vc = np.linspace(0.5, 4.0, n_check[1])
    pts, rel = [], []
    for b in bc:
        for v in vc:
            truth = evaluate(CASE4['gamma1'], b, v, CASE4['s'], True)['u_peak']
            pred = float(predict_u_peak(bundle, make_features(
                CASE4['gamma1'], b, v, CASE4['s']))[0])
            pts.append((b, v))
            rel.append(abs(pred - truth) / truth)
    pts = np.array(pts)
    rel = np.array(rel)

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    cf = ax.contourf(B, V, U, levels=24, cmap='viridis')
    cs = ax.contour(B, V, U, levels=8, colors='w', linewidths=0.6, alpha=0.7)
    ax.clabel(cs, fmt='%.1e', fontsize=7)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=100 * rel, cmap='autumn_r', s=70,
                    edgecolors='k', linewidths=0.6, vmin=0, vmax=max(10, 100 * rel.max()),
                    marker='s', zorder=5)
    tr = df[df['radiator']]
    ax.scatter(np.maximum(tr['beta'], 1e-2), tr['V_rad'], s=5, c='k', alpha=0.18,
               zorder=3, label=L('训练样本(含散热器层)', 'training samples (radiator)'))
    ax.set_xscale('log')
    ax.set_xlabel(L(r'油箱柔度 $\beta$  [-]  (对数轴; $\beta$=0 已钳到 $10^{-2}$ 显示)',
                    r'tank compliance $\beta$ [-] (log; $\beta$=0 clipped to $10^{-2}$)'))
    ax.set_ylabel(L(r'散热器容积 $V_{rad}$ [m$^3$]', r'radiator volume $V_{rad}$ [m$^3$]'))
    ax.set_title(L(r'响应面切片: $\gamma_1$=%.3f, $s$=%.1f, 有散热器 — %s 代理',
                   r'Response slice: $\gamma_1$=%.3f, $s$=%.1f, radiator on — %s surrogate')
                 % (CASE4['gamma1'], CASE4['s'], kind))
    # 先建误差色条 -> 主量色条最终贴着坐标区(matplotlib 逐个向外挤)
    fig.colorbar(sc, ax=ax, label=L('直算校验点 相对误差 [%]', 'check-point rel. error [%]'))
    fig.colorbar(cf, ax=ax, label=L(r'预测 $u_{peak}$ [m/s]', r'predicted $u_{peak}$ [m/s]'))
    ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print('[图2] %s  (校验点 %d 个, 相对误差 中位 %.2f%% / 最大 %.2f%%)'
          % (out, len(rel), 100 * np.median(rel), 100 * rel.max()))
    return dict(n_check=len(rel), rel_median=float(np.median(rel)),
                rel_max=float(np.max(rel)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-grid', type=int, nargs=2, default=(6, 4),
                    help='响应面上解析直算校验网格 (n_beta n_Vrad)')
    a = ap.parse_args()
    df = load_data()
    with open(os.path.join(HERE, 'metrics.json'), encoding='utf-8') as fh:
        metrics = json.load(fh)
    bundles = {k: load_bundle(os.path.join(HERE, 'models', f'{k.lower()}.joblib'))
               for k in ('GP', 'RF')}
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    fig_pred_vs_true(df, bundles, metrics,
                     os.path.join(HERE, 'figures', 'fig_pred_vs_true.png'))
    best = min(metrics['models'], key=lambda k: metrics['models'][k]['test_mape'])
    info = fig_response_surface(df, bundles[best], best,
                                os.path.join(HERE, 'figures', 'fig_response_surface.png'),
                                n_check=tuple(a.check_grid))
    with open(os.path.join(HERE, 'figures', 'surface_check.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(model=best, slice=CASE4, **info), fh, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
