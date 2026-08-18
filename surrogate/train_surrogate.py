# -*- coding: utf-8 -*-
"""train_surrogate.py — 训练 GP + RF 双基线代理模型 (SPEC §3/§4)

切分:  held-out 20%, 按 (层 x log beta 分箱) 分层抽样, 种子 42
特征:  gamma1, log1p(beta), V_rad, s —— 全部标准化
目标:  log(u_peak)
指标:  MAPE = mean|u_hat - u| / u  (原尺度)
       RMSE_log = sqrt(mean((log u_hat - log u)^2))
       5 折 CV (KFold, shuffle, 种子 42) 在训练集上给 mean +- std

用法:
    python surrogate/train_surrogate.py                     # 用默认数据集
    python surrogate/train_surrogate.py --gp-max-train 1000 # GP 子采样(大 N 提速)
"""
import argparse
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from surrogate_io import (FEATURES, TARGET, features_from_frame,  # noqa: E402
                          predict_u_peak, save_bundle)

SEED = 42
CASE4 = dict(gamma1=2.602, beta=0.0, V_rad=2.0, s=1.0)   # ④ 盲测点, 只用于响应面切片定位


# ---------------- 指标 ----------------
def mape(u_true, u_pred):
    """SPEC §4 口径: mean|y_hat - y| / y (原尺度, 非 log 域)"""
    u_true = np.asarray(u_true, float)
    return float(np.mean(np.abs(np.asarray(u_pred, float) - u_true) / u_true))


def rmse_log(u_true, u_pred):
    return float(np.sqrt(np.mean((np.log(np.asarray(u_pred, float))
                                  - np.log(np.asarray(u_true, float))) ** 2)))


# ---------------- 分层切分 ----------------
def make_strata(df, n_bins=5):
    """分层键 = 层名 x log10(beta) 分箱; beta=0 单独成箱。

    样本数 <2 的箱无法分层抽样, 合并进同层最大的箱 (确定性, 不引入随机)。
    """
    lab = pd.Series(index=df.index, dtype=object)
    pos = df['beta'] > 0
    if pos.any():
        lb = np.log10(df.loc[pos, 'beta'])
        edges = np.linspace(lb.min(), lb.max() + 1e-12, n_bins + 1)
        idx = np.clip(np.digitize(lb, edges[1:-1]), 0, n_bins - 1)
        lab.loc[pos] = [f'b{i}' for i in idx]
    lab.loc[~pos] = 'b_zero'
    strata = df['layer'].astype(str) + '|' + lab.astype(str)

    counts = strata.value_counts()
    rare = counts[counts < 2].index
    for key in rare:
        layer = key.split('|', 1)[0]
        same = counts[[k for k in counts.index
                       if k.split('|', 1)[0] == layer and k not in rare]]
        strata[strata == key] = same.idxmax() if len(same) else counts.idxmax()
    return strata


# ---------------- 模型 ----------------
def build_gp(n_restarts=2):
    # 边界放宽自 (1e-3,1e3)/(1e-2,1e3): n=1600 上 constant_value 顶到上界 1e3,
    # 说明响应在标准化输入下非常平滑(长度尺度大, 需要大幅度补偿), 卡边界会欠拟合。
    kernel = (ConstantKernel(1.0, (1e-3, 1e6))
              * Matern(length_scale=np.ones(len(FEATURES)),
                       length_scale_bounds=(1e-2, 1e4), nu=2.5)
              + WhiteKernel(1e-4, (1e-12, 1e0)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=n_restarts, random_state=SEED)


def build_rf():
    return RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=-1)


def fit_one(kind, Xtr, ytr, gp_max_train=None, rng_seed=SEED, gp_restarts=2):
    """标准化 + 拟合。GP 可按需子采样(内存/时间 O(n^3))。"""
    scaler = StandardScaler().fit(Xtr)
    Xs = scaler.transform(Xtr)
    y = ytr
    n_used = len(Xs)
    if kind == 'GP' and gp_max_train and len(Xs) > gp_max_train:
        rng = np.random.default_rng(rng_seed)
        sel = rng.choice(len(Xs), size=gp_max_train, replace=False)
        sel.sort()
        Xs, y, n_used = Xs[sel], np.asarray(ytr)[sel], gp_max_train
    model = build_gp(gp_restarts) if kind == 'GP' else build_rf()
    t0 = time.time()
    model.fit(Xs, y)
    return scaler, model, time.time() - t0, n_used


def cross_val(kind, X, y, u, gp_max_train=None, n_splits=5, gp_restarts=2):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    ms, rs = [], []
    for tr, te in kf.split(X):
        scaler, model, _, _ = fit_one(kind, X[tr], y[tr], gp_max_train,
                                      gp_restarts=gp_restarts)
        u_hat = predict_u_peak(dict(scaler=scaler, model=model), X[te])
        ms.append(mape(u[te], u_hat))
        rs.append(rmse_log(u[te], u_hat))
    return dict(mape_mean=float(np.mean(ms)), mape_std=float(np.std(ms)),
                rmse_log_mean=float(np.mean(rs)), rmse_log_std=float(np.std(rs)),
                folds=n_splits, mape_folds=[float(v) for v in ms])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=None, help='dataset 路径 (默认自动找 parquet/csv)')
    ap.add_argument('--gp-max-train', type=int, default=0,
                    help='GP 训练集上限, 0=不限 (大 N 时可设 1000 提速)')
    ap.add_argument('--test-size', type=float, default=0.20)
    ap.add_argument('--bins', type=int, default=5, help='log beta 分层箱数')
    ap.add_argument('--no-cv', action='store_true', help='跳过 5 折 CV(冒烟提速)')
    ap.add_argument('--gp-restarts', type=int, default=2, help='GP 超参优化重启次数')
    a = ap.parse_args()

    path = a.data
    if path is None:
        for cand in ('data/dataset.parquet', 'data/dataset.csv'):
            if os.path.exists(os.path.join(HERE, cand)):
                path = os.path.join(HERE, cand)
                break
    if path is None or not os.path.exists(path):
        sys.exit('找不到数据集, 先跑 gen_dataset.py')
    df = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)
    if df['radiator'].dtype == object:
        df['radiator'] = df['radiator'].astype(str).str.lower().isin(('true', '1'))
    print('[数据] %s  行数=%d  层: %s' % (os.path.basename(path), len(df),
                                        df['layer'].value_counts().to_dict()))
    assert not df.isna().any().any(), 'dataset 含 NaN'
    assert (df['u_peak'] > 0).all(), 'u_peak 非正'

    X = features_from_frame(df)
    y = df[TARGET].to_numpy(float)
    u = df['u_peak'].to_numpy(float)

    # 分层键数不得超过测试集样本数(sklearn 硬约束), 小 N 时自动降箱
    n_test = int(np.floor(len(df) * a.test_size))
    bins = a.bins
    while bins > 1 and make_strata(df, bins).nunique() > n_test:
        bins -= 1
    strata = make_strata(df, bins)
    if bins != a.bins:
        print('[切分] 分层箱数 %d -> %d (测试集仅 %d 样本, 容不下更多分层键)'
              % (a.bins, bins, n_test))
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=a.test_size,
                                      random_state=SEED, stratify=strata)
    idx_tr.sort()
    idx_te.sort()
    print('[切分] train=%d  test=%d  分层键数=%d (log beta 箱数=%d)'
          % (len(idx_tr), len(idx_te), strata.nunique(), bins))

    gp_cap = a.gp_max_train or None
    metrics, bundles = {}, {}
    for kind in ('GP', 'RF'):
        scaler, model, fit_s, n_used = fit_one(kind, X[idx_tr], y[idx_tr], gp_cap,
                                               gp_restarts=a.gp_restarts)
        bundle = dict(scaler=scaler, model=model)
        rec = dict(fit_seconds=round(fit_s, 2), n_train_used=int(n_used),
                   n_train=int(len(idx_tr)), n_test=int(len(idx_te)))
        for tag, idx in (('train', idx_tr), ('test', idx_te)):
            if tag == 'test' and kind == 'GP':
                u_hat, sd = predict_u_peak(bundle, X[idx], return_std=True)
                rec['test_log_sigma_mean'] = float(np.mean(sd))
            else:
                u_hat = predict_u_peak(bundle, X[idx])
            rec[f'{tag}_mape'] = mape(u[idx], u_hat)
            rec[f'{tag}_rmse_log'] = rmse_log(u[idx], u_hat)
        if not a.no_cv:
            t0 = time.time()
            rec['cv5'] = cross_val(kind, X[idx_tr], y[idx_tr], u[idx_tr], gp_cap,
                                   gp_restarts=a.gp_restarts)
            rec['cv_seconds'] = round(time.time() - t0, 1)
        # 分层诊断
        u_hat_te = predict_u_peak(bundle, X[idx_te])
        rec['test_mape_by_layer'] = {
            str(k): mape(u[idx_te][m], u_hat_te[m])
            for k, m in ((k, (df['layer'].to_numpy()[idx_te] == k))
                         for k in df['layer'].unique()) if m.any()}
        if kind == 'GP':
            rec['kernel'] = str(model.kernel_)
        metrics[kind] = rec
        bundles[kind] = bundle
        save_bundle(os.path.join(HERE, 'models', f'{kind.lower()}.joblib'),
                    scaler, model, kind, meta=dict(n_train=int(n_used), seed=SEED,
                                                   data=os.path.basename(path)))
        print('[%s] fit %.1fs (n=%d)  test MAPE=%.3f%%  RMSE_log=%.4f'
              % (kind, fit_s, n_used, 100 * rec['test_mape'], rec['test_rmse_log']))
        if 'cv5' in rec:
            print('     5折CV MAPE=%.3f%% ± %.3f%%  RMSE_log=%.4f ± %.4f'
                  % (100 * rec['cv5']['mape_mean'], 100 * rec['cv5']['mape_std'],
                     rec['cv5']['rmse_log_mean'], rec['cv5']['rmse_log_std']))

    split = dict(seed=SEED, test_size=a.test_size, bins=a.bins,
                 idx_test=[int(i) for i in idx_te])
    with open(os.path.join(HERE, 'models', 'split.json'), 'w', encoding='utf-8') as fh:
        json.dump(split, fh)

    out = dict(dataset=os.path.basename(path), n=int(len(df)), seed=SEED, strata_bins=bins,
               features=FEATURES, target=TARGET,
               mape_formula='mean(|u_hat - u| / u), 原尺度',
               rmse_log_formula='sqrt(mean((log u_hat - log u)^2))',
               gp_max_train=a.gp_max_train, models=metrics)
    with open(os.path.join(HERE, 'metrics.json'), 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    best = min(metrics, key=lambda k: metrics[k]['test_mape'])
    ok = metrics[best]['test_mape'] < 0.10
    print('\n[验收 SPEC §4.1] held-out MAPE < 10%%: %s (最优 %s = %.3f%%)'
          % ('PASS' if ok else 'FAIL', best, 100 * metrics[best]['test_mape']))
    joblib.dump(dict(best=best), os.path.join(HERE, 'models', 'best.joblib'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
