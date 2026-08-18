# -*- coding: utf-8 -*-
"""surrogate_io.py — 代理模型的特征约定与存取。

刻意只用 dict 打包 (scaler + model + 元数据), 不定义自定义类:
joblib 反序列化不依赖本模块的类定义, 加载方只需要 sklearn 本身。
"""
import os

import joblib
import numpy as np

# SPEC §3: 输入标准化; beta 用 log1p 特征
FEATURES = ['gamma1', 'log1p_beta', 'V_rad', 's']
TARGET = 'log_u_peak'


def make_features(gamma1, beta, V_rad, s):
    """原始 4 参数 -> 模型输入矩阵 (n, 4)。beta 走 log1p, 兼容 beta=0 的刚性层。"""
    gamma1, beta, V_rad, s = (np.atleast_1d(np.asarray(v, dtype=float))
                              for v in (gamma1, beta, V_rad, s))
    return np.column_stack([gamma1, np.log1p(beta), V_rad, s])


def features_from_frame(df):
    return make_features(df['gamma1'], df['beta'], df['V_rad'], df['s'])


def save_bundle(path, scaler, model, kind, meta=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(dict(scaler=scaler, model=model, kind=kind,
                     features=FEATURES, target=TARGET, meta=meta or {}), path)


def load_bundle(path):
    return joblib.load(path)


def predict_u_peak(bundle, X, return_std=False):
    """输入原始特征矩阵 (n,4) -> u_peak [m/s]。

    模型在 log 域训练, 这里统一做 exp 还原。GP 的 std 是 **log 域** 标准差,
    对应的原尺度不确定带是乘性的: [u*exp(-k*sd), u*exp(+k*sd)]。
    """
    Xs = bundle['scaler'].transform(np.asarray(X, dtype=float))
    if return_std:
        mu, sd = bundle['model'].predict(Xs, return_std=True)
        return np.exp(mu), np.asarray(sd, dtype=float)
    return np.exp(bundle['model'].predict(Xs))
