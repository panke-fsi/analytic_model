# -*- coding: utf-8 -*-
"""pytest — SPEC §5 工程纪律:
  1. 数据生成种子可复现(同种子同哈希, 且串行/并行一致)
  2. 模型加载与预测冒烟
  3. 奇点防守断言生效
  4. 内核回归卫兵(--scenarios 输出与基准逐字一致)
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

SUR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SUR)
sys.path.insert(0, SUR)
sys.path.insert(0, ROOT)

import analytic_model as am  # noqa: E402
from gen_dataset import build_design, dataset_hash, evaluate  # noqa: E402
from surrogate_io import load_bundle, make_features, predict_u_peak  # noqa: E402

N_SMALL = 16


def _build(n, jobs=1):
    design = build_design(n, seed=42)
    rows = design.to_dict('records')
    call = lambda r: evaluate(r['gamma1'], r['beta'], r['V_rad'], r['s'], r['radiator'])
    if jobs == 1:
        res = [call(r) for r in rows]
    else:
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=jobs)(delayed(evaluate)(
            r['gamma1'], r['beta'], r['V_rad'], r['s'], r['radiator']) for r in rows)
    df = pd.concat([design, pd.DataFrame(res)], axis=1)
    df['log_u_peak'] = np.log(df['u_peak'])
    return df


# ---------- 1. 种子可复现 ----------
def test_design_is_deterministic():
    a, b = build_design(200, seed=42), build_design(200, seed=42)
    pd.testing.assert_frame_equal(a, b)
    c = build_design(200, seed=7)
    assert not np.allclose(a['gamma1'].to_numpy(), c['gamma1'].to_numpy()), '换种子应换设计'


def test_dataset_hash_reproducible_and_parallel_invariant():
    h1 = dataset_hash(_build(N_SMALL, jobs=1))
    h2 = dataset_hash(_build(N_SMALL, jobs=1))
    assert h1 == h2, '同种子两次串行运行哈希不一致'
    h3 = dataset_hash(_build(N_SMALL, jobs=2))
    assert h1 == h3, '并行与串行哈希不一致(evaluate 不是纯函数?)'


def test_layer_proportions_and_no_nan():
    df = build_design(2000, seed=42)
    vc = df['layer'].value_counts()
    assert vc['continuous'] == 1600 and vc['no_radiator'] == 300 and vc['rigid_tank'] == 100
    assert (df.loc[df['layer'] == 'rigid_tank', 'beta'] == 0).all()
    assert (df.loc[df['layer'] == 'no_radiator', 'V_rad'] == 0).all()
    assert not df.isna().any().any()


# ---------- 3. 奇点防守 ----------
def test_singularity_guard_in_kernel():
    t, Q = am.q_synthetic('110', 0.05, 1e-4)
    with pytest.raises(ValueError):
        am.solve_compressible('110', t, Q, radiator=True, T=0.05, V_rad_override=0.0)


def test_singularity_guard_in_evaluate():
    with pytest.raises(AssertionError):
        evaluate(2.0, 1.0, 0.2, 1.0, True)


def test_v_rad_override_default_is_bitwise_identical():
    t, Q = am.q_synthetic('110', 0.10, 1e-4)
    kw = dict(gamma1=2.0, k_minor=2.0, radiator=True, T=0.10)
    a = am.peaks(am.solve_compressible('110', t, Q, **kw))['u_peak']
    b = am.peaks(am.solve_compressible('110', t, Q, V_rad_override=2.0, **kw))['u_peak']
    assert a == b, 'V_rad_override=UNITS 值时必须逐位等同默认路径'


# ---------- 2. 模型加载与预测冒烟 ----------
@pytest.mark.parametrize('kind', ['gp', 'rf'])
def test_model_load_and_predict(kind):
    path = os.path.join(SUR, 'models', f'{kind}.joblib')
    if not os.path.exists(path):
        pytest.skip('模型未训练, 先跑 train_surrogate.py')
    bundle = load_bundle(path)
    X = make_features([2.602, 2.0], [0.0, 10.0], [2.0, 3.0], [1.0, 1.5])
    u = predict_u_peak(bundle, X)
    assert u.shape == (2,)
    assert np.all(np.isfinite(u)) and np.all(u > 0), '预测须为有限正值'
    assert np.all(u < 1.0), '预测量级失控(u_peak 应远小于 1 m/s)'
    if kind == 'gp':
        u2, sd = predict_u_peak(bundle, X, return_std=True)
        assert np.allclose(u, u2) and np.all(sd >= 0)


def test_surrogate_tracks_analytic_on_case4():
    path = os.path.join(SUR, 'models', 'rf.joblib')
    if not os.path.exists(path):
        pytest.skip('模型未训练')
    truth = evaluate(2.602, 0.0, 2.0, 1.0, True)['u_peak']
    u = float(predict_u_peak(load_bundle(path), make_features(2.602, 0.0, 2.0, 1.0))[0])
    assert 0.2 < u / truth < 5.0, '代理与解析直算量级严重不符 (u=%g truth=%g)' % (u, truth)


# ---------- 4. 内核回归卫兵 ----------
def test_kernel_regression_baseline():
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    r = subprocess.run([sys.executable,
                        os.path.join(SUR, 'regression', 'check_regression.py')],
                       cwd=ROOT, env=env, capture_output=True)
    assert r.returncode == 0, r.stdout.decode('utf-8', 'replace')
