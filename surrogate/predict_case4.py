# -*- coding: utf-8 -*-
"""predict_case4.py — ④ 算例盲测钩子 (SPEC §4.2)

④ 参数: gamma1=2.602 (calibration.json 定标值), beta=0 (刚性油箱),
        V_rad=2.0 m3 (有散热器), s=1.0 (基线源强 q_peak=4.063e-4)

输出两行:
  (a) 代理模型预测峰值 + GP 不确定带
  (b) 解析模型直算值 (同参数 solve_compressible)

  (a)-(b) = 代理误差 (纯 ML 拟合误差, 与物理无关)
  (b)-④CFD = 物理误差 (解析模型的降阶误差) —— 待 ④ CFD 出数后填

本脚本必须在 ④ CFD 结果存在之前运行并 git 提交, 时间戳即盲测证明。
"""
import argparse
import datetime as _dt
import json
import os
import platform
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from gen_dataset import (BASE_QPEAK, DT_SRC, K_MINOR, PEAK_WIN, T_WIN,  # noqa: E402
                         UNIT, evaluate)
from surrogate_io import load_bundle, make_features, predict_u_peak  # noqa: E402

CASE4 = dict(gamma1=2.602, beta=0.0, V_rad=2.0, s=1.0, radiator=True)
K_SIGMA = 2.0          # 不确定带宽度: ±2σ ≈ 95%


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'PREDICTION_case4.md'))
    ap.add_argument('--no-write', action='store_true', help='只打印, 不写 md')
    a = ap.parse_args()

    X = make_features(CASE4['gamma1'], CASE4['beta'], CASE4['V_rad'], CASE4['s'])

    gp = load_bundle(os.path.join(HERE, 'models', 'gp.joblib'))
    rf = load_bundle(os.path.join(HERE, 'models', 'rf.joblib'))
    u_gp, sd_log = predict_u_peak(gp, X, return_std=True)
    u_gp, sd_log = float(u_gp[0]), float(sd_log[0])
    u_rf = float(predict_u_peak(rf, X)[0])

    # log 域高斯 -> 原尺度乘性带
    lo, hi = u_gp * np.exp(-K_SIGMA * sd_log), u_gp * np.exp(K_SIGMA * sd_log)

    # (b) 解析模型直算 (同参数、同源波形、同窗口)
    truth = evaluate(CASE4['gamma1'], CASE4['beta'], CASE4['V_rad'],
                     CASE4['s'], CASE4['radiator'])
    u_true = truth['u_peak']

    with open(os.path.join(HERE, 'metrics.json'), encoding='utf-8') as fh:
        metrics = json.load(fh)
    best = min(metrics['models'], key=lambda k: metrics['models'][k]['test_mape'])
    u_best = u_gp if best == 'GP' else u_rf

    line_a = ('(a) 代理模型预测   u_peak = %.5f m/s   [GP %.5f, ±2σ 带 %.5f ~ %.5f]  '
              '(RF %.5f)' % (u_best, u_gp, lo, hi, u_rf))
    line_b = '(b) 解析模型直算   u_peak = %.5f m/s   @ t = %.1f ms' % (u_true, 1e3 * truth['t_u'])

    stamp = _dt.datetime.now().astimezone()
    print('=' * 78)
    print('④ 盲测 (γ1=%.3f, β=%.0f, V_rad=%.1f m3, s=%.1f, 有散热器)'
          % (CASE4['gamma1'], CASE4['beta'], CASE4['V_rad'], CASE4['s']))
    print(line_a)
    print(line_b)
    print('    代理误差 (a)-(b) = %+.3e m/s  (相对 %+.3f%%)'
          % (u_best - u_true, 100 * (u_best - u_true) / u_true))
    print('    物理误差 (b)-④CFD = 待 ④ CFD 出数后填')
    print('    生成时间戳: %s' % stamp.isoformat())
    print('=' * 78)

    if a.no_write:
        return 0

    md = _render_md(stamp, CASE4, u_best, best, u_gp, sd_log, lo, hi, u_rf,
                    u_true, truth, metrics)
    with open(a.out, 'w', encoding='utf-8') as fh:
        fh.write(md)
    print('[写出]', a.out)
    return 0


def _render_md(stamp, c, u_best, best, u_gp, sd_log, lo, hi, u_rf, u_true, truth, metrics):
    m = metrics['models']
    rel = 100 * (u_best - u_true) / u_true
    return f"""# PREDICTION — ④ 算例盲测 (代理模型 + 解析模型)

> **本文件在 ④ CFD 结果存在之前生成并提交。git 提交时间戳即盲测证明。**
> 生成时间: `{stamp.isoformat()}`
> 生成命令: `python surrogate/predict_case4.py`
> 环境: Python {platform.python_version()} / {platform.system()} {platform.release()}

## 1. ④ 工况参数(SPEC §4.2 冻结)

| 参数 | 值 | 出处 |
|---|---|---|
| `gamma1` 有效管长倍率 | **{c['gamma1']}** | `calibration.json` 定标值(①的 results.csv, rel_RMS 1.012) |
| `beta` 油箱柔度倍率 | **{c['beta']:.0f}**(刚性油箱) | SPEC §4.2 |
| `V_rad` 散热器容积 | **{c['V_rad']} m³**(有散热器) | `UNITS['110']` 几何 |
| `s` 源幅值缩放 | **{c['s']}** | ×基线 `q_peak` = {BASE_QPEAK:.4e} m³/s |
| 机组 / K_minor / 窗口 | `{UNIT}` / {K_MINOR} / T={T_WIN}s, 取峰窗 {PEAK_WIN[0]}~{PEAK_WIN[1]}s | 与定标口径一致 |

## 2. 两行预测(SPEC §4.2 要求的分层定位)

```
(a) 代理模型预测   u_peak = {u_best:.5f} m/s   [{best}]
        GP 均值 {u_gp:.5f} m/s, ±2σ 不确定带 {lo:.5f} ~ {hi:.5f} m/s  (log域 σ={sd_log:.4f})
        RF 点估计 {u_rf:.5f} m/s
(b) 解析模型直算   u_peak = {u_true:.5f} m/s   @ t = {1e3 * truth['t_u']:.1f} ms
```

**误差分层**

| 差值 | 数值 | 含义 |
|---|---|---|
| (a) − (b) | {u_best - u_true:+.3e} m/s ({rel:+.3f}%) | **代理误差** — 纯 ML 拟合误差,与物理无关 |
| (b) − ④CFD | *待 ④ CFD 出数后填* | **物理误差** — 集中参数解析模型的降阶误差 |

④ CFD 出数后,把 CFD 的 150 ms 窗内 |u| 峰值填进上表第二行即可完成分层归因:
代理误差应远小于物理误差,否则说明代理模型是瓶颈而非解析模型。

## 3. 代理模型出处

- 数据集: `{metrics['dataset']}`,N={metrics['n']},种子={metrics['seed']},三层 LHS 采样
- 特征: `{', '.join(metrics['features'])}`(标准化);目标: `{metrics['target']}`
- held-out 20%(按 log β 分箱分层)指标:
  GP MAPE **{100 * m['GP']['test_mape']:.2f}%** / RMSE_log {m['GP']['test_rmse_log']:.4f};
  RF MAPE **{100 * m['RF']['test_mape']:.2f}%** / RMSE_log {m['RF']['test_rmse_log']:.4f}
- ④ 工况(β=0 且有散热器)落在数据集的**刚性油箱层**内,属**内插**而非外推。

## 4. Caveat(必须与预测同时阅读)

1. **源波形为合成锚定**:`q_synthetic('110')` 的 Q(t)=k·d(i²)/dt 只把**峰值**锚定到 ②
   实测的 4.063e-4 m³/s,相位与包络细节不可信。真 Q(t) 定标后本预测须重训重出。
2. 代理模型只学了解析模型,**不学 CFD**。(a) 与 ④ CFD 之差 = 代理误差 + 物理误差,
   两者不可混淆;只有 (b) 才是解析模型对 ④ 的正式预测。
3. 参数域外不外推:γ1∈[1.5,3.5]、β∈{{0}}∪[0.01,100]、V_rad∈[0.5,4.0]、s∈[0.5,2.0]。
4. 单输出:只预测 150 ms 窗内 |u| 峰值,不含压力峰与达峰时刻。
5. 本文件不含任何"散热器使流速升/降"的科研结论 —— 按 README 2026-08-13 对抗性核查
   第 1 条,该结论在 ④ 出数前不当写。

---
*本文件由 `surrogate/predict_case4.py` 自动生成,不要手工编辑;重跑即覆盖。*
"""


if __name__ == '__main__':
    sys.exit(main())
