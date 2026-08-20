# analytic_model.py v2 — 油路集中参数解析模型（2026-08-13 重写交付）

**把变压器油路简化成液感-液容网络，用一份几十行的常微分方程组，替 CFD 回答"这个数量级本来应该是多少"。**

同一个工况，CFD 一次要按天算，本模型 RK4 全窗口积分 **~0.4 s**；配套的 `surrogate/` ML 代理再把单点求解压到 **~0.1 ms**（GP 推理），held-out **MAPE 0.68%** —— 参数扫描从"排队等机时"变成"回车就出"。

## 与 v1 规格（1_STATE §5）的关系
v1 从未保存到本机（已确认缺失），本 v2 按规格重写并扩展。规格项逐条对照：

| v1 规格 | v2 状态 |
|---|---|
| C1 = V/ρc² ≈ 1.43e-9 | ✅ 同式（V_oil/K），且乘 (1+beta_tank) 扩展油箱柔度 |
| L1 = ρl/A × L_EFF | ✅ gamma1 即 L_EFF 倍率，先验 1.5~2.5 |
| 非线性阻力 a·q + b·q\|q\| | ✅ a=Poiseuille 层流项，b=K_minor 局部损失项 |
| 散热器支路开关 | ✅ 升级为双管环路（供/回两支路 + 散热器液容 C2=V_rad/K） |
| RK4 | ✅ 定步长 2e-5 s |
| 定标 = 网格搜索 L_EFF×K_minor | ✅ 粗细两级网格，目标=时域波形整段 RMS（08-12 决策口径） |
| — | 🆕 不可压模式 = C→0 解析极限（q_pipe ≡ Q(t)，②的被预测对象） |
| — | 🆕 beta_tank 油箱柔度扫参（回答"油箱影响多大"） |
| — | 🆕 --scenarios 场景批跑 + 动作阈值反演 |

## 验证锚点（未定标，gamma1=2.0, K_minor=2.0，合成源）

> 下表只给**判定与倍率**。模型与 CFD/实测的具体流速、压力、实测频率数值属未发表内容，
> 一律记 `[见论文]`；跑一遍本仓库的代码即可复现"模型"侧的全部数字。

| 检验 | 模型 | CFD/实测 | 判定 |
|---|---|---|---|
| 110 f_H | 4.59 Hz | [见论文] | ✅ 落在实测包络带内 |
| 100 f_H | 12.9 Hz (γ=2) | [见论文] | ✅ γ≈1.6 时命中，定标可收 |
| ② 不可压流速峰 | [见论文] | [见论文] | ✅ 逐位相等（源强锚定于此，属自洽非独立验证） |
| 定标自恢复测试 | γ=2.0 精确恢复，rel_RMS 0.6% | 真值 γ=2.0 | ✅（2026-08-13 修复后） |
| ① 可压流速峰 | [见论文] | [见论文] | ⚠ 模型偏高约 1.5×，定标前可接受 |
| ② 不可压压力峰 | [见论文] | [见论文] | ⚠ 模型偏高约 4×，合成源 dQ/dt 偏硬所致，真 Q 定标后复核 |
| 150ms 窗口捕获首峰 | 全场景 300ms 峰=150ms 峰 | 08-12 窗口冻结决策 | ✅ 独立佐证 |

## 用法
```
python analytic_model.py --scenarios                    # 场景批跑（无需数据文件）
python analytic_model.py results.csv --calibrate        # 用①的results.csv定标gamma1/K_minor
python analytic_model.py results.csv --radiator         # 定标后正跑
python analytic_model.py --scenarios --gamma1 1.8 --k-minor 1.2   # 用定标值重跑预测
```
定标输入 = postproc 流水线的 results.csv（SPEC §8 列）。**待办：把①（可压基线）的
results.csv 从仿真机丢进 00_INBOX，定标即可执行。**

## 已知局限（论文写作时须申明）
1. 合成源 Q(t)=k·d(i²)/dt 只锚定峰值，相位/包络细节以真 Q 为准；
2. 监测点压力取油箱端推动压力 × 0.5（惯性程对半近似）；
3. 100 机组源强按端饼力比 0.1 缩放，为量级判断，不入论文数字；
4. 绕组准静态假设（激励 100Hz vs 绕组轴向 f_n≈44Hz），共振修正系数未计入。

## 2026-08-13 对抗性核查修正（物理审稿 agent，三条重要）
1. **散热器影响的"方向"依赖定标**：机理=散热器液容把 f_H 下移（√(C比) 律），
   继电器包络带响应升还是降，取决于新旧 f_H 相对激励包络带（2~10Hz）的位置——
   γ=2 先验下 4.59→3.25Hz（离带、降 23%）；若真实 γ 偏小（f_H 基线 ~6Hz），
   加散热器反而把 f_H 推入带内（可能升）。**④ 出数前，"散热器降低流速"不当结论写。**
   另：散热器对 100Hz 高频旁路几乎无贡献（支路惯性在 100Hz 隔离，<5%），
   高频旁路始终由油箱自身液容主导。
2. **油箱柔度 β 非单调**：f_H(β)=f_H0/√(1+β) 扫过包络带时响应先升后降；
   本 README 场景表的单调下降是 γ=2（f_H0 已在带内）的特例。
   稳健结论只有一条：被动柔性放大上限=谐振品质因数（几十），
   到不了继电器动作阈值 0.8 m/s 所需的 ~10³ 倍源流量 ——
     单向耦合给出的**几十 m/s 量级**流速必为伪影（具体数值见论文）。
3. **150ms 记录的可辨识边界**：包络带（4~5Hz）在 150ms 内不足 3/4 周期，
   其参数（f_H、阻尼、包络响应幅值）在**任何域**都不能从该记录辨识——
   定标只对 ≥20Hz 内容合法；包络带结论 = 模型外推（申明假设）或动用 restart 延长（08-12 决策留的后手）。

---

# surrogate/ — ML 代理模型一期方法卡（2026-08-18 交付）

一句话:用本解析模型批量造数据,训练 sklearn 代理模型,把 4 个油路参数 → 继电器管流速峰值
的一次求解从 **~0.4 s** 压到 **~0.1 ms**(GP 单点推理),给 ④ 算例留了盲测钩子。

## 数据来源
- **唯一数据源 = 本仓库的 `analytic_model.py`**(不含任何 CFD 数据)。
  每个样本 = 一次 `q_synthetic('110')` 造源 + 一次 `solve_compressible` RK4 积分 + `peaks()` 取峰。
- 固定量(与定标口径一致,不参与采样):机组 `110`、`K_minor=2.0`、窗口 `T=0.30 s`、
  源步长 `dt_src=1e-4`、求解步长 `dt=2e-5`、取峰窗 `0~150 ms`、基线源强 `q_peak`（取值见 `analytic_model.UNITS['110']`）。
- 规模 N=2000,种子 42,`joblib` 10 进程,耗时 **198 s**(0.10 s/样本)。
- 落盘 `surrogate/data/dataset.csv`(本机装不上 pyarrow,SPEC §2 允许 CSV)+ `dataset_meta.json`。
- **可复现**:`sha256=da6e39b04120690c70fc20dae7ce6912…`;jobs=10 与 jobs=6 两次独立运行逐位一致。

## 参数域(三层拉丁超立方)
| 层 | 占比 | γ₁ | β(油箱柔度) | V_rad [m³] | s(源幅值缩放) |
|---|---|---|---|---|---|
| 连续层 `radiator=True` | 80% (1600) | [1.5, 3.5] 均匀 | [0.01, 100] 对数均匀 | [0.5, 4.0] 均匀 | [0.5, 2.0] 均匀 |
| 无散热器层 `radiator=False` | 15% (300) | 同上 | 同上 | 特征记 0 | 同上 |
| 刚性油箱层 `radiator=True` | 5% (100) | 同上 | **0** | [0.5, 4.0] 均匀 | 同上 |

**奇点防守**:`radiator=True` 且 `V_rad < 0.5` 一律禁止 —— C₂=V_rad/K→0 会让 `dP2=(qa-qb)/C2`
除零。采样域已避开,`gen_dataset._assert_domain` / `evaluate` / 内核三处都有断言。

**内核改动仅此一处(SPEC §2a 纯增量)**:`solve_compressible(..., V_rad_override=None)`。
默认 `None` 时逐位等同原行为(pytest 有位相等断言);回归卫兵
`python surrogate/regression/check_regression.py` 校验 `--scenarios` 输出与基准逐字一致。

## 模型
- 输入 4 维 → 特征 `[γ₁, log1p(β), V_rad, s]`,`StandardScaler` 标准化。
- **训练目标 `log(u_peak)`**,不是原值 —— 数据集 u_peak 跨 **225 倍**动态范围。
- 两个基线(SPEC §3 禁止贪大):
  - `GaussianProcessRegressor`,核 = `C·Matern(ν=2.5, ARD 4维) + WhiteKernel`,`normalize_y=True`,
    2 次重启;给预测均值 **+ 方差**(log 域 σ,原尺度对应乘性带 `u·exp(±2σ)`)。
  - `RandomForestRegressor`,500 棵树。
- 切分:held-out 20%,按 **(层 × log β 分箱)** 分层抽样,种子 42(共 400 个测试样本,5 个 β 箱)。

## 指标(公式写死在此)
- **MAPE = mean( |û − u| / u )**,原尺度(不是 log 域)。
- **RMSE_log = sqrt( mean( (log û − log u)² ) )**。
- 5 折 CV = `KFold(n_splits=5, shuffle=True, random_state=42)`,在训练集内部跑。

| 模型 | held-out MAPE | held-out RMSE_log | 5 折 CV MAPE | 5 折 CV RMSE_log | 拟合耗时 |
|---|---|---|---|---|---|
| **GP (Matern)** | **0.676%** | 0.0099 | 0.720% ± 0.041% | 0.0112 ± 0.0006 | 89 s |
| **RF (500 trees)** | **6.078%** | 0.0802 | 7.073% ± 0.280% | 0.0918 ± 0.0046 | 0.5 s |

分层 held-out MAPE(GP):连续 0.68% /
无散热器 0.69% / 刚性 0.65% —— 各层均匀,无薄弱层。
响应面上另取 35 个**解析模型直算**校验点:相对误差 中位 0.28% / 最大 4.53%。

## 已知局限(论文/汇报须申明)
1. **单输出**:只预测 150 ms 窗内 |u| 峰值。压力峰、达峰时刻、多机组(100)、CFD 数据训练、
   部署/界面 —— 全部在 SPEC §6 边界外,本期不做(见 roadmap)。
2. **参数域外不外推**:γ₁∈[1.5,3.5]、β∈{0}∪[0.01,100]、V_rad∈[0.5,4.0]、s∈[0.5,2.0]。
   越域预测无效;`radiator=True` 且 V_rad<0.5 直接报错(除零奇点)。
3. **源波形为合成锚定**:`q_synthetic` 的 Q(t)=k·d(i²)/dt 只把峰值锚定到 ② 不可压算例的实测值[见论文],
   相位/包络细节不可信(同本 README「已知局限」第 1 条)。**真 Q(t) 定标后,数据集与两个模型
   都必须重新生成、重新训练**;代理模型继承解析模型的全部物理局限,它只学解析模型,不学真实。

## 用法
```
python surrogate/gen_dataset.py --n 2000 --jobs 10     # 造数据(154 s)
python surrogate/train_surrogate.py                    # 训 GP+RF, 写 metrics.json
python surrogate/make_figures.py --check-grid 7 5      # 两张 300dpi 图
python surrogate/predict_case4.py                      # ④ 盲测两行 + 写 PREDICTION_case4.md
python surrogate/regression/check_regression.py        # 内核回归卫兵
python -m pytest surrogate/tests/ -v                   # 10 项冒烟/复现测试
```

## 产物清单
| 文件 | 作用 |
|---|---|
| `surrogate/gen_dataset.py` | 三层 LHS 采样 + 批量调解析模型 + 复现哈希 |
| `surrogate/train_surrogate.py` | GP/RF 训练、分层切分、MAPE/RMSE_log/5折CV |
| `surrogate/surrogate_io.py` | 特征约定与模型存取(dict 打包,不依赖自定义类) |
| `surrogate/make_figures.py` | 图1 预测vs真值散点、图2 β×V_rad 响应面切片 |
| `surrogate/predict_case4.py` | ④ 盲测两行输出 + 生成 PREDICTION_case4.md |
| `surrogate/PREDICTION_case4.md` | **④ 盲测件(CFD 出数前提交,时间戳即证据)** |
| `surrogate/data/dataset.csv` + `dataset_meta.json` | N=2000 数据集 + 元信息/哈希 |
| `surrogate/models/{gp,rf}.joblib` + `split.json` | 训好的模型 + 测试集索引 |
| `surrogate/metrics.json` | 全部指标(README 表格的数据源) |
| `surrogate/figures/*.png` | 两张 300 dpi 图 |
| `surrogate/regression/baseline.txt` + `check_regression.py` | 内核回归基准与卫兵 |
| `surrogate/tests/test_surrogate.py` | pytest |
