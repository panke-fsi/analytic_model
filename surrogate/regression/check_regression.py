# -*- coding: utf-8 -*-
"""回归卫兵 (SPEC 2a): 重跑 `analytic_model.py --scenarios`, 与基准逐字比对。

基准生成命令(冻结于 2026-08-18, 改动内核接口之前):
    PYTHONIOENCODING=utf-8 python analytic_model.py --scenarios > surrogate/regression/baseline.txt

用法:  python surrogate/regression/check_regression.py
返回码: 0=逐字一致  1=有 diff(判违规)
"""
import difflib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASELINE = os.path.join(HERE, "baseline.txt")


def current_output() -> str:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.run(
        [sys.executable, "analytic_model.py", "--scenarios"],
        cwd=ROOT, env=env, capture_output=True,
    )
    if proc.returncode != 0:
        sys.exit(f"[回归] --scenarios 运行失败:\n{proc.stderr.decode('utf-8', 'replace')}")
    return proc.stdout.decode("utf-8")


def main() -> int:
    with open(BASELINE, encoding="utf-8") as fh:
        base = fh.read()
    cur = current_output().replace("\r\n", "\n")
    base = base.replace("\r\n", "\n")
    if cur == base:
        print("[回归] PASS — --scenarios 输出与基准逐字一致")
        return 0
    print("[回归] FAIL — 输出与基准不一致, 判违规:")
    for line in difflib.unified_diff(base.splitlines(), cur.splitlines(),
                                     "baseline.txt", "current", lineterm=""):
        print(line)
    return 1


if __name__ == "__main__":
    sys.exit(main())
