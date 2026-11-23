# _t_speed_features.py — 加速机制的单元/冒烟测试。
# 覆盖：部分后向扫描、割上限、lift 热启动（同一状态两次求解）。
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(errors="replace")

from code.config import (BackwardScanConfig, CutCapConfig,
                         load_problem_config, load_solver_config)
from code.problem_data import DefineProblem
from code.subproblem import make_stage_subproblem
from utils.async_engine import backward_scan_stages
from utils.cut import Cut, trivial_cut
from utils.cut_pool import StageCutPool


def test_scan():
    cfg = BackwardScanConfig(mode="block_backlog", block_size=10,
                            anchor_root_stages=2, anchor_tail_stages=3,
                            points_per_stage=1, backlog_cap=2,
                            full_every=0, offset_mode="worker_iter")
    seen = set()
    for r in range(1, 7):
        stages, full = backward_scan_stages(60, r, 0, cfg)
        assert not full
        assert stages == sorted(set(stages), reverse=True)
        assert 1 in stages and 2 in stages and 58 in stages and 60 in stages
        seen.update(stages)
    assert set(range(1, 61)).issubset(seen | {1, 2, 58, 59, 60})
    # full_every 强制全扫
    cfg2 = BackwardScanConfig(mode="block", block_size=20, full_every=5)
    stages, full = backward_scan_stages(60, 5, 0, cfg2)
    assert full and stages == list(range(60, 0, -1))
    print("scan OK")


def test_cap():
    pool = StageCutPool(1, deletion_minimum=1, active_cap=5,
                        cap_policy="nd_oldest", cap_batch=1)
    pool.seed([trivial_cut(1, np.zeros(4), 4)])
    rng = np.random.default_rng(0)
    for i in range(30):
        st = rng.normal(size=4)
        c = Cut(float(rng.normal()), rng.normal(size=4), st, 1,
                float(rng.normal()), i + 1)
        c.uid = ("t", i)
        pool.add(c)
    assert len(pool.active) <= 5 + 1, len(pool.active)
    assert len(pool.all_cuts) == 31
    assert pool.n_cap_evicted > 0
    print("cap OK", len(pool.active), len(pool.all_cuts), pool.n_cap_evicted)


def test_lift_warm():
    pcfg = load_problem_config(ROOT / "test" / "_cfg_smoke_tier2_cutlift"
                               / "problem.toml")
    scfg = load_solver_config(ROOT / "test" / "_cfg_smoke_tier2_cutlift"
                              / "solver.toml", resolve=False)
    prob = DefineProblem(pcfg)
    sub = make_stage_subproblem(prob.T, prob, scfg)
    sub.set_state(np.asarray(prob.initial_state(), dtype=float))
    sub.set_scene(prob.pool[0])
    sub.solve_lp()
    pi = np.asarray(sub.gradient("dj"), dtype=float)
    v1 = sub.solve_lift(pi, time_limit=2.0, rel_gap=1e-9, value="best_bnd")
    w = sub.last_lift_values()
    assert v1 is not None and w is not None
    sub.set_scene(prob.pool[0])
    sub.solve_lp()
    v2 = sub.solve_lift(pi, time_limit=2.0, rel_gap=1e-9, value="best_bnd",
                        warm_values=w, warm_source="prev")
    assert v2 is not None
    info = sub.last_lift_info
    assert info is not None and info.get("warm_used")
    print("lift warm OK", v1, v2, info.get("start_ok"))


if __name__ == "__main__":
    test_scan()
    test_cap()
    test_lift_warm()
    print("SPEED_FEATURES_OK")
