# _make_speed_cfgs.py — 生成 T60 加速筛选的逐臂配置（只新增 test/_cfg_speed_t60_*）。
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "test" / "_cfg_speed_t60_base"

LIFT_HEAD = """
[cut_lift]
enabled = true
scope = "selected"
lift_stages = [58, 59, 60]
mode = "always"
value = "best_bnd"
time_limit = 0.05
rel_gap = 1e-9
abs_gap = 0.0
safety_margin = 1e-6
scene_count = 30
point_prob = 0.5
every = 5
"""

ARMS = {
    "e1_lift_lp": LIFT_HEAD + 'warm_start = "lp"\nschedule = "always"\n',
    "e2_lift_prev": LIFT_HEAD + (
        'warm_start = "prev"\nwarm_cache = true\nwarm_cache_max = 512\n'
        'schedule = "always"\n'),
    "e3_lift_round": LIFT_HEAD + (
        'warm_start = "rounded_lp"\nschedule = "always"\n'),
    "e4_lp600": LIFT_HEAD + (
        'warm_start = "lp"\nschedule = "lp_then_lift"\n'
        'lp_warmup_s = 600.0\nlp_warmup_iters = 0\n'),
    "e5_lp1200": LIFT_HEAD + (
        'warm_start = "lp"\nschedule = "lp_then_lift"\n'
        'lp_warmup_s = 1200.0\nlp_warmup_iters = 0\n'),
    "e6_exact_prev": (
        LIFT_HEAD.replace('value = "best_bnd"', 'value = "exact"')
        .replace("time_limit = 0.05", "time_limit = 2.0")
        .replace("rel_gap = 1e-9", "rel_gap = 0.0")
        + 'warm_start = "prev"\nwarm_cache = true\n'
          'warm_cache_max = 512\nschedule = "always"\n'),
    "e7_exact_prev60": (
        LIFT_HEAD.replace('value = "best_bnd"', 'value = "exact"')
        .replace("time_limit = 0.05", "time_limit = 2.0")
        .replace("rel_gap = 1e-9", "rel_gap = 0.0")
        .replace("scene_count = 30", "scene_count = 60")
        + 'warm_start = "prev"\nwarm_cache = true\n'
          'warm_cache_max = 512\nschedule = "always"\n'),
    "e8_all_exact_prev": (
        LIFT_HEAD.replace('value = "best_bnd"', 'value = "exact"')
        .replace("time_limit = 0.05", "time_limit = 0.2")
        .replace("rel_gap = 1e-9", "rel_gap = 0.0")
        .replace('scope = "selected"', 'scope = "all"')
        .replace("lift_stages = [58, 59, 60]", "# lift_stages ignored for scope=all")
        .replace("scene_count = 30", "scene_count = 3")
        .replace("point_prob = 0.5", "point_prob = 0.25")
        .replace("every = 5", "every = 10")
        + 'warm_start = "prev"\nwarm_cache = true\n'
          'warm_cache_max = 512\nschedule = "always"\n'),
    "b1_cap100": """
[cut_cap]
enabled = true
per_stage = 100
policy = "nd_oldest"
min_keep = 1
batch = 10
""",
    "a2_scan20": """
[backward_scan]
mode = "block_backlog"
block_size = 20
anchor_root_stages = 3
anchor_tail_stages = 3
points_per_stage = 2
backlog_cap = 4
full_every = 0
offset_mode = "worker_iter"
sync_at_window_end = false
""",
    "a1_block10": "",
    "c1_qperturb": """
[forward_heuristic]
enabled = true
mode = "qperturb"
prob = 0.5
q_prob = 0.5
q_step = 1.0
resolve_prob = 1.0
dual_trials = false
""",
    "d1_fstart_prev": """
[forward_start]
mode = "prev"
min_iter = 20
prob = 0.5
""",
}


def main():
    if not BASE.exists():
        raise SystemExit(f"缺少 {BASE}")
    # 基座：把 tag/时限改成筛选口径
    solver = (BASE / "solver.toml").read_text(encoding="utf-8")
    solver = solver.replace('tag = "tier2_t60_seed2027"',
                            'tag = "speed_t60_base"')
    solver = solver.replace("max_train_seconds = 7200.0",
                            "max_train_seconds = 1800.0")
    (BASE / "solver.toml").write_text(solver, encoding="utf-8")
    for arm, extra in ARMS.items():
        d = ROOT / "test" / f"_cfg_speed_t60_{arm}"
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(BASE, d)
        s = (d / "solver.toml").read_text(encoding="utf-8")
        s = s.replace('tag = "speed_t60_base"', f'tag = "speed_t60_{arm}"')
        if arm == "a1_block10":
            s = s.replace("stage_block_size = 0", "stage_block_size = 10")
        s = s.rstrip() + "\n" + extra
        (d / "solver.toml").write_text(s, encoding="utf-8")
        print(f"wrote {d.name}")
    print("DONE")


if __name__ == "__main__":
    main()
