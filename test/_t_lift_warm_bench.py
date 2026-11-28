# _t_lift_warm_bench.py — 固定 (stage, scene, state) 下比较 lift MIP 热启动。
# 只读已有 T60 割池；不训练、不写 results。
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(errors="replace")

from code.config import load_problem_config, load_solver_config
from code.problem_data import DefineProblem
from code.subproblem import make_stage_subproblem
from utils.cut import pack
from utils.io import load_cuts

RUN = ROOT / "results" / "tier2_t60_seed2027_20261121_183735"
CFG = ROOT / "test" / "_cfg_speed_t60_e2_lift_prev"


def one(sub, state, scene, value, warm=None, *,
        time_limit=0.05, exact=False, rounded=False, fixed_mip=False):
    sub.set_state(state, require_int=True)
    sub.set_scene(scene)
    sub.solve_lp()
    lp_obj = float(sub.obj)
    pi = np.asarray(sub.gradient("dj"), dtype=float)
    src = "lp"
    if fixed_mip:
        sub.solve_mip()
        warm = sub.solution_values()
        src = "fixed_mip"
    elif rounded:
        src = "rounded_lp"
    b = sub.solve_lift(pi, time_limit=time_limit,
                       rel_gap=0.0 if exact else 1e-9,
                       value="exact" if exact else "best_bnd",
                       warm_values=warm, warm_source=src)
    info = sub.last_lift_info or {}
    val = None if b is None else float(b) + float(pi @ np.asarray(state, float))
    return (val, lp_obj, float(info.get("elapsed", 0.0)),
            bool(info.get("start_ok")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="58,59,60,30")
    ap.add_argument("--limit", type=float, default=0.05)
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    stages = tuple(int(x) for x in args.stages.split(",") if x.strip())
    pcfg = load_problem_config(CFG / "problem.toml")
    scfg = load_solver_config(CFG / "solver.toml", resolve=False)
    prob = DefineProblem(pcfg)
    cuts, _ = load_cuts(RUN, prob.T, prob.state_dim)
    scene = prob.pool[0]
    print("stage\tscene\tstrategy\tvalue\ttime_s\tstart_ok")
    for t in stages:
        if t > prob.T:
            continue
        sub = make_stage_subproblem(t, prob, scfg)
        nxt = cuts[t + 1] if t < prob.T else []
        sub.assemble(pack(nxt, prob.state_dim), key=("bench", t))
        cs = [c for c in cuts[t] if c.it > 0]
        c0 = sorted(cs, key=lambda c: c.it, reverse=True)[0]
        state = np.asarray(c0.state, dtype=float)
        # 4 个策略；prev 需要先跑一次 lift 生成缓存
        val, lp, dt, ok = one(sub, state, scene, None,
                              time_limit=args.limit, exact=args.exact)
        prev = sub.last_lift_values()
        gain = "None" if val is None else f"{val-lp:+.6f}"
        print(f"{t}\t0\tlp\t{val}\t{dt:.4f}\t{ok}\t"
              f"lp={lp:.6f}\tgain={gain}")
        for name, kw in (("rounded_lp", dict(rounded=True)),
                         ("fixed_mip", dict(fixed_mip=True))):
            val, lp2, dt, ok = one(sub, state, scene, None,
                                   time_limit=args.limit, exact=args.exact, **kw)
            gain = "None" if val is None else f"{val-lp2:+.6f}"
            print(f"{t}\t0\t{name}\t{val}\t{dt:.4f}\t{ok}\t"
                  f"lp={lp2:.6f}\tgain={gain}")
        if prev is not None:
            val, lp3, dt, ok = one(sub, state, scene, None, warm=prev,
                                   time_limit=args.limit, exact=args.exact)
            gain = "None" if val is None else f"{val-lp3:+.6f}"
            print(f"{t}\t0\tprev_lift\t{val}\t{dt:.4f}\t{ok}\t"
                  f"lp={lp3:.6f}\tgain={gain}")
        sub.free()
    print("LIFT_WARM_BENCH_OK")


if __name__ == "__main__":
    main()
