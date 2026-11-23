# _t_speed_report.py — 读取一个或多个结果目录，汇总 LB@墙钟、迭代与时间分解。
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def read_dir(d: Path):
    rows = []
    p = d / "sddp_training_log.csv"
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = ln.split()
        if len(parts) == 6 and parts[0].isdigit():
            try:
                rows.append([int(parts[0]), float(parts[1]), float(parts[2]),
                             float(parts[3]), float(parts[4])])
            except ValueError:
                pass
    # 异步完成顺序与 iteration 号不一致；LB-vs-墙钟必须按 time 排。
    rows.sort(key=lambda r: r[3])
    speed = []
    sp = d / "speed_metrics.csv"
    if sp.exists():
        with sp.open(encoding="utf-8") as f:
            speed = list(csv.DictReader(f))
    meta = {}
    cp = d / "cuts.json"
    if cp.exists():
        try:
            meta = json.loads(cp.read_text(encoding="utf-8")).get("meta", {})
        except Exception:
            meta = {}
    return rows, speed, meta


def max_lb_at(rows, tmax):
    sub = [r[2] for r in rows if r[3] <= tmax]
    return max(sub) if sub else float("nan")


def time_to(rows, thr):
    hit = next((r for r in rows if r[2] >= thr), None)
    return hit[3] if hit else float("nan")


def summarize(d: Path):
    rows, speed, meta = read_dir(d)
    if not rows:
        return None
    f = lambda k: float(np.mean([float(x.get(k, 0) or 0)
                                  for x in speed])) if speed else 0.0
    out = {
        "dir": d.name,
        "iters": int(max(r[0] for r in rows)),
        "wall": float(max(r[3] for r in rows)),
        "lb_final": float(rows[-1][2]),
        "lb_1800": max_lb_at(rows, 1800),
        "lb_3600": max_lb_at(rows, 3600),
        "t_28500": time_to(rows, 28500),
        "t_28800": time_to(rows, 28800),
        "lb_strict": float(meta.get("lb_strict_best", 0) or 0),
        "active": int(meta.get("n_cuts", 0) or 0),
        "all_cuts": int(meta.get("n_all_cuts", 0) or 0),
        "n_lift_cuts": int(meta.get("cut_lift", {}).get("n_lift_cuts", 0) or 0),
        "n_lift_mip": int(meta.get("cut_lift", {}).get("n_lift_mip", 0) or 0),
        "n_fb": int(meta.get("cut_lift", {}).get("n_fallback", 0) or 0),
        "lift_s": float(meta.get("cut_lift", {}).get("lift_time_s", 0) or 0),
        "warm_attempt": int(meta.get("cut_lift", {}).get("n_warm_attempt", 0) or 0),
        "warm_used": int(meta.get("cut_lift", {}).get("n_warm_used", 0) or 0),
        "warm_ok": int(meta.get("cut_lift", {}).get("n_warm_ok", 0) or 0),
        "fwd_s": f("fwd_s"),
        "bwd_s": f("bwd_s"),
        "lb_s": f("lb_s"),
        "merge_s": f("t_merge"),
        "n_scanned": f("n_scanned"),
        "fs_attempt": f("fs_attempt"),
        "fs_lp_extra": f("fs_lp_extra"),
        "fh_attempt": f("fh_attempt"),
        "fh_used": f("fh_used"),
        "fh_solves": f("fh_solves"),
    }
    return out


def main():
    if len(sys.argv) < 2:
        raise SystemExit("用法: _t_speed_report.py results/<dir> [...]")
    rows = []
    for a in sys.argv[1:]:
        d = Path(a)
        s = summarize(d)
        if s is None:
            print(f"{d}: 无训练日志")
            continue
        rows.append(s)
    keys = ["dir", "iters", "lb_1800", "lb_3600", "lb_final", "t_28500",
            "t_28800", "lb_strict", "active", "all_cuts", "n_lift_cuts",
            "n_lift_mip", "n_fb", "lift_s", "warm_attempt", "warm_used", "warm_ok",
            "fwd_s", "bwd_s", "merge_s", "n_scanned", "fs_attempt",
            "fs_lp_extra", "fh_attempt", "fh_used", "fh_solves"]
    print("\t".join(keys))
    for r in rows:
        vals = []
        for k in keys:
            v = r[k]
            if isinstance(v, float):
                vals.append("nan" if np.isnan(v) else f"{v:.4f}")
            else:
                vals.append(str(v))
        print("\t".join(vals))
    print("SPEED_REPORT_OK")


if __name__ == "__main__":
    main()
