# async_engine.py — iteration 级并行 SDDP 原型。
"""每个 worker 持有一条路径的完整 forward + backward；主进程维护全局割池，
并把新割作为增量广播给 worker。worker 只有在下一次领取 iteration 时才需要
接收增量割，因此路径之间是异步推进的，而不是 Python 旧引擎的 10 路径同轮批处理。

边界：
  · 支持 cut_selection = "none" / "lml1" / "julia"；
  · 支持后向 Strengthened Benders 割提升（cut_lift），触发由主进程决定；
  · 每个 iteration 仍是一个前向路径、后向枚举 n_backward_samples=0 的全部场景；
  · 下界在主进程重建 stage 0 LP，使用全局活跃割；
  · worker 持“缓存全部割 + 活跃割”的两层池，支持 Julia 式割的复活；
  · worker 的模型缓存与 code/subproblem.py 的 assemble 契约不变。
"""
from __future__ import annotations

import multiprocessing as mp
import traceback
import time
from pathlib import Path

import numpy as np

from .cut import Cut, pack, trivial_cut
from .cut_pool import CutPool
from .bandit import BanditDuality
from .multicut import build_groups, group_average, theta_specs


def _solve_forward(sub, cfg, start=None):
    """前向求解器由问题配置决定：Tier2 用 MIP，连续模型用 LP。"""
    if bool(getattr(cfg, "integer_enabled", False)):
        sub.solve_mip(start=start)
    else:
        sub.solve_lp()


def _scene_indices(cfg, round_id: int, n_scenes: int):
    k = int(getattr(cfg, "n_backward_samples", 0))
    if k <= 0 or k >= n_scenes:
        return list(range(n_scenes))
    rng = np.random.default_rng(int(cfg.seed) + int(round_id) * 100003)
    return sorted(rng.choice(n_scenes, size=k, replace=False).tolist())


def backward_scan_stages(T: int, round_id: int, wid: int, cfg):
    """返回 (本轮要扫描的阶段列表, 是否全扫)。

    full：全部阶段；block/block_backlog：按 (round_id, wid) 轮转取一段，
    再并入 root/tail 锚点；full_every 周期性强制全扫。
    """
    bs = getattr(cfg, "backward_scan", None) or cfg
    mode = str(getattr(bs, "mode", "full"))
    if mode == "full":
        return list(range(T, 0, -1)), True
    W = max(1, int(getattr(bs, "block_size", 0) or 0))
    n_blk = (T + W - 1) // W
    om = str(getattr(bs, "offset_mode", "worker_iter"))
    if om == "worker":
        off = int(wid)
    elif om == "worker_iter":
        off = int(round_id) - 1 + int(wid)
    else:
        off = int(round_id) - 1
    off %= n_blk
    lo = off * W + 1
    hi = min(T, lo + W - 1)
    stages = set(range(lo, hi + 1))
    root = int(getattr(bs, "anchor_root_stages", 0) or 0)
    if root:
        stages.update(range(1, min(T, root) + 1))
    tail = int(getattr(bs, "anchor_tail_stages", 0) or 0)
    if tail:
        stages.update(range(max(1, T - tail + 1), T + 1))
    for t in (getattr(bs, "anchor_stages", ()) or ()):
        if 1 <= int(t) <= T:
            stages.add(int(t))
    full_every = int(getattr(bs, "full_every", 0) or 0)
    if full_every > 0 and int(round_id) % full_every == 0:
        return list(range(T, 0, -1)), True
    return sorted(stages, reverse=True), False


def _worker_main(wid, prob, make_sub, cfg, T, initial_state, initial_cuts,
                 task_q, result_q, pool_version):
    cuts = [list(c) for c in initial_cuts]
    # 所有发现过的割都缓存；cuts[s] 只是当前进入 LP 的活跃割。
    all_cuts = [{getattr(c, "uid", None): c for c in cuts[s]}
                for s in range(T + 2)]
    active_uids = [{getattr(c, "uid", None) for c in cuts[s]}
                   for s in range(T + 2)]
    # cut_lift 与割池正交：这里只改变后向生成的割，不改变池的选择规则。
    lift_enabled = bool(getattr(cfg, "cut_lift_enabled", False))
    lcfg = getattr(cfg, "cut_lift", None)
    lift_scope = str(getattr(lcfg, "scope", "all"))
    lift_last_k = int(getattr(lcfg, "last_k", 0))
    lift_stages = frozenset(
        int(t) for t in (getattr(lcfg, "lift_stages", ()) or ()))
    lift_value = str(getattr(lcfg, "value", "exact"))
    lift_time = float(getattr(lcfg, "time_limit", 5.0))
    lift_rel = float(getattr(lcfg, "rel_gap", 0.0))
    lift_abs = float(getattr(lcfg, "abs_gap", 0.0))
    lift_margin = float(getattr(lcfg, "safety_margin", 1e-6))
    lift_release = bool(getattr(lcfg, "release_integrality", False))
    lift_warm = str(getattr(lcfg, "warm_start", "lp"))
    lift_warm_cache = bool(getattr(lcfg, "warm_cache", False))
    lift_cache_max = int(getattr(lcfg, "warm_cache_max", 512))
    lift_scene_count = int(getattr(lcfg, "scene_count", 0) or 0)
    lift_point_prob = float(getattr(lcfg, "point_prob", 1.0))
    if lift_point_prob < 1.0:
        lift_point_prob = max(0.0, lift_point_prob)
    fhcfg = getattr(cfg, "forward_heuristic", None)
    fh_on = bool(getattr(fhcfg, "enabled", False))
    fh_mode = str(getattr(fhcfg, "mode", "qperturb"))
    fh_prob = float(getattr(fhcfg, "prob", 0.0))
    fh_stats = {"attempt": 0, "used": 0, "fail": 0, "solves": 0}
    fh_rng = np.random.default_rng(int(cfg.seed) + wid * 7919)
    fcfg = getattr(cfg, "forward_start", None)
    fwd_mode = str(getattr(fcfg, "mode", "none"))
    fwd_min_iter = int(getattr(fcfg, "min_iter", 0) or 0)
    fwd_prob = float(getattr(fcfg, "prob", 1.0))
    fwd_prev = {}
    fwd_stats = {"attempt": 0, "used": 0, "lp_extra": 0}
    lift_cache = {}
    lift_cache_order = []
    lift_stats_warm = {"attempt": 0, "used": 0, "ok": 0,
                       "prev_stage": 0, "chain": 0}

    def _cache_lift(key, vals):
        if not lift_warm_cache or vals is None:
            return
        if key not in lift_cache:
            lift_cache_order.append(key)
        lift_cache[key] = vals
        while len(lift_cache_order) > max(1, lift_cache_max):
            old = lift_cache_order.pop(0)
            lift_cache.pop(old, None)
    # 一个模型对应一个「未来割阶段」s：求解第 t=s−1 期时使用 cuts[s]。
    # s=1 由虚拟阶段 0 使用；s=2..T+1 是普通真实阶段模型（base 同 t=1）。
    cut_models = {}
    # per-stage theta 布局：K[s] 是 cut stage s 的 theta 数/权重。
    groups = build_groups(prob, cfg)
    K_spec, W_spec = theta_specs(cfg, T, len(prob.pool), groups)
    # 部分后向扫描：未扫描阶段的最新试探点，留给以后轮次。
    backlog = [[] for _ in range(T + 1)]

    def cut_model(s: int):
        nonlocal cut_models
        sub = cut_models.get(s)
        if sub is not None:
            return sub
        if s == 1:
            sub = make_sub(0, prob, cfg)
        else:
            sub = make_sub(1, prob, cfg)
        sub.set_cuts(cuts[s], key=("init", s),
                     active_k=K_spec[s], weights=W_spec[s])
        cut_models[s] = sub
        return sub

    def add_cut(s: int, c):
        all_cuts[s][c.uid] = c
        if c.uid not in active_uids[s]:
            cuts[s].append(c)
            active_uids[s].add(c.uid)
        sub = cut_models.get(s)
        if sub is not None:
            sub.append_cuts([c])

    def deactivate(s: int, uids):
        if not uids:
            return
        ids = set(uids)
        cuts[s] = [c for c in cuts[s] if c.uid not in ids]
        active_uids[s].difference_update(ids)
        sub = cut_models.get(s)
        if sub is not None:
            sub.remove_cuts(uids)

    def activate(s: int, uids):
        for uid in uids:
            if uid in active_uids[s]:
                continue
            c = all_cuts[s].get(uid)
            if c is None:
                raise KeyError(f"worker {wid}: activate unknown cut {uid} at stage {s}")
            cuts[s].append(c)
            active_uids[s].add(uid)
            sub = cut_models.get(s)
            if sub is not None:
                sub.append_cuts([c])

    local_version = 0
    sync_calls = 0
    sync_skipped = 0
    sync_wait_s = 0.0

    def apply_ack(ack):
        nonlocal local_version
        _, new_cuts, activate_uids, deactivate_uids = ack[:4]
        if len(ack) > 4:
            local_version = int(ack[4])
        for s, gone in enumerate(deactivate_uids):
            deactivate(s, gone)
        for s, ds in enumerate(new_cuts):
            for c in ds:
                all_cuts[s][c.uid] = c
        for s, uids in enumerate(activate_uids):
            activate(s, uids)

    def sync_block(round_id: int, new_cuts, *, force: bool = False):
        """阶段块边界：把本块新割交给主进程，并取回最新全局割增量。

        force=False 时，如果全局版本没变且没有新割，就跳过这次往返。
        """
        nonlocal sync_calls, sync_skipped, sync_wait_s
        if (not force and not any(new_cuts)
                and int(pool_version.value) == local_version):
            sync_skipped += 1
            return
        sync_calls += 1
        t0 = time.perf_counter()
        result_q.put(("sync", wid, int(round_id), new_cuts))
        ack = task_q.get()
        sync_wait_s += time.perf_counter() - t0
        if ack is None:
            raise RuntimeError("worker received shutdown while waiting for block ack")
        if ack[0] != "ack":
            raise RuntimeError(f"worker expected ack, got {ack[0]!r}")
        apply_ack(ack)

    default_block_size = int(getattr(cfg, "stage_block_size", 0) or 0)

    while True:
        cmd = task_q.get()
        if cmd is None:
            break
        # 每任务快照：结果里只发增量，主进程直接累加，避免累计值被重复求和。
        sync_calls_0 = sync_calls
        sync_skipped_0 = sync_skipped
        sync_wait_0 = sync_wait_s
        lift_warm_0 = dict(lift_stats_warm)
        fwd_stats_0 = dict(fwd_stats)
        fh_stats_0 = dict(fh_stats)
        block_size = default_block_size
        task_version = None
        if cmd[0] == "iter":
            _, round_id, scene_paths, deltas, deletions = cmd[:5]
            lift_this = bool(cmd[5]) if len(cmd) > 5 else False
            if len(cmd) > 6:
                block_size = int(cmd[6])
            if len(cmd) > 7:
                task_version = int(cmd[7])
            for s, gone in enumerate(deletions):
                deactivate(s, gone)
            for s, ds in enumerate(deltas):
                for c in ds:
                    add_cut(s, c)
        elif cmd[0] == "iterj":
            (_, round_id, scene_paths, new_cuts, activate_uids,
             deactivate_uids) = cmd[:6]
            lift_this = bool(cmd[6]) if len(cmd) > 6 else False
            if len(cmd) > 7:
                block_size = int(cmd[7])
            if len(cmd) > 8:
                task_version = int(cmd[8])
            for s, gone in enumerate(deactivate_uids):
                deactivate(s, gone)
            for s, ds in enumerate(new_cuts):
                for c in ds:
                    all_cuts[s][c.uid] = c
            for s, uids in enumerate(activate_uids):
                activate(s, uids)
        else:
            continue
        if task_version is not None:
            local_version = task_version
        lift_this = bool(lift_this and lift_enabled)
        try:
            x0 = np.asarray(initial_state, dtype=float).copy()
            K = len(scene_paths)
            # trial[t][k] = 第 t 期入库状态（第 k 条路径）
            trial = [[None] * K for _ in range(T + 1)]
            totals = np.zeros(K)
            n_solves = 0

            # forward：同一切割快照下顺序走 K 条路径
            t_fwd0 = time.perf_counter()
            for k, scene_path in enumerate(scene_paths):
                x = x0.copy()
                for t in range(0, T + 1):
                    if block_size and t > 1 and (t - 1) % block_size == 0:
                        sync_block(round_id, [[] for _ in range(T + 2)])
                    # 求解第 t 期用 cuts[t+1] 作为未来成本
                    sub = cut_model(t + 1)
                    if t == 0:
                        sub.set_state(x)
                    else:
                        trial[t][k] = x.copy()
                        scene = prob.pool[int(scene_path[t - 1])]
                        sub.set_point(x, scene)
                        if (fh_on and fh_rng.random() < fh_prob
                                and fh_mode in ("qperturb", "sa")):
                            fh_stats["attempt"] += 1
                            if fh_mode == "qperturb":
                                try:
                                    qr = sub.qperturb_step(
                                        x, scene, rng=fh_rng)
                                except Exception:
                                    fh_stats["fail"] += 1
                                else:
                                    n_solves += int(qr.n_solves)
                                    fh_stats["solves"] += int(qr.n_solves)
                                    if qr.failed:
                                        fh_stats["fail"] += 1
                                    elif qr.perturbed:
                                        fh_stats["used"] += 1
                                    x = qr.x_out
                                    totals[k] += float(qr.stage_cost)
                                    continue
                            else:
                                h = sub.heuristic_step(
                                    x, scene, stage_t=t, rng=fh_rng)
                                if h is None:
                                    fh_stats["fail"] += 1
                                else:
                                    fh_stats["used"] += 1
                                    x = h.x_out
                                    totals[k] += float(h.stage_cost)
                                    continue
                    start = None
                    if fwd_mode != "none" and int(round_id) >= fwd_min_iter:
                        pt = ((wid * 7919 + int(round_id) * 104729
                               + t * 31 + k) % 1000) / 1000.0
                        if fwd_prob >= 1.0 or pt < fwd_prob:
                            fwd_stats["attempt"] += 1
                            if fwd_mode == "lp_round":
                                sub.solve_lp()
                                n_solves += 1
                                fwd_stats["lp_extra"] += 1
                                start = sub.rounded_solution_values()
                            else:  # prev / sa / sa_prev / zero 暂退化为 prev
                                start = fwd_prev.get(t)
                            if start is not None:
                                fwd_stats["used"] += 1
                    _solve_forward(sub, cfg, start=start)
                    n_solves += 1
                    if fwd_mode != "none":
                        fwd_prev[t] = sub.solution_values()
                    x = sub.out_state_vector()
                    if t >= 1:
                        totals[k] += float(sub.stage_cost())

            fwd_s = time.perf_counter() - t_fwd0
            # backward：每个阶段对试探状态各枚举场景，生成割
            t_bwd0 = time.perf_counter()
            new_cuts = [[] for _ in range(T + 2)]
            lift_stats = {"n_cuts": 0, "n_mip": 0, "n_fb": 0,
                          "gain_sum": 0.0, "time_s": 0.0}
            inds = _scene_indices(cfg, round_id, len(prob.pool))
            scan_stages, scan_full = backward_scan_stages(
                T, round_id, wid, cfg)
            scan_set = set(scan_stages)
            bs_cfg = getattr(cfg, "backward_scan", None)
            bs_mode = str(getattr(bs_cfg, "mode", "full"))
            bs_pps = int(getattr(bs_cfg, "points_per_stage", 0) or 0)
            bs_cap = int(getattr(bs_cfg, "backlog_cap", 0) or 0)
            if bs_mode == "block_backlog" and not scan_full:
                for tt in range(1, T + 1):
                    if tt in scan_set:
                        continue
                    for kk in range(K):
                        if trial[tt][kk] is not None:
                            backlog[tt].append(
                                np.asarray(trial[tt][kk], dtype=float).copy())
                    if bs_cap > 0 and len(backlog[tt]) > bs_cap:
                        backlog[tt] = backlog[tt][-bs_cap:]
            bwd_stage_s = {}
            for t in scan_stages:
                t_stage0 = time.perf_counter()
                sub = cut_model(t + 1)
                stage_lift = bool(lift_this and (
                    lift_scope == "all"
                    or (lift_scope == "last" and t == T)
                    or (lift_scope == "tail" and t > T - lift_last_k)
                    or (lift_scope == "selected" and t in lift_stages)))
                stage_cuts = []
                if scan_full:
                    points = [trial[t][k] for k in range(K)]
                else:
                    points = [None] * max(0, len(backlog[t]))
                    if backlog[t]:
                        points = list(backlog[t])
                        backlog[t] = []
                    points.extend(trial[t][k] for k in range(K))
                    points = [p for p in points if p is not None]
                    if bs_pps > 0:
                        points = points[-bs_pps:]
                for k, pt in enumerate(points):
                    xb = np.asarray(pt, dtype=float)
                    sub.set_state(xb)
                    grads = np.empty((len(inds), prob.state_dim))
                    objs = np.empty(len(inds))
                    lift_vals = np.empty(len(inds)) if stage_lift else None
                    # 点/场景级别的 lift 开关（成本控制）。
                    pt = ((wid * 7919 + int(round_id) * 104729
                           + t * 31 + k) % 1000) / 1000.0
                    point_on = bool(stage_lift and (
                        lift_point_prob >= 1.0 or pt < lift_point_prob))
                    lift_n = (len(inds) if lift_scene_count <= 0
                              else min(lift_scene_count, len(inds)))
                    for j, si in enumerate(inds):
                        sub.set_scene(prob.pool[si])
                        sub.solve_lp()
                        n_solves += 1
                        beta_j = np.asarray(sub.gradient("dj"), dtype=float)
                        grads[j] = beta_j
                        lp_obj = float(sub.obj)
                        objs[j] = lp_obj
                        do_lift = bool(stage_lift and point_on and j < lift_n)
                        if do_lift:
                            warm_vals = None
                            warm_src = lift_warm
                            if lift_warm == "prev":
                                warm_vals = lift_cache.get((t, si))
                            elif lift_warm == "prev_stage":
                                warm_vals = lift_cache.get((t + 1, si))
                            elif lift_warm == "chain":
                                warm_vals = (lift_cache.get((t, inds[j - 1]))
                                             if j > 0 else None)
                                lift_stats_warm["chain"] += 1
                            elif lift_warm == "auto":
                                warm_vals = (lift_cache.get((t, si))
                                             or lift_cache.get((t + 1, si)))
                            elif lift_warm == "rounded_lp":
                                warm_vals = None
                                warm_src = "rounded_lp"
                            elif lift_warm == "fixed_mip":
                                sub.solve_mip()
                                n_solves += 1
                                warm_vals = sub.solution_values()
                                warm_src = "fixed_mip"
                            lift_stats_warm["attempt"] += 1
                            if warm_vals is not None:
                                lift_stats_warm["used"] += 1
                            nu = sub.solve_lift(
                                beta_j, time_limit=lift_time,
                                rel_gap=lift_rel, abs_gap=lift_abs,
                                safety_margin=lift_margin, value=lift_value,
                                warm_values=warm_vals, warm_source=warm_src,
                                release_integrality=lift_release)
                            linfo = sub.last_lift_info
                            if linfo is not None:
                                lift_stats["time_s"] += float(
                                    linfo.get("elapsed", 0.0) or 0.0)
                                if linfo.get("start_ok"):
                                    lift_stats_warm["ok"] += 1
                            if nu is None:
                                nu = lp_obj - float(beta_j @ xb)
                                lift_stats["n_fb"] += 1
                            else:
                                _cache_lift((t, si), sub.last_lift_values())
                            lift_vals[j] = nu
                        elif stage_lift:
                            lift_vals[j] = lp_obj - float(beta_j @ xb)
                    K_gen = int(K_spec[t])
                    if K_gen > 1:
                        if stage_lift:
                            raise RuntimeError(
                                "multicut stage cannot use cut_lift")
                        if groups is None or groups.n_groups != K_gen:
                            raise RuntimeError(
                                f"stage {t}: 分组数与 K={K_gen} 不一致")
                        if len(inds) != len(prob.pool):
                            raise RuntimeError(
                                f"stage {t}: 多割必须枚举全部场景，"
                                f"实际 {len(inds)}/{len(prob.pool)}")
                        # 固定分组多割：组内场景斜率/目标值平均成一条割。
                        sg = groups.scene_group[np.asarray(inds, dtype=int)]
                        beta_g, obj_g, counts = group_average(
                            grads, objs, sg, K_gen)
                        want = groups.weights * len(prob.pool)
                        if np.any(np.abs(counts - want) > 1e-9):
                            raise RuntimeError(
                                f"stage {t}: 组内场景数与固定权重不一致 "
                                f"{counts.tolist()} vs {want.tolist()}")
                        for g in range(K_gen):
                            bg = beta_g[g]
                            og = float(obj_g[g])
                            c = Cut(float(og) - float(bg @ xb), bg, xb, t, og,
                                    int(round_id), False, int(g))
                            c.uid = ("w", wid, int(round_id), t, k, int(g))
                            stage_cuts.append(c)
                        # 额外保留全场景平均割，确保多割 LB 至少包含单割历史强度。
                        beta_a = grads.mean(axis=0)
                        obj_a = float(objs.mean())
                        ca = Cut(float(obj_a) - float(beta_a @ xb), beta_a,
                                 xb, t, obj_a, int(round_id), False, -1)
                        ca.uid = ("w", wid, int(round_id), t, k, -1)
                        stage_cuts.append(ca)
                    else:
                        beta = grads.mean(axis=0)
                        obj_lp = float(objs.mean())
                        lift_used = False
                        if stage_lift:
                            obj_lift = float(np.mean(lift_vals + grads @ xb))
                            obj = max(obj_lift, obj_lp)
                            lift_used = bool(obj_lift > obj_lp + 1e-12)
                            lift_stats["n_cuts"] += 1
                            lift_stats["n_mip"] += int(
                                max(0, min(lift_n, len(inds)))
                                if point_on else 0)
                            lift_stats["gain_sum"] += obj - obj_lp
                        else:
                            obj = obj_lp
                        c = Cut(float(obj) - float(beta @ xb), beta, xb,
                                t, obj, int(round_id))
                        c.uid = ("w", wid, int(round_id), t, k)
                        c.lifted = lift_used
                        stage_cuts.append(c)
                # 割阶段 t 的模型 v=t 只服务第 t−1 期；当前后向正在用 t+1。
                for c in stage_cuts:
                    add_cut(t, c)
                new_cuts[t].extend(stage_cuts)
                if (block_size and t > 1
                        and (T - t + 1) % block_size == 0):
                    sync_block(round_id, new_cuts, force=True)
                    new_cuts = [[] for _ in range(T + 2)]
                bwd_stage_s[int(t)] = time.perf_counter() - t_stage0
            bwd_s = time.perf_counter() - t_bwd0
            for kk, vv in lift_stats_warm.items():
                lift_stats[f"warm_{kk}"] = int(vv - lift_warm_0.get(kk, 0))
            result_q.put(("ok", wid, int(round_id), float(totals.mean()),
                          n_solves, new_cuts, lift_stats,
                          {"calls": sync_calls - sync_calls_0,
                           "skipped": sync_skipped - sync_skipped_0,
                           "wait_s": sync_wait_s - sync_wait_0},
                          {"fwd_s": fwd_s, "bwd_s": bwd_s,
                           "bwd_stage": bwd_stage_s,
                           "n_scanned": len(scan_stages),
                           "scan_full": bool(scan_full),
                           "backlog": sum(len(b) for b in backlog),
                           **{f"fs_{kk}": int(vv - fwd_stats_0.get(kk, 0))
                              for kk, vv in fwd_stats.items()},
                           **{f"fh_{kk}": int(vv - fh_stats_0.get(kk, 0))
                              for kk, vv in fh_stats.items()}}))
        except Exception:
            result_q.put(("err", wid, int(round_id), traceback.format_exc()))


class AsyncIterationEngine:
    """Iteration-level asynchronous SDDP prototype."""

    def __init__(self, prob, make_sub, cfg, *, results_dir=None, log=print,
                 n_workers: int | None = None, paths_per_task: int = 1):
        self.cut_selection = str(getattr(cfg, "cut_selection", "none"))
        if self.cut_selection not in ("none", "lml1", "julia"):
            raise ValueError(f"cut_selection 只能是 none/lml1/julia："
                             f"{self.cut_selection!r}")
        self.prob = prob
        self.make_sub = make_sub
        self.cfg = cfg
        self.T = int(prob.T)
        self.state_dim = int(prob.state_dim)
        self.initial_state = np.round(
            np.asarray(prob.initial_state(), dtype=float).ravel(), 6)
        self.n_workers = int(n_workers or cfg.n_processes)
        if self.n_workers < 1:
            raise ValueError("n_workers 必须 ≥ 1")
        self.paths_per_task = int(paths_per_task)
        if self.paths_per_task < 1:
            raise ValueError("paths_per_task 必须 ≥ 1")
        self.results_dir = None if results_dir is None else Path(results_dir)
        self.log = log if log is not None else (lambda *a, **k: None)
        self.rng = np.random.default_rng(int(cfg.seed))
        self.n_scenes = len(prob.pool)
        mc = getattr(self.cfg, "multicut", None)
        self.groups = build_groups(self.prob, self.cfg)
        self.multi_active = bool(
            self.groups is not None and self.groups.n_groups > 1
            and mc is not None and getattr(mc, "enabled", False))
        self.multi_stages = (frozenset(int(t) for t in mc.stages)
                             if self.multi_active else frozenset())
        self.K_spec, self.W_spec = theta_specs(
            cfg, self.T, self.n_scenes, self.groups)
        self.cuts = [[] for _ in range(self.T + 2)]
        for t in range(1, self.T + 1):
            if self.multi_active and t in self.multi_stages:
                for g in range(self.groups.n_groups):
                    c = trivial_cut(t, self.initial_state, self.state_dim,
                                    group=g)
                    c.uid = ("init", t, "g", g)
                    self.cuts[t].append(c)
                c = trivial_cut(t, self.initial_state, self.state_dim,
                                group=-1)
                c.uid = ("init", t, "agg")
                self.cuts[t].append(c)
            else:
                c = trivial_cut(t, self.initial_state, self.state_dim)
                c.uid = ("init", t, 0)
                self.cuts[t].append(c)
        self.cut_pool = None
        self.cut_deletion_minimum = int(getattr(cfg, "cut_deletion_minimum", 1))
        self.cut_cap_cfg = getattr(cfg, "cut_cap", None)
        self.backward_scan_cfg = getattr(cfg, "backward_scan", None)
        self.forward_start_cfg = getattr(cfg, "forward_start", None)
        self.forward_heuristic_cfg = getattr(cfg, "forward_heuristic", None)
        self.n_cap_evicted = 0
        if self.cut_selection == "julia":
            cap = self.cut_cap_cfg
            per_k = (int(getattr(mc, "per_group_k", 50))
                     if mc is not None else 50)
            n_groups = (self.groups.n_groups
                        if self.groups is not None else 0)
            self.cut_pool = CutPool(
                self.T + 1, self.cut_deletion_minimum,
                active_cap=int(getattr(cap, "per_stage", 0) or 0)
                if getattr(cap, "enabled", False) else 0,
                cap_policy=str(getattr(cap, "policy", "nd_oldest")),
                cap_min_keep=int(getattr(cap, "min_keep", 1)),
                cap_batch=int(getattr(cap, "batch", 10)),
                multi_stages=self.multi_stages,
                per_group_k=per_k, n_groups=n_groups)
            for t in range(1, self.T + 1):
                self.cut_pool.seed(t, self.cuts[t])
                self.cuts[t] = self.cut_pool.active(t)
        # cut_lift 与割池、调度解耦：主进程只决定“本轮是否 lift”，
        # scope/value/time_limit 等由 worker 在生成割时执行。
        self.cut_lift_cfg = getattr(cfg, "cut_lift", None)
        self.cut_lift_enabled = bool(getattr(cfg, "cut_lift_enabled", False))
        self._cl_scope = str(getattr(self.cut_lift_cfg, "scope", "all"))
        self._cl_last_k = int(getattr(self.cut_lift_cfg, "last_k", 0))
        self._cl_stages = frozenset(
            int(t) for t in (getattr(self.cut_lift_cfg, "lift_stages", ()) or ()))
        self._cl_mode = str(getattr(self.cut_lift_cfg, "mode", "always"))
        self._cl_threshold = float(
            getattr(self.cut_lift_cfg, "lb_gain_threshold", 20.0))
        self._cl_min_round = int(getattr(self.cut_lift_cfg, "min_round", 50))
        self.bandit_enabled = bool(getattr(cfg, "bandit_duality", False))
        if self.bandit_enabled and not self.cut_lift_enabled:
            raise ValueError(
                "bandit_duality=true 需要 [cut_lift].enabled=true")
        self.bandit = (BanditDuality(
            seed=int(cfg.seed),
            atol=float(getattr(cfg, "bandit_atol", 1e-6)))
            if self.bandit_enabled else None)
        self._iter_arm = {}
        self._bandit_log = []
        self.n_lift_cuts = 0
        self.n_lift_mip = 0
        self.n_lift_fallback = 0
        self.n_lift_warm_attempt = 0
        self.n_lift_warm_used = 0
        self.n_lift_warm_ok = 0
        self.n_lift_time_s = 0.0
        self.n_block_syncs = 0
        self._stage_block_static = int(getattr(
            cfg, "stage_block_size", 0) or 0)
        self._stage_block_adaptive = bool(getattr(
            cfg, "stage_block_adaptive", False))
        self._stage_block_sizes = tuple(int(x) for x in (
            getattr(cfg, "stage_block_sizes", ()) or ()))
        self._stage_block_switch_s = tuple(float(x) for x in (
            getattr(cfg, "stage_block_switch_s", ()) or ()))
        self._t0 = None
        self._block_hist = {}
        self._iter_block = {}
        self._lift_rounds = []
        self._lift_gains = []
        self._last_lb = None
        self._prev_lb_delta = None
        self.n_solves = 0
        self.bwd_multi_s = 0.0
        self.bwd_single_s = 0.0
        self.stage_bwd_s = {}
        self.n_iterations = 0
        self.last_iter = 0
        self.lb_best = 0.0
        self.lb_strict_best = 0.0
        self.lb_strict_last = None
        self._lb_strict_sub = None
        self._lb_strict_key = None
        self.on_iter = None
        # LML1 的全局历史；只在主进程维护。
        self.cut_select_eps = float(getattr(cfg, "cut_select_eps", 1e-6))
        self.cut_select_keep_rounds = int(
            getattr(cfg, "cut_select_keep_rounds", 0))
        self._pts = [[] for _ in range(self.T + 2)]
        self._mx = [[] for _ in range(self.T + 2)]
        self._rc = [[] for _ in range(self.T + 2)]
        self.n_cut_dropped = 0
        self._ctx = mp.get_context("spawn")
        self._task_q = []
        self._result_q = self._ctx.Queue()
        self._pool_version = self._ctx.Value("q", 0)
        self.n_sync_wait_s = 0.0
        self.n_sync_skipped = 0
        self._proc = []
        # 每个 worker 已持有的割 uid。不能用「全局前缀长度」，因为不同 worker 的
        # 完成顺序会让全局列表的追加顺序与本 worker 的本地顺序不同。
        self._view_uids = []
        # julia 模式额外区分“已缓存”和“当前活跃”，前者需要保留以支持复活。
        # 活跃状态必须按阶段分开：每个 worker 的每个阶段各一个集合。
        self._view_all = []
        self._view_active = []
        self._lb_sub = None
        self._lb_key = None
        self._closed = False

    def _start_workers(self):
        initial = [list(c) for c in self.cuts]
        for wid in range(self.n_workers):
            q = self._ctx.Queue()
            p = self._ctx.Process(
                target=_worker_main,
                args=(wid, self.prob, self.make_sub, self.cfg, self.T,
                      self.initial_state, initial, q, self._result_q,
                      self._pool_version),
                daemon=True)
            p.start()
            self._task_q.append(q)
            self._proc.append(p)
            self._view_uids.append({c.uid for lst in initial for c in lst})
            self._view_all.append({c.uid for lst in initial for c in lst})
            self._view_active.append([{c.uid for c in lst} for lst in initial])

    def _block_size_now(self) -> int:
        if not self._stage_block_adaptive:
            return self._stage_block_static
        elapsed = 0.0 if self._t0 is None else time.time() - self._t0
        for i, sw in enumerate(self._stage_block_switch_s):
            if elapsed < sw:
                return int(self._stage_block_sizes[i])
        return int(self._stage_block_sizes[-1])

    def _lift_now(self, k: int) -> bool:
        """本轮是否做增强割。

        always 直接开；stagnation 用“最近一个已完成 iteration 的 LB 增量”判断；
        lp_then_lift 先纯 LP 一段时间/轮数，之后固定开；cycle 交替。
        异步环境下没有唯一的“上一轮”，这是刻意采用的全局近似口径。
        """
        if not self.cut_lift_enabled:
            return False
        every = max(1, int(getattr(self.cut_lift_cfg, "every", 1) or 1))
        if int(k) % every != 0:
            return False
        sched = str(getattr(self.cut_lift_cfg, "schedule",
                            self._cl_mode) or self._cl_mode)
        if sched == "always":
            return True
        if sched == "stagnation":
            return (self._prev_lb_delta is not None
                    and int(k) >= self._cl_min_round
                    and self._prev_lb_delta < self._cl_threshold)
        elapsed = 0.0 if self._t0 is None else time.time() - self._t0
        if sched == "lp_then_lift":
            warm_s = float(getattr(self.cut_lift_cfg, "lp_warmup_s", 0.0))
            warm_it = int(getattr(self.cut_lift_cfg,
                                  "lp_warmup_iters", 0) or 0)
            if warm_s > 0 and elapsed < warm_s:
                return False
            if warm_it > 0 and int(k) <= warm_it:
                return False
            return True
        if sched == "cycle":
            lp_s = max(1e-9, float(getattr(self.cut_lift_cfg,
                                            "cycle_lp_s", 1.0)))
            lift_s = max(1e-9, float(getattr(self.cut_lift_cfg,
                                             "cycle_lift_s", 1.0)))
            return (elapsed % (lp_s + lift_s)) >= lp_s
        return False

    def _arm_now(self, k: int) -> str:
        """Bandit 开启时由控制器选臂；关闭时沿用 cut_lift 规则。"""
        if self.bandit_enabled:
            return self.bandit.current_arm
        return "strengthened" if self._lift_now(k) else "continuous"

    def _plain_delta(self, wid: int):
        """worker 尚未持有的割，以及主进程已经删掉的割。"""
        seen = self._view_uids[wid]
        deltas = []
        deletions = []
        for t in range(self.T + 2):
            gids = {c.uid for c in self.cuts[t]}
            new = [c for c in self.cuts[t] if c.uid not in seen]
            gone = [uid for uid in seen if uid not in gids]
            for c in new:
                seen.add(c.uid)
            for uid in gone:
                seen.discard(uid)
            deltas.append(new)
            deletions.append(gone)
        return deltas, deletions

    def _julia_delta(self, wid: int):
        """同步“全部割缓存”和“当前活跃割”两类增量。"""
        seen_all = self._view_all[wid]
        new_cuts, activate, deactivate = [], [], []
        for t in range(self.T + 2):
            active_now = ([] if t == 0 or t > self.T
                          else self.cut_pool.active(t))
            active_ids = {c.uid for c in active_now}
            # 活跃状态按阶段分开记录；否则跨阶段 UID 会被写进删除列表，
            # worker 按阶段应用时全部命中不了，活跃割永远删不掉。
            seen_active = self._view_active[wid][t]
            # 只把“新且当前活跃”的割发给 worker；缓存中的非活跃割等复活时再发。
            new = []
            for c in active_now:
                if c.uid not in seen_all:
                    new.append(c)
                    seen_all.add(c.uid)
            act = [c for c in active_now if c.uid not in seen_active]
            deact = [uid for uid in seen_active if uid not in active_ids]
            for c in act:
                seen_active.add(c.uid)
            for uid in deact:
                seen_active.discard(uid)
            new_cuts.append(new)
            activate.append([c.uid for c in act])
            deactivate.append(deact)
        return new_cuts, activate, deactivate

    def _send_ack(self, wid: int):
        """只同步割，不派新 iteration；用于阶段块边界。"""
        if self.cut_pool is not None:
            new, activate, deactivate = self._julia_delta(wid)
        else:
            new, deactivate = self._plain_delta(wid)
            activate = [[] for _ in range(self.T + 2)]
        self._task_q[wid].put(
            ("ack", new, activate, deactivate, int(self._pool_version.value)))

    def _dispatch(self, wid: int, k: int):
        if self.cut_pool is not None:
            return self._dispatch_julia(wid, k)
        deltas, deletions = self._plain_delta(wid)
        scene_paths = [self.rng.integers(0, self.n_scenes,
                                        size=self.T).tolist()
                       for _ in range(self.paths_per_task)]
        blk = self._block_size_now()
        self._iter_block[int(k)] = blk
        arm = self._arm_now(k)
        self._iter_arm[int(k)] = arm
        self._task_q[wid].put(
            ("iter", k, scene_paths, deltas, deletions,
             arm == "strengthened", blk, int(self._pool_version.value)))

    def _dispatch_julia(self, wid: int, k: int):
        new_cuts, activate, deactivate = self._julia_delta(wid)
        scene_paths = [self.rng.integers(0, self.n_scenes,
                                        size=self.T).tolist()
                       for _ in range(self.paths_per_task)]
        blk = self._block_size_now()
        self._iter_block[int(k)] = blk
        arm = self._arm_now(k)
        self._iter_arm[int(k)] = arm
        self._task_q[wid].put(
            ("iterj", k, scene_paths, new_cuts, activate, deactivate,
             arm == "strengthened", blk, int(self._pool_version.value)))

    def _merge(self, wid: int, new_cuts):
        if self.cut_pool is not None:
            self._merge_julia(wid, new_cuts)
        else:
            # worker 已经把它自己生成的新割放进本地池；先记录 uid，再交给 LML1。
            seen = self._view_uids[wid]
            for t in range(self.T + 2):
                if new_cuts[t]:
                    self.cuts[t].extend(new_cuts[t])
                    for c in new_cuts[t]:
                        seen.add(c.uid)
                    if self.cut_selection == "lml1":
                        self._lml1_update(
                            t, [np.asarray(c.state, dtype=float)
                                for c in new_cuts[t]], new_cuts[t])
        if any(new_cuts[t] for t in range(self.T + 2)):
            self._pool_version.value += 1

    def _merge_julia(self, wid: int, new_cuts):
        # 源 worker 自己把新割加入了本地活跃池；主进程随后按 Julia 规则筛选。
        seen_all = self._view_all[wid]
        for t in range(self.T + 2):
            seen_active = self._view_active[wid][t]
            for c in new_cuts[t]:
                seen_all.add(c.uid)
                seen_active.add(c.uid)   # worker 生成时立即加入活跃池
            if t == 0 or t > self.T:
                continue
            for c in new_cuts[t]:
                _, deactivated = self.cut_pool.add(t, c)
                self.n_cut_dropped += len(deactivated)
            self.cuts[t] = self.cut_pool.active(t)

    def restore_cut_pool(self) -> int:
        """resume 后把已加载的活跃割装入 Julia 式缓存池。"""
        if self.cut_pool is None:
            return 0
        mc = getattr(self.cfg, "multicut", None)
        per_k = int(getattr(mc, "per_group_k", 50)) if mc is not None else 50
        n_groups = self.groups.n_groups if self.groups is not None else 0
        self.cut_pool = CutPool(
            self.T + 1, self.cut_deletion_minimum,
            multi_stages=self.multi_stages, per_group_k=per_k,
            n_groups=n_groups)
        n = 0
        for t in range(1, self.T + 1):
            self.cut_pool.seed(t, self.cuts[t])
            self.cuts[t] = self.cut_pool.active(t)
            n += len(self.cuts[t])
        return n

    def restore_bandit(self, meta: dict | None) -> None:
        """续训时恢复 Bandit 的奖励/当前臂状态。"""
        if not self.bandit_enabled or not meta:
            return
        b = meta.get("bandit_duality")
        if isinstance(b, dict) and b.get("arms"):
            self.bandit = BanditDuality.from_meta(
                b, seed=int(self.cfg.seed))

    def seed_initial_cuts(self, cuts_by_stage) -> int:
        """从割文件建立起始割池；必须在 train() 前调用。

        cuts.json 保存的是 all_cuts，无法恢复原 active 标记，因此载入的割全部
        视为活跃。用于“同一割池、不同 lift 阶段”的受控单轮对比。
        """
        if self._proc:
            raise RuntimeError("seed_initial_cuts 必须在 start_workers 之前调用")
        self.cuts = [[] for _ in range(self.T + 2)]
        for t in range(1, self.T + 1):
            self.cuts[t] = list(cuts_by_stage[t])
        self.cut_pool = None
        if self.cut_selection == "julia":
            mc = getattr(self.cfg, "multicut", None)
            per_k = (int(getattr(mc, "per_group_k", 50))
                     if mc is not None else 50)
            n_groups = (self.groups.n_groups
                        if self.groups is not None else 0)
            self.cut_pool = CutPool(
                self.T + 1, self.cut_deletion_minimum,
                multi_stages=self.multi_stages, per_group_k=per_k,
                n_groups=n_groups)
            for t in range(1, self.T + 1):
                self.cut_pool.seed(t, self.cuts[t])
                self.cuts[t] = self.cut_pool.active(t)
        self._lb_sub = None
        self.lb_best = 0.0
        return sum(len(c) for c in self.cuts[1:self.T + 1])

    def _lml1_update(self, t: int, new_points, new_cuts) -> None:
        """与 utils/engine.py 的 LML1 同一数学逻辑（不在这里改写算法）。

        主进程是全局割池的唯一权威；worker 本地可能暂时保留已被删除的旧割，
        这些旧割仍然合法，只是近似更松。下一次 dispatch 会把删除 uid 发给
        持有它的 worker。
        """
        pts, mx, rc = self._pts[t], self._mx[t], self._rc[t]
        n_old = len(pts)
        for x, c in zip(new_points, new_cuts):
            px = np.asarray(x, dtype=float).ravel()
            pts.append(px)
            mx.append(float(c.alpha + c.beta @ px))
            rc.append(c)
        if n_old == 0 and len(pts) == 0:
            return
        M = np.asarray(mx, dtype=float).copy()
        X = np.vstack(pts)
        tol = self.cut_select_eps * np.maximum(1.0, np.abs(M))
        for c in new_cuts:
            vals = X @ c.beta + c.alpha
            better = vals > M + tol
            if better.any():
                idx = np.nonzero(better)[0]
                M[idx] = vals[idx]
                tol[idx] = self.cut_select_eps * np.maximum(
                    1.0, np.abs(vals[idx]))
                for i in idx:
                    rc[i] = c
        mx[:] = M.tolist()
        if self.cut_select_keep_rounds > 0:
            keep_n = self.cut_select_keep_rounds * max(1, self.paths_per_task)
            if len(pts) > keep_n:
                del pts[:-keep_n], mx[:-keep_n], rc[:-keep_n]
        alive = {id(c) for c in rc}
        before = len(self.cuts[t])
        self.cuts[t] = [c for c in self.cuts[t]
                        if c.it == 0 or id(c) in alive]
        self.n_cut_dropped += before - len(self.cuts[t])

    def _lower_bound(self) -> float:
        if self._lb_sub is None:
            self._lb_sub = self.make_sub(0, self.prob, self.cfg)
        key = (int(self.n_iterations), "lb")
        self._lb_sub.set_cuts(self.cuts[1], key=key,
                              active_k=self.K_spec[1],
                              weights=self.W_spec[1])
        self._lb_sub.set_state(self.initial_state)
        self._lb_sub.solve_lp()
        self.n_solves += 1
        lb = float(self._lb_sub.obj)
        self.lb_best = max(self.lb_best, lb)

        # strict LB：只用非 lifted 割。lifted 割在分数状态可能高估，
        # 这个值才是可写进论文的严格下界。无 lifted 割时直接复用 lb。
        stage1 = self.cuts[1]
        n_lifted = sum(1 for c in stage1 if getattr(c, "lifted", False))
        if n_lifted:
            strict_cuts = [c for c in stage1
                           if not getattr(c, "lifted", False)]
            if self._lb_strict_sub is None:
                self._lb_strict_sub = self.make_sub(0, self.prob, self.cfg)
            skey = (int(self.n_iterations), "lb_strict")
            self._lb_strict_sub.set_cuts(
                strict_cuts, key=skey, active_k=self.K_spec[1],
                weights=self.W_spec[1])
            self._lb_strict_sub.set_state(self.initial_state)
            self._lb_strict_sub.solve_lp()
            self.n_solves += 1
            lb_s = float(self._lb_strict_sub.obj)
            self.lb_strict_last = lb_s
            self.lb_strict_best = max(self.lb_strict_best, lb_s)
        else:
            self.lb_strict_last = lb
            self.lb_strict_best = max(self.lb_strict_best, lb)
        return lb

    def lower_bound(self) -> float:
        """当前全局割池的阶段 0 下界。"""
        return self._lower_bound()

    def multicut_meta(self) -> dict:
        mc = getattr(self.cfg, "multicut", None)
        if (mc is None or not bool(getattr(mc, "enabled", False))
                or self.groups is None):
            return {"enabled": False}
        d = self.groups.to_meta()
        d.update({"enabled": True,
                  "stages": [int(t) for t in mc.stages],
                  "per_group_k": int(getattr(mc, "per_group_k", 0))})
        return d

    def check_multicut_meta(self, meta: dict) -> None:
        """续训前核对分组口径；换了分组就不能混用旧割。"""
        old = dict(meta.get("multicut") or {})
        cur = self.multicut_meta()
        if bool(old.get("enabled", False)) != bool(cur.get("enabled", False)):
            raise SystemExit(
                f"割文件的多割开关 {old.get('enabled', False)} 与当前配置 "
                f"{cur.get('enabled', False)} 不一致，不能续训")
        if not cur.get("enabled"):
            return
        for key in ("stages", "n_groups", "method", "group_hash"):
            if old.get(key) != cur.get(key):
                raise SystemExit(
                    f"割文件的分组 {key}={old.get(key)!r} 与当前 "
                    f"{cur.get(key)!r} 不一致，旧割不兼容（第 4 条铁律）")

    def meta(self) -> dict:
        n_all = (sum(len(self.cut_pool.all_cuts(t))
                      for t in range(1, self.T + 1))
                 if self.cut_pool is not None else
                 sum(len(c) for c in self.cuts[1:self.T + 1]))
        n_lifted = sum(1 for c in self.cuts[1:self.T + 1]
                       for cut in c if getattr(cut, "lifted", False))
        cap_ev, cap_evs = (self.cut_pool.cap_stats()
                           if self.cut_pool is not None else (0, 0))
        self.n_cap_evicted = cap_ev
        return {"T": self.T, "state_dim": self.state_dim,
                "seed": int(self.cfg.seed), "model": "markov_grade",
                "G": getattr(self.prob, "G", None),
                "lambda0": getattr(self.prob, "lambda0", None),
                "dirichlet_s": getattr(self.prob, "dirichlet_s", None),
                "n_scenes": self.n_scenes,
                "multicut": self.multicut_meta(),
                "n_iterations": self.last_iter,
                "n_cuts": sum(len(c) for c in self.cuts[1:self.T + 1]),
                "n_all_cuts": n_all,
                "n_solves": self.n_solves,
                "lb_best": self.lb_best,
                "lb_strict_best": self.lb_strict_best,
                "lb_strict_last": self.lb_strict_last,
                "n_lifted_cuts": int(n_lifted),
                "mode": "async_iteration",
                "cut_selection": self.cut_selection,
                "backward_scan": self.backward_scan_cfg.describe()
                if self.backward_scan_cfg is not None else "full",
                "cut_cap": {"per_stage": int(getattr(
                    self.cut_cap_cfg, "per_stage", 0) or 0),
                    "enabled": bool(getattr(self.cut_cap_cfg, "enabled", False)),
                    "policy": str(getattr(self.cut_cap_cfg, "policy", "nd_oldest")),
                    "n_evicted": int(cap_ev), "n_events": int(cap_evs)},
                "forward_start": self.forward_start_cfg.describe()
                if self.forward_start_cfg is not None else "off",
                "forward_heuristic": self.forward_heuristic_cfg.describe()
                if self.forward_heuristic_cfg is not None else "off",
                "stage_block_size": int(getattr(
                    self.cfg, "stage_block_size", 0) or 0),
                "stage_block_adaptive": self._stage_block_adaptive,
                "stage_block_sizes": list(self._stage_block_sizes),
                "stage_block_switch_s": list(self._stage_block_switch_s),
                "block_hist": dict(self._block_hist),
                "n_block_syncs": self.n_block_syncs,
                "n_sync_skipped": self.n_sync_skipped,
                "sync_wait_s": self.n_sync_wait_s,
                "n_cut_dropped": self.n_cut_dropped,
                "bwd_multi_s": self.bwd_multi_s,
                "bwd_single_s": self.bwd_single_s,
                "bwd_stage_s": {str(k): v for k, v in
                                sorted(self.stage_bwd_s.items())},
                "integer_mode": bool(getattr(self.cfg, "integer_enabled", False)),
                "integer_scope": str(getattr(self.cfg, "integer_scope", "none")),
                "integer_rounding": str(getattr(self.cfg, "integer_rounding", "none")),
                "n0_mode": str(getattr(self.prob, "n0_mode", "continuous")),
                "forward_solver": ("mip" if getattr(self.cfg, "integer_enabled", False)
                                   else "lp"),
                "lower_bound_solver": "lp",
                "cut_lift": {
                    "enabled": self.cut_lift_enabled,
                    "scope": self._cl_scope,
                    "last_k": self._cl_last_k,
                    "lift_stages": sorted(self._cl_stages),
                    "mode": self._cl_mode,
                    "value": str(getattr(self.cut_lift_cfg, "value", "exact")),
                    "time_limit": float(getattr(
                        self.cut_lift_cfg, "time_limit", 5.0)),
                    "rel_gap": float(getattr(
                        self.cut_lift_cfg, "rel_gap", 0.0)),
                    "abs_gap": float(getattr(
                        self.cut_lift_cfg, "abs_gap", 0.0)),
                    "safety_margin": float(getattr(
                        self.cut_lift_cfg, "safety_margin", 1e-6)),
                    "lb_gain_threshold": self._cl_threshold,
                    "min_round": self._cl_min_round,
                    "n_lift_cuts": self.n_lift_cuts,
                    "n_lift_mip": self.n_lift_mip,
                    "n_fallback": self.n_lift_fallback,
                    "lift_time_s": self.n_lift_time_s,
                    "warm_start": str(getattr(self.cut_lift_cfg,
                                             "warm_start", "lp")),
                    "schedule": str(getattr(self.cut_lift_cfg,
                                            "schedule", "always")),
                    "n_warm_attempt": self.n_lift_warm_attempt,
                    "n_warm_used": self.n_lift_warm_used,
                    "n_warm_ok": self.n_lift_warm_ok,
                    "lift_rounds": list(self._lift_rounds),
                    "lift_gains": list(self._lift_gains),
                },
                "bandit_duality": (self.bandit.meta()
                                   if self.bandit is not None else None)}

    def checkpoint(self):
        if self.results_dir is None:
            return None
        from .io import save_cuts
        cuts = (self.cut_pool.all_by_stage()
                if self.cut_pool is not None else self.cuts)
        return save_cuts(self.results_dir, cuts[:self.T + 1], self.meta())

    def train(self, n_iter: int, *, max_seconds: float = 0.0,
              start_iter: int = 1, verbose: bool = True) -> list[dict]:
        self._start_workers()
        history = []
        t0 = time.time()
        self._t0 = t0
        last_ckpt = t0
        next_k = int(start_iter)
        last_k = int(start_iter) + int(n_iter) - 1
        outstanding = 0
        accepting = True
        try:
            for wid in range(self.n_workers):
                if next_k > last_k:
                    accepting = False
                    break
                self._dispatch(wid, next_k)
                next_k += 1
                outstanding += 1
            while outstanding > 0:
                kind, wid, k, *rest = self._result_q.get()
                if kind == "sync":
                    self._merge(wid, rest[0])
                    self._send_ack(wid)
                    self.n_block_syncs += 1
                    continue
                outstanding -= 1
                if kind == "err":
                    raise RuntimeError(f"async worker {wid} iter {k} failed:\n{rest[0]}")
                if len(rest) >= 5:
                    total, n_solves, new_cuts, lift_stats, sync_stats = rest[:5]
                elif len(rest) >= 4:
                    total, n_solves, new_cuts, lift_stats = rest[:4]
                    sync_stats = {}
                else:
                    total, n_solves, new_cuts = rest[:3]
                    lift_stats, sync_stats = {}, {}
                perf_stats = rest[5] if len(rest) >= 6 else {}
                stage_ts = perf_stats.get("bwd_stage") or {}
                for tt, vv in stage_ts.items():
                    tt = int(tt)
                    self.stage_bwd_s[tt] = (self.stage_bwd_s.get(tt, 0.0)
                                            + float(vv))
                multi_s = sum(float(stage_ts.get(t, stage_ts.get(str(t), 0.0)))
                              for t in self.multi_stages)
                if not self.multi_stages:
                    multi_s = 0.0
                self.bwd_multi_s += multi_s
                self.bwd_single_s += max(
                    0.0, float(perf_stats.get("bwd_s", 0.0)) - multi_s)
                t_merge0 = time.perf_counter()
                self._merge(wid, new_cuts)
                t_merge = time.perf_counter() - t_merge0
                self.n_sync_wait_s += float(sync_stats.get("wait_s", 0.0))
                self.n_sync_skipped += int(sync_stats.get("skipped", 0))
                self.n_solves += int(n_solves)
                self.n_iterations += 1
                self.last_iter = max(self.last_iter, int(k))
                lift_used = int(lift_stats.get("n_cuts", 0)) > 0
                lift_gain = float(lift_stats.get("gain_sum", 0.0))
                self.n_lift_time_s += float(lift_stats.get("time_s", 0.0))
                self.n_lift_warm_attempt += int(
                    lift_stats.get("warm_attempt", 0))
                self.n_lift_warm_used += int(lift_stats.get("warm_used", 0))
                self.n_lift_warm_ok += int(lift_stats.get("warm_ok", 0))
                if lift_used:
                    self.n_lift_cuts += int(lift_stats.get("n_cuts", 0))
                    self.n_lift_mip += int(lift_stats.get("n_mip", 0))
                    self.n_lift_fallback += int(lift_stats.get("n_fb", 0))
                    self._lift_rounds.append(int(k))
                    self._lift_gains.append(lift_gain)
                t_lb0 = time.perf_counter()
                lb = self._lower_bound()
                t_lb = time.perf_counter() - t_lb0
                self._prev_lb_delta = (None if self._last_lb is None
                                       else lb - self._last_lb)
                self._last_lb = lb
                elapsed = time.time() - t0
                blk = self._iter_block.pop(int(k), self._block_size_now())
                self._block_hist[str(blk)] = self._block_hist.get(str(blk), 0) + 1
                arm_used = self._iter_arm.pop(int(k), None)
                bandit_rec = None
                if self.bandit_enabled:
                    bandit_rec = self.bandit.observe(lb, elapsed, arm_used)
                    self._bandit_log.append(dict(bandit_rec, iter=int(k)))
                rec = {"iter": int(k), "lb": lb,
                       "arm_used": arm_used,
                       "bandit": bandit_rec,
                       "lb_strict": self.lb_strict_last,
                       "sim": float(total),
                       "time": elapsed, "solves": self.n_solves,
                       "n_cuts": sum(len(c) for c in self.cuts[1:self.T + 1]),
                       "n_workers": self.n_workers,
                       "paths_per_task": self.paths_per_task,
                       "block_size": int(blk),
                       "fwd_s": float(perf_stats.get("fwd_s", 0.0)),
                       "bwd_s": float(perf_stats.get("bwd_s", 0.0)),
                       "bwd_multi_s": float(multi_s),
                       "bwd_single_s": float(max(
                           0.0, float(perf_stats.get("bwd_s", 0.0)) - multi_s)),
                       "lb_s": float(t_lb),
                       "n_scanned": int(perf_stats.get("n_scanned", self.T)),
                       "scan_full": bool(perf_stats.get("scan_full", True)),
                       "backlog": int(perf_stats.get("backlog", 0)),
                       "fs_attempt": int(perf_stats.get("fs_attempt", 0)),
                       "fs_used": int(perf_stats.get("fs_used", 0)),
                       "fs_lp_extra": int(perf_stats.get("fs_lp_extra", 0)),
                       "fh_attempt": int(perf_stats.get("fh_attempt", 0)),
                       "fh_used": int(perf_stats.get("fh_used", 0)),
                       "fh_fail": int(perf_stats.get("fh_fail", 0)),
                       "fh_solves": int(perf_stats.get("fh_solves", 0)),
                       "t_merge": float(t_merge),
                       "sync_wait_s": float(sync_stats.get("wait_s", 0.0)),
                       "sync_skipped": int(sync_stats.get("skipped", 0)),
                       "lift_used": bool(lift_used),
                       "lift_gain": lift_gain,
                       "lift_time_s": float(lift_stats.get("time_s", 0.0)),
                       "lift_fallback": int(lift_stats.get("n_fb", 0))}
                history.append(rec)
                if self.on_iter is not None:
                    self.on_iter(rec)
                if verbose:
                    lift_txt = ""
                    if self.cut_lift_enabled:
                        lift_txt = (f" | lift={int(lift_used)}"
                                    f" gain={lift_gain:+.1f}"
                                    f" fb={rec['lift_fallback']}")
                    blk_txt = f" | B={blk}" if self._stage_block_adaptive else ""
                    self.log(f"  async iter {k:5d} | LB={lb:14.4f} | "
                             f"sim={total:14.4f} | cuts={rec['n_cuts']:6d} | "
                             f"{elapsed:7.1f} s{blk_txt}{lift_txt}")
                ckpt_iv = float(getattr(self.cfg, "checkpoint_interval", 0) or 0)
                if (self.results_dir is not None and ckpt_iv > 0
                        and time.time() - last_ckpt >= ckpt_iv):
                    self.checkpoint()
                    last_ckpt = time.time()
                if (accepting and next_k <= last_k
                        and (not max_seconds or elapsed < max_seconds)):
                    self._dispatch(wid, next_k)
                    next_k += 1
                    outstanding += 1
                elif self._task_q[wid] is not None:
                    # 不再派新任务，worker 处理完当前任务后退出
                    self._task_q[wid].put(None)
                    self._task_q[wid] = None
            if not accepting:
                pass
            for q in self._task_q:
                if q is not None:
                    q.put(None)
            for p in self._proc:
                p.join(timeout=10)
            if self._lb_sub is not None:
                self._lb_sub.free()
                self._lb_sub = None
            if self.results_dir is not None:
                self.checkpoint()
        finally:
            for q in self._task_q:
                if q is not None:
                    try:
                        q.put(None)
                    except Exception:
                        pass
            for p in self._proc:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=2)
            self._closed = True
        return history

    def close(self):
        if self._closed:
            return
        for q in self._task_q:
            if q is not None:
                try:
                    q.put(None)
                except Exception:
                    pass
        for p in self._proc:
            if p.is_alive():
                p.terminate()
            p.join(timeout=2)
        self._closed = True
