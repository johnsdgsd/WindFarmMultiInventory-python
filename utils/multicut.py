# multicut.py — 阶段相关固定分组多割的分组、权重与未来成本变量规格。
"""cut stage t 产生 cuts[t]；stage t-1 消费 cuts[t]。

多割阶段：场景按失效强度分成固定组，每组一个未来成本变量；
K[t] 是组数，W[t] 是组权重。K[t]=1 表示单割（全部场景平均）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedGroups:
    """训练前固定好的场景分组；只由场景参数决定，训练中不变。"""

    scene_group: np.ndarray      # (n_scenes,)，取值 0..n_groups-1
    weights: np.ndarray          # (n_groups,)，组大小 / 场景数
    sizes: np.ndarray            # (n_groups,)，每组场景数
    scores: np.ndarray           # (n_scenes,)，排序用的失效强度
    group_hash: str
    method: str

    @property
    def n_groups(self) -> int:
        return int(self.weights.size)

    def positions(self, g: int) -> np.ndarray:
        return np.flatnonzero(self.scene_group == int(g))

    def to_meta(self) -> dict:
        return {"method": self.method,
                "n_groups": self.n_groups,
                "group_sizes": self.sizes.tolist(),
                "group_hash": self.group_hash,
                "scene_group": self.scene_group.tolist()}


def build_groups(prob, cfg) -> FixedGroups | None:
    """按失效强度分位把场景池固定分组；多割关闭时返回 None。

    失效强度 = 该场景月退化矩阵下、初始机队的单期期望失效数（prob.failure_scores）。
    排序后切成连续分位组；组大小最多差 1，权重按组大小。
    """
    mc = getattr(cfg, "multicut", None)
    if mc is None or not bool(getattr(mc, "enabled", False)):
        return None
    method = str(getattr(mc, "group_method", "failure_quantile"))
    if method not in ("scenario", "failure_quantile"):
        raise ValueError(f"[multicut] 不支持的分组方法: {method!r}")
    n = len(prob.pool)
    scores = np.asarray(prob.failure_scores(), dtype=float).ravel()
    if scores.size != n:
        raise ValueError(f"失效强度长度 {scores.size} != 场景数 {n}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("失效强度出现非有限值")

    if method == "scenario":
        # 标准多割：每个场景一组、一个未来成本变量。
        n_groups = n
        sizes = np.ones(n, dtype=int)
        scene_group = np.arange(n, dtype=int)
        groups = [[i] for i in range(n)]
    else:
        n_groups = int(getattr(mc, "n_groups", 1))
        if n_groups < 1 or n_groups > n:
            raise ValueError(
                f"[multicut] n_groups={n_groups} 必须在 1..{n}（场景数）")
        # 失效强度升序；同值按场景编号，保证跨进程/跨次运行一致。
        order = sorted(range(n), key=lambda i: (float(scores[i]), i))
        sizes = np.full(n_groups, n // n_groups, dtype=int)
        sizes[:n % n_groups] += 1
        scene_group = np.empty(n, dtype=int)
        groups = []
        pos = 0
        for g, sz in enumerate(sizes.tolist()):
            idx = order[pos:pos + sz]
            scene_group[np.asarray(idx, dtype=int)] = g
            groups.append([int(i) for i in idx])
            pos += sz
        if pos != n or np.bincount(scene_group, minlength=n_groups).tolist() != sizes.tolist():
            raise RuntimeError("固定分组未覆盖全部场景")

    weights = sizes.astype(float) / float(n)
    payload = json.dumps({"method": method, "n_groups": n_groups,
                          "groups": groups}, ensure_ascii=True,
                         separators=(",", ":"), sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return FixedGroups(scene_group=scene_group, weights=weights, sizes=sizes,
                       scores=scores, group_hash=digest, method=method)


def theta_specs(cfg, T: int, n_scenes: int, groups: FixedGroups | None = None):
    """返回 K[0..T+1], W[0..T+1]；K[0]=0，K[T+1]=0。

    K[t] 是多割阶段 t 的未来成本变量数（组数）；K[t]=1 表示单割。
    """
    n = int(n_scenes)
    if n < 1:
        raise ValueError("n_scenes 必须 >= 1")
    mc = getattr(cfg, "multicut", None)
    enabled = bool(getattr(mc, "enabled", False)) if mc is not None else False
    stages = set(int(t) for t in getattr(mc, "stages", ())) if enabled else set()
    for t in stages:
        if not 1 <= t <= T:
            raise ValueError(f"[multicut] stage {t} 超出 1..{T}")
    K = [0] + [1] * T + [0]
    W = [np.zeros(0)] + [np.array([1.0]) for _ in range(T)] + [np.zeros(0)]
    if not enabled or not stages:
        return K, W

    method = str(getattr(mc, "group_method", "failure_quantile"))
    if groups is not None:
        if groups.scene_group.size != n:
            raise ValueError(
                f"分组场景数 {groups.scene_group.size} != 场景池 {n}")
        expected = n if method == "scenario" else int(mc.n_groups)
        if groups.n_groups != expected:
            raise ValueError(
                f"分组数 {groups.n_groups} != 期望 {expected}")
        k = groups.n_groups
        w = groups.weights.copy()
    else:
        if method == "scenario":
            if n > 1:
                raise ValueError(
                    "[multicut] group_method=scenario 必须传入逐场景分组")
            k = 1
        else:
            k = int(mc.n_groups)
            if k < 1:
                raise ValueError("[multicut] n_groups 必须 >= 1")
            if k > 1:
                raise ValueError(
                    "[multicut] 启用多割时必须传入固定分组，不能默认等权")
        w = np.array([1.0], dtype=float)
    if abs(float(w.sum()) - 1.0) > 1e-12:
        raise ValueError(f"组权重和 {w.sum():.12g} != 1")
    for t in sorted(stages):
        K[t] = k
        W[t] = w.copy()
    return K, W


def group_average(grads, objs, scene_group, n_groups):
    """把同一试算点上的场景斜率/目标值按固定组平均。

    grads : (n_scene, dim)，objs : (n_scene,)，scene_group : (n_scene,)。
    返回 (beta (G,dim), obj (G,), counts (G,))。每组必须非空。
    """
    g = np.asarray(scene_group, dtype=int).ravel()
    b = np.asarray(grads, dtype=float)
    o = np.asarray(objs, dtype=float).ravel()
    if b.ndim != 2:
        raise ValueError(f"grads 必须是二维，实际 {b.shape}")
    if o.size != b.shape[0] or g.size != b.shape[0]:
        raise ValueError(
            f"grads/objs/scene_group 长度不一致: {b.shape[0]}/{o.size}/{g.size}")
    k = int(n_groups)
    if k < 1 or np.any(g < 0) or np.any(g >= k):
        raise ValueError(f"scene_group 超出 0..{k-1}")
    beta = np.empty((k, b.shape[1]), dtype=float)
    obj = np.empty(k, dtype=float)
    counts = np.empty(k, dtype=int)
    for i in range(k):
        sel = np.flatnonzero(g == i)
        if sel.size == 0:
            raise ValueError(f"第 {i} 组没有场景，无法生成组割")
        beta[i] = b[sel].mean(axis=0)
        obj[i] = float(o[sel].mean())
        counts[i] = sel.size
    return beta, obj, counts


def validate_theta_spec(K, T: int):
    if len(K) != T + 2:
        raise ValueError(f"K 长度 {len(K)} != {T+2}")
    if K[0] != 0 or K[T + 1] != 0:
        raise ValueError("K[0] 和 K[T+1] 必须为 0")
