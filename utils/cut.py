# cut.py — Benders 割的表示与序列化。与问题解耦，可整目录迁移。
"""割是「下一期入库状态 x_out 的下界支撑超平面」：

    V_{t}(x) >= alpha + beta @ (x - state)

约定：`cuts[t]` 近似 V_t（第 t 期初的值函数），第 t-1 期子问题用 `cuts[t]` 约束其
未来成本变量 theta。周期索引 0..T：0 为虚拟首阶段（不持割），1..T 为真实周期。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 割文件结构版本。v1 → v2：失效量 F 由「算成数字写右端」改为「真变量 + Fdef 行定义」；
# v2 → v3：月龄/Beta/F=rint → 等级/Poisson/Dirichlet/N=Θn 的纯 LP 模型；
# v3 → v4：fleet/dem 右端增加 fleet_tol（纯 LP 浮点容差），可行域改变；
# v4 → v5：状态流转增加 n 块 round + 小超额修复（state_round_digits/state_repair_tol）。
# v5 → v6：Tier 2 全整数 n/N/F，N=Θn 改为尾累计确定性取整；初始 n0 整数化。
# 各版割**语义不同、不可混用** —— load_cuts 会据此拦下旧目录，落实铁律 4
# （模型改过就必须全新训练）。此后任何约束/状态/目标的改动都要再 +1。
FORMAT_VERSION = 7
LEGACY_VERSION = 6


@dataclass
class Cut:
    """一条割：V_stage(x) ≥ alpha + beta @ x（**截距式**）。

    截距式与点式 θ ≥ obj + β·(x − x̄) 代数等价；取截距式是因为子问题的割约束直接
    写成 `theta >= alpha + Σ beta_j·xout_j`，不必再展开 state。

    alpha : 截距，alpha = Q_cut(x̄) - beta @ x̄（x̄ = state）
    beta  : 次梯度 ∂Q/∂x，与状态向量同序、同维
    obj   : 该割在锚点的取值 alpha + beta@state；标准 Benders 时等于 Q(x̄)，
            开启 cut_lift 时是提升后的割值，不再等于原始 LP/整数目标。
    state : 生成该割的 backward 试验点（只作留痕：复现、剪枝、策略分析用）
    stage : 生成时所在的期（割近似的是 V_stage）
    obj   : Q(x̄)，逐场景期望目标值
    it    : 创建该割的训练轮次（0 = 初始化平凡割）
    """

    alpha: float
    beta: np.ndarray
    state: np.ndarray
    stage: int
    obj: float
    it: int
    # 是否由 released-state Lagrangian lift 生成；用于 strict LB 过滤。
    lifted: bool = False
    # 多割：该割绑定的 theta/场景组；单割恒为 0。
    group: int = 0

    def __post_init__(self) -> None:
        self.alpha = float(self.alpha)
        self.beta = np.asarray(self.beta, dtype=float).ravel()
        self.state = np.asarray(self.state, dtype=float).ravel()
        self.obj = float(self.obj)
        self.group = int(self.group)
        if self.group < -1:
            raise ValueError(f"group 不得小于 -1: {self.group}")
        if self.beta.shape != self.state.shape:
            raise ValueError(f"beta/state 维度不一致: {self.beta.shape} vs {self.state.shape}")

    def value_at(self, s) -> float:
        """割在状态 s 处给出的下界值。s 若传 (n, dim) 则返回 (n,)。"""
        arr = np.asarray(s, dtype=float)
        if arr.ndim == 1:
            return self.alpha + float(self.beta @ arr.ravel())
        return self.alpha + arr @ self.beta

    @property
    def dim(self) -> int:
        return int(self.beta.size)

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta.tolist(),
                "state": self.state.tolist(), "stage": self.stage,
                "obj": self.obj, "it": self.it,
                "lifted": bool(self.lifted), "group": int(self.group)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cut":
        return cls(alpha=d["alpha"], beta=d["beta"], state=d["state"],
                   stage=d["stage"], obj=d["obj"], it=d["it"],
                   lifted=bool(d.get("lifted", False)),
                   group=int(d.get("group", 0)))


def trivial_cut(stage: int, state, dim: int, group: int = 0) -> Cut:
    """平凡割 alpha=0, beta=0。

    目标非负 ⇒ V_t >= 0 处处成立 ⇒ theta >= 0 永远有效，可作为割集的初始元素。
    """
    return Cut(0.0, np.zeros(dim), np.asarray(state, dtype=float).ravel(),
               stage, 0.0, 0, False, int(group))


def pack(cuts, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """[Cut] -> (alpha (n,), beta (n, dim))。跨进程只传这份稠密数组。"""
    if not cuts:
        return np.zeros(0), np.zeros((0, dim))
    return (np.array([c.alpha for c in cuts], dtype=float),
            np.vstack([c.beta for c in cuts]))
