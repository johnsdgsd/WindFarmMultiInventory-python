# subproblem.py — 等级模型单阶段子问题（纯 LP；Tier 1/2 整数扩展）。
"""状态布局 I | o | n | q；n[r,i] 为健康等级 i 的运行台数。

基线（scope=none）：
    N[r,i,j] = Θ[r,i,j] * n_in[r,i]          （Θ 只作系数）
    n_out[r,0] = Y[r] + N[r,0,0]             （Y=Σ_m y）
    n_out[r,j] = Σ_i N[r,i,j]                （j=1..G-1）
    F_new[r]   = Σ_i N[r,i,G]                （表达式/记录，不建 F 变量）
    dem[r]:    Σ_m y[r,m] + Σ_{i,j<G} N[r,i,j] <= N_r + fleet_tol
    fleet[r]:  Σ_i n_in[r,i] <= N_r + fleet_tol   （W_t≥0，容差只吸收 LP 残差）

Tier 2（scope=tier2_full）把 n/N/F 全整数化：删除逐格 Ndef 等式，改为
  · 每个源等级 i 的行和 Σ_j N[r,i,j] = n_in[r,i]；
  · 尾累计 T[r,i,j]=Σ_{k=j}^G N[r,i,k] 落在 C[r,i,j]·n_in 的最近整数带
    （C 为 Θ 的尾累计；右端只有 ±0.5 结构常数，Θ 只作 n 的系数）；
  · N 只建有效弧 j>=i，N 整数；F=Σ_i N[r,i,G] 自动整数。
这使 W_out=W_in+F-Y 也整数，避免 Tier 1 的分数停机底噪。

fleet_tol 是模型/审计的数值容差；基线/LP 控制的状态流转仍按 state_round_digits
round，并对 ≤state_repair_tol 的 Σn 超额从最大分量扣除；Tier 2 MIP 跳过该
分数修正，直接吸附整数并检查行和。

Θ 必须作为 n_in 的系数进入矩阵，不能把 N 算成右端常数——否则对偶看不见
∂N/∂n，Benders 割会越界。Tier 2 的尾累计行同样遵守这条。

保留的物流约束：pas / send_def / tau_* / inv / pipe / pipe_last / cap（出侧）。
容量取期末侧：I_out + Σ o_out + q_out <= Imax（文档 (1) 的期初侧在实现里由
上一期的出侧承担；用户确认保留出侧）。
"""

from __future__ import annotations

import numpy as np
from coptpy import COPT, LinExpr, quicksum

from utils import copt_env as ce
from .forward_heuristic import (HeuristicInfeasible,
                                heuristic_step as forward_heuristic_step)
from .qperturb_heuristic import qperturb_step as qperturb_stage
from .transition import round_repair_n, tail_cdf

CUT_EPS = 1e-12
INF = COPT.INFINITY


def make_stage_subproblem(t, prob, cfg=None):
    """引擎工厂：只建 base，割由调用方用 assemble 拼装。"""
    return StageSubproblem(t, prob, cfg)


class StageSubproblem:
    """第 t 期子问题。t = 0 为虚拟首阶段，t = 1..T 为真实周期。"""

    def __init__(self, t: int, prob, cfg=None):
        self.t = int(t)
        self.prob_data = prob
        self.layout = prob.layout
        self.cfg = cfg
        self.is_virtual = (self.t == 0)
        self.integer_enabled = bool(getattr(cfg, "integer_enabled", False))
        self.integer_scope = str(getattr(cfg, "integer_scope", "none"))
        self.tier2 = self.integer_scope == "tier2_full"
        self._directional_failure_rounding = prob.ceil_failure or prob.floor_failure
        if (prob.fixed_order_cost or self._directional_failure_rounding) and not self.tier2:
            raise ValueError("Fixed order cost and directional failure rounding require tier2_full")
        self._failure_rounding_rows = []
        self._failure_rates = None
        self.int_mask = (self.layout.integer_mask(self.integer_scope)
                         if self.integer_enabled
                         else np.zeros(self.layout.dim, dtype=bool))
        self.int_indices = np.flatnonzero(self.int_mask)
        self.int_tol = float(getattr(cfg, "int_tol", 1e-6))
        self._state_vec = None
        self._scene = None
        self._cut_rows = []
        self._cut_uids = {}
        self._cut_seq = 0
        self._cut_key = None
        self._state_coeff = {}
        self._pin_map = {}
        self._rows = {}
        self._obj = None
        self._last_mip = False
        self._last_lift_info = None
        self._last_lift_values = None
        self._last_lift_xin = None
        self._link_rows = {}
        self._tail_rows = {}
        self._row_sum_rows = {}
        self._build()

    # -------------------------------------------------------------- base 构建
    def _build(self) -> None:
        Ly = self.layout
        N_R, G, L = Ly.N_R, Ly.G, Ly.L
        prob = self.prob_data
        ub = Ly.upper(prob)

        m = ce.new_model(self.cfg)
        self.model = m

        # 状态整数范围由 scope 的 int_mask 决定；仍只用变量界锁点。
        q_lo_j = Ly.off_q
        xin, xout = [], []
        for j in range(Ly.dim):
            kw = ({"vtype": COPT.INTEGER}
                  if self.integer_enabled and self.int_mask[j] else {})
            xin.append(m.addVar(lb=0.0, ub=float(ub[j]), name=f"xin_{j}", **kw))
            xout.append(m.addVar(lb=0.0, ub=float(ub[j]), name=f"xout_{j}", **kw))
            if self.is_virtual and not (q_lo_j <= j < q_lo_j + Ly.n_q):
                self._pin_map[j] = float(ub[j])
        self.x_in, self.x_out = xin, xout

        I_in = [xin[Ly.ix_I(r)] for r in range(N_R)]
        I_out = [xout[Ly.ix_I(r)] for r in range(N_R)]
        o_in = [[xin[Ly.ix_o(l, r)] for r in range(N_R)] for l in range(L - 1)]
        o_out = [[xout[Ly.ix_o(l, r)] for r in range(N_R)] for l in range(L - 1)]
        n_in = [[xin[Ly.ix_n(r, i)] for i in range(G)] for r in range(N_R)]
        n_out = [[xout[Ly.ix_n(r, i)] for i in range(G)] for r in range(N_R)]
        q_in = [xin[Ly.ix_q(r)] for r in range(N_R)]
        q_out = [xout[Ly.ix_q(r)] for r in range(N_R)]
        # L=1: 上期订单本期直接到货，没有在途层。
        incoming = q_in if L == 1 else o_in[0]

        # 未来成本变量：base 里先放 theta0；多割 group 按需懒创建。
        self._theta = m.addVar(lb=-INF, ub=INF, obj=0.0, name="theta")
        self._thetas = [self._theta]
        self._theta_weights = np.zeros(1, dtype=float)
        self._active_k = 1

        if self.is_virtual:
            # 虚拟首阶段：(2) 容量约束出侧；q_out 是唯一自由决策；目标只有 theta
            for r in range(N_R):
                m.addConstr(I_out[r] + quicksum(o_out[l][r] for l in range(L - 1))
                            + q_out[r] <= float(prob.Imax[r]), name=f"cap_{r}")
            return

        # ---- 决策变量：Tier 1 中物流决策整数，n/N/theta 连续 ----
        kw_int = {"vtype": COPT.INTEGER} if self.integer_enabled else {}
        cap_sum = float(np.sum(prob.Imax + prob.Qmax))
        taup, taum = [], []
        for r in range(N_R):
            up = float(min(cap_sum, prob.Imax[r]))
            dn = float(prob.Imax[r] + prob.Qmax[r])
            taup.append(m.addVar(lb=0.0, ub=up, name=f"taup_{r}", **kw_int))
            taum.append(m.addVar(lb=0.0, ub=dn, name=f"taum_{r}", **kw_int))
        y = [[m.addVar(lb=0.0, ub=float(min(prob.N[r], prob.Imax[mm])),
                       name=f"y_{r}_{mm}", **kw_int)
              for mm in range(N_R)] for r in range(N_R)]
        S_end = [m.addVar(lb=0.0, ub=float(prob.Imax[r] + prob.Qmax[r]),
                          name=f"send_{r}", **kw_int) for r in range(N_R)]
        tau = [taup[r] - taum[r] for r in range(N_R)]
        self.taup, self.taum, self.y, self.S_end, self.tau = taup, taum, y, S_end, tau

        # ---- 被动调拨（先）：各仓满足总量不超过期初库存 ----
        for mm in range(N_R):
            m.addConstr(quicksum(y[r][mm] for r in range(N_R)) - I_in[mm] <= 0.0,
                        name=f"pas_{mm}")
            self._note_state(f"pas_{mm}", [(Ly.ix_I(mm), -1.0)])

        # ---- 等级转移流量 N（有效弧 j>=i）----
        self.N = [[[None] * (G + 1) for _ in range(G)] for _ in range(N_R)]
        kw_N = ({"vtype": COPT.INTEGER}
                if self.tier2 and self.integer_enabled else {})
        for r in range(N_R):
            for i in range(G):
                for j in range(i, G + 1):
                    v = m.addVar(lb=0.0, ub=float(prob.N[r]),
                                 name=f"N_{r}_{i}_{j}", **kw_N)
                    self.N[r][i][j] = v
                    if not self.tier2:
                        row = m.addConstr(v - n_in[r][i] == 0.0,
                                          name=f"Ndef_{r}_{i}_{j}")
                        self._link_rows[(r, i, j)] = row
                        # 占位：左端 n_in 系数 -1 ⇒ a_c=+1；set_scene 改为 -Θ、a_c=+Θ
                        self._note_state(f"Ndef_{r}_{i}_{j}",
                                         [(Ly.ix_n(r, i), -1.0)])

        if self.tier2:
            # 行和：Σ_j N=n；尾累计行：T_j 与 C_j·n 的最近整数带。
            for r in range(N_R):
                for i in range(G):
                    row = m.addConstr(
                        quicksum(self.N[r][i][j] for j in range(i, G + 1))
                        - n_in[r][i] == 0.0, name=f"Nsum_{r}_{i}")
                    self._row_sum_rows[(r, i)] = row
                    self._note_state(f"Nsum_{r}_{i}",
                                     [(Ly.ix_n(r, i), -1.0)])
                    for j in range(i + 1, G + 1):
                        expr = quicksum(self.N[r][i][k]
                                        for k in range(j, G + 1))
                        lo, hi = -0.5, 0.5
                        if i == G - 1:
                            if prob.ceil_failure:
                                lo, hi = 0.0, 1.0
                            elif prob.floor_failure:
                                lo, hi = -1.0, 0.0
                        row = m.addConstr(expr, COPT.LESS_EQUAL, hi,
                                          name=f"Tail_{r}_{i}_{j}")
                        m.setInfo(COPT.Info.LB, [row], lo)
                        self._tail_rows[(r, i, j)] = row
                        self._note_state(f"Tail_{r}_{i}_{j}",
                                         [(Ly.ix_n(r, i), 0.0)])

        # ---- 下一期等级：列和 ----
        for r in range(N_R):
            m.addConstr(n_out[r][0] - quicksum(y[r][mm] for mm in range(N_R))
                        - self.N[r][0][0] == 0.0, name=f"grade0_{r}")
            for j in range(1, G):
                m.addConstr(n_out[r][j] - quicksum(self.N[r][i][j]
                                                   for i in range(j + 1)) == 0.0,
                            name=f"grade_{r}_{j}")

        # ---- 需求/待修：替换量 + 期末运行台数 <= 机队 ----
        for r in range(N_R):
            m.addConstr(quicksum(y[r][mm] for mm in range(N_R))
                        + quicksum(self.N[r][i][j] for i in range(G)
                                   for j in range(i, G))
                        <= float(prob.N[r] + prob.fleet_tol),
                        name=f"dem_{r}")

        # ---- W_t>=0：期初运行台数不超过机队（右端留数值容差）----
        for r in range(N_R):
            m.addConstr(quicksum(n_in[r][i] for i in range(G))
                        <= float(prob.N[r] + prob.fleet_tol),
                        name=f"fleet_{r}")
            self._note_state(f"fleet_{r}",
                             [(Ly.ix_n(r, i), 1.0) for i in range(G)])

        # ---- 发送/主动调拨/库存/在途/容量（原样保留）----
        for r in range(N_R):
            m.addConstr(S_end[r] - I_in[r]
                        + quicksum(y[s][r] for s in range(N_R))
                        - incoming[r] == 0.0,
                        name=f"send_def_{r}")
            incoming_idx = (Ly.ix_q(r) if L == 1 else Ly.ix_o(0, r))
            self._note_state(f"send_def_{r}", [(Ly.ix_I(r), -1.0),
                                               (incoming_idx, -1.0)])

        m.addConstr(quicksum(tau) == 0.0, name="tau_bal")
        for r in range(N_R):
            m.addConstr(S_end[r] + tau[r] >= 0.0, name=f"tau_lo_{r}")
            m.addConstr(S_end[r] + tau[r] <= float(prob.Imax[r]), name=f"tau_hi_{r}")
            m.addConstr(tau[r] - quicksum(S_end[mm] for mm in range(N_R) if mm != r)
                        <= 0.0, name=f"tau_src_{r}")

        for r in range(N_R):
            m.addConstr(I_out[r] - S_end[r] - tau[r] == 0.0, name=f"inv_{r}")
        if L >= 2:
            for l in range(L - 2):
                for r in range(N_R):
                    m.addConstr(o_out[l][r] - o_in[l + 1][r] == 0.0,
                                name=f"pipe_{l}_{r}")
                    self._note_state(f"pipe_{l}_{r}", [(Ly.ix_o(l + 1, r), -1.0)])
            for r in range(N_R):
                m.addConstr(o_out[L - 2][r] - q_in[r] == 0.0,
                            name=f"pipe_last_{r}")
                self._note_state(f"pipe_last_{r}", [(Ly.ix_q(r), -1.0)])
        for r in range(N_R):
            m.addConstr(I_out[r] + quicksum(o_out[l][r] for l in range(L - 1))
                        + q_out[r] <= float(prob.Imax[r]), name=f"cap_{r}")

        # ---- 目标：采购 + 持有 + 停机 + 主动调拨 + 被动调拨 ----
        order = prob.C * quicksum(q_in)
        if prob.fixed_order_cost:
            setup = [m.addVar(vtype=COPT.BINARY, name=f"order_setup_{r}") for r in range(N_R)]
            for r, flag in enumerate(setup):
                m.addConstr(q_in[r] - float(prob.Qmax[r]) * flag <= 0,
                            name=f"setup_upper_{r}")
                m.addConstr(q_in[r] - flag >= 0, name=f"setup_lower_{r}")
                self._note_state(f"setup_upper_{r}", [(Ly.ix_q(r), 1.0)])
                self._note_state(f"setup_lower_{r}", [(Ly.ix_q(r), 1.0)])
            order += prob.fixed_order_cost * quicksum(setup)
        holding = prob.h / 2.0 * quicksum(I_in[r] + I_out[r] for r in range(N_R))
        downtime_const = prob.Cs * float(np.sum(prob.N))
        downtime = downtime_const - prob.Cs * quicksum(
            [n_in[r][i] for r in range(N_R) for i in range(G)])
        active = prob.atc / 2.0 * quicksum(taup[r] + taum[r] for r in range(N_R))
        passive = quicksum(float(prob.tc_route[r][mm]) * y[r][mm]
                           for r in range(N_R) for mm in range(N_R))
        m.setObjective(order + holding + downtime + active + passive, COPT.MINIMIZE)

    # ---------------------------------------------------------------- 内部记账
    def _note_state(self, name, lhs_pairs):
        """记录 约束名 → a_c 向量（a_c = 状态在约束右端的系数 = −左端系数）。"""
        a = np.zeros(self.layout.dim)
        for j, c in lhs_pairs:
            a[j] = -float(c)
        self._state_coeff[name] = a

    # ---------------------------------------------------------------- 拼装
    def _ensure_theta(self, g: int):
        g = int(g)
        while len(self._thetas) <= g:
            v = self.model.addVar(lb=0.0, ub=INF, obj=0.0,
                                  name=f"theta_{len(self._thetas)}")
            self._thetas.append(v)
        return self._thetas[g]

    def _install_theta(self, active_k: int, weights=None) -> None:
        """安装 active_k 个 theta 的界/目标；其余 theta 钉 0。"""
        active_k = int(active_k)
        if active_k < 0:
            raise ValueError(f"active_k 不得为负: {active_k}")
        if active_k == 0:
            for v in self._thetas:
                self.model.setInfo(COPT.Info.LB, [v], 0.0)
                self.model.setInfo(COPT.Info.UB, [v], 0.0)
                self.model.setInfo(COPT.Info.Obj, [v], 0.0)
            self._theta_weights = np.zeros(len(self._thetas))
            self._active_k = 0
            return
        self._ensure_theta(active_k - 1)
        if weights is None:
            w = (np.array([1.0]) if active_k == 1
                 else np.full(active_k, 1.0 / active_k))
        else:
            w = np.asarray(weights, dtype=float).ravel()
            if w.size != active_k:
                raise ValueError(f"weights 长度 {w.size} != active_k {active_k}")
            if abs(float(w.sum()) - 1.0) > 1e-9:
                raise ValueError(f"weights 之和 {w.sum():.12g} != 1")
        for i, v in enumerate(self._thetas):
            if i < active_k:
                lb = -INF if active_k == 1 else 0.0
                self.model.setInfo(COPT.Info.LB, [v], lb)
                self.model.setInfo(COPT.Info.UB, [v], INF)
                self.model.setInfo(COPT.Info.Obj, [v], float(w[i]))
            else:
                self.model.setInfo(COPT.Info.LB, [v], 0.0)
                self.model.setInfo(COPT.Info.UB, [v], 0.0)
                self.model.setInfo(COPT.Info.Obj, [v], 0.0)
        self._theta_weights = np.zeros(len(self._thetas))
        self._theta_weights[:active_k] = w
        self._active_k = active_k

    def _pin_thetas(self) -> None:
        for v in self._thetas:
            self.model.setInfo(COPT.Info.LB, [v], 0.0)
            self.model.setInfo(COPT.Info.UB, [v], 0.0)
            self.model.setInfo(COPT.Info.Obj, [v], 0.0)

    def _unpin_theta(self) -> None:
        self._install_theta(self._active_k,
                            self._theta_weights[:self._active_k])

    def _add_cut_row(self, c):
        """给一条 Cut 加割行；group=-1 约束加权 theta 和。"""
        g = int(getattr(c, "group", 0))
        b = np.asarray(c.beta, dtype=float)
        nz = np.nonzero(np.abs(b) > CUT_EPS)[0]
        expr = LinExpr()
        expr.reserve(nz.size + max(1, self._active_k))
        if g < 0:
            for i in range(self._active_k):
                expr.addTerm(self._thetas[i], float(self._theta_weights[i]))
        else:
            th = self._ensure_theta(g)
            expr.addTerm(th, 1.0)
        if nz.size:
            expr.addTerms([self.x_out[j] for j in nz], -b[nz])
        row = self.model.addConstr(expr >= float(c.alpha),
                                   name=f"cut_{self._cut_seq}")
        self._cut_seq += 1
        self._cut_rows.append(row)
        self._cut_uids[c.uid] = row
        return row

    def assemble(self, cuts_next, key=None, *, active_k=None,
                 weights=None) -> "StageSubproblem":
        """把未来成本割拼装到 base 上；支持 (alpha,beta,groups)。"""
        ak = 1 if active_k is None else int(active_k)
        if weights is None:
            w = (np.array([1.0]) if ak == 1
                 else np.full(ak, 1.0 / ak))
        else:
            w = np.asarray(weights, dtype=float).ravel()
        groups = None
        if cuts_next is not None and len(cuts_next) >= 3:
            alpha, beta, groups = cuts_next[0], cuts_next[1], cuts_next[2]
            groups = np.asarray(groups, dtype=int).ravel()
            if active_k is None:
                ak = int(groups.max()) + 1 if groups.size else 1
                w = (np.array([1.0]) if ak == 1
                     else np.full(ak, 1.0 / ak))
        elif cuts_next is not None:
            alpha, beta = cuts_next[0], cuts_next[1]
        else:
            alpha, beta = np.zeros(0), np.zeros((0, self.layout.dim))
        ckey = (key, ak, tuple(np.round(w, 15)))
        if key is not None and ckey == self._cut_key:
            return self
        m = self.model
        if self._cut_rows:
            m.remove(list(self._cut_rows))
            self._cut_rows = []
        self._install_theta(ak, w)
        if not alpha.size:
            self._pin_thetas()
        if alpha.size:
            if groups is None:
                groups = np.zeros(alpha.size, dtype=int)
            if groups.size != alpha.size:
                raise ValueError(f"groups 长度 {groups.size} != cuts {alpha.size}")
            if np.any(groups < -1) or np.any(groups >= ak):
                raise ValueError(f"cut group 超出 [-1,{ak-1}]")
            for i in range(len(alpha)):
                b = beta[i]
                nz = np.nonzero(np.abs(b) > CUT_EPS)[0]
                expr = LinExpr()
                expr.reserve(nz.size + max(1, ak))
                g = int(groups[i])
                if g < 0:
                    for k in range(ak):
                        expr.addTerm(self._thetas[k], float(w[k]))
                else:
                    expr.addTerm(self._thetas[g], 1.0)
                if nz.size:
                    expr.addTerms([self.x_out[j] for j in nz], -b[nz])
                self._cut_rows.append(m.addConstr(
                    expr >= float(alpha[i]), name=f"cut_{i}"))
        self._cut_key = ckey
        return self

    def set_cuts(self, cuts, key=None, *, active_k=None,
                 weights=None) -> "StageSubproblem":
        """用带 uid 的 Cut 列表整体设置割集。"""
        m = self.model
        if self._cut_rows:
            m.remove(list(self._cut_rows))
        self._cut_rows = []
        self._cut_uids = {}
        if active_k is None:
            gmax = max((int(getattr(c, "group", 0)) for c in cuts), default=0)
            ak = gmax + 1 if cuts else 1
        else:
            ak = int(active_k)
        if weights is None:
            w = (np.array([1.0]) if ak == 1
                 else np.full(ak, 1.0 / ak))
        else:
            w = np.asarray(weights, dtype=float).ravel()
        self._install_theta(ak, w)
        if not cuts:
            self._pin_thetas()
        for c in cuts:
            self._add_cut_row(c)
        self._cut_key = (key, ak, tuple(np.round(w, 15)))
        return self

    def append_cuts(self, cuts) -> "StageSubproblem":
        """只追加带 uid 的割行，不删除已有行。"""
        if not cuts:
            return self
        if not self._cut_rows:
            if self._active_k <= 0:
                self._active_k = 1
            self._install_theta(self._active_k,
                                self._theta_weights[:self._active_k]
                                if self._theta_weights.size else np.array([1.0]))
        for c in cuts:
            self._add_cut_row(c)
        self._cut_key = None
        return self

    def remove_cuts(self, uids) -> int:
        """按 uid 删除割行；返回实际删除数。"""
        rows = []
        for uid in uids:
            row = self._cut_uids.pop(uid, None)
            if row is not None:
                rows.append(row)
        if rows:
            self.model.remove(rows)
        self._cut_rows = list(self._cut_uids.values())
        if not self._cut_rows:
            self._pin_thetas()
        self._cut_key = None
        return len(rows)

    # ---------------------------------------------------------------- 改参数
    def set_state(self, x, *, require_int: bool = False) -> "StageSubproblem":
        """锁状态：所有 x_in 的变量界。

        Tier 1 只对 I/o/q 掩码要求整数；n 块可为小数。`require_int=False`
        仅用于 LP 松弛/割有效性诊断，生产前向必须为 True。
        """
        Ly = self.layout
        v = np.asarray(x, dtype=float).ravel().copy()
        if v.size != Ly.dim:
            raise ValueError(f"状态维度 {v.size} ≠ {Ly.dim}")
        if require_int and self.integer_enabled:
            vals = v[self.int_indices]
            iv = np.rint(vals)
            dev = float(np.max(np.abs(vals - iv))) if vals.size else 0.0
            if dev > max(self.int_tol, 1e-6):
                j = int(self.int_indices[int(np.argmax(np.abs(vals - iv)))])
                raise ValueError(
                    f"状态分量 {j} 不是整数：{v[j]:.12g}（偏差 {dev:.3e}）")
            v[self.int_indices] = iv
        ub = Ly.upper(self.prob_data)
        lo = np.minimum(np.maximum(v, 0.0), ub)
        off = np.abs(v - lo) > 1e-3
        if off.any():
            bad = int(np.argmax(off))
            raise ValueError(f"状态分量 {bad} 试验值 {v[bad]} 越界 [0, {ub[bad]}]")
        m = self.model
        m.setInfo(COPT.Info.LB, self.x_in, [float(t) for t in lo])
        m.setInfo(COPT.Info.UB, self.x_in, [float(t) for t in lo])
        if self._pin_map:
            js = list(self._pin_map)
            m.setInfo(COPT.Info.LB, [self.x_out[j] for j in js],
                      [float(lo[j]) for j in js])
            m.setInfo(COPT.Info.UB, [self.x_out[j] for j in js],
                      [float(lo[j]) for j in js])
        self._state_vec = lo
        return self

    def _set_failure_rounding(self, theta):
        ly = self.layout
        if np.any(theta[:, :-1, -1]):
            raise ValueError("Directional failure rounding requires failures only from the last running grade")
        rates = tuple(theta[:, -1, -1])
        if rates == self._failure_rates:
            return
        m = self.model
        if self._failure_rounding_rows:
            rows, variables = self._failure_rounding_rows
            m.remove(rows)
            if variables:
                m.remove(variables)
        rows, variables = [], []
        round_failure = np.ceil if self.prob_data.ceil_failure else np.floor
        for r, rate in enumerate(rates):
            cap = int(self.prob_data.N[r])
            counts = round_failure(rate * np.arange(cap + 1)).astype(int)
            thresholds = np.searchsorted(counts, np.arange(1, counts[-1] + 1))
            failure = self.N[r][-1][-1]
            health = self.x_in[ly.ix_n(r, ly.G - 1)]
            flags = [m.addVar(vtype=COPT.BINARY, name=f"failure_step_{r}_{k}")
                     for k in range(len(thresholds))]
            variables.extend(flags)
            if not flags:
                rows.append(m.addConstr(failure == 0))
                continue
            # Ordered flags select one interval of integer health counts.
            edges = np.r_[0, thresholds, cap + 1]
            rows.extend(m.addConstr(a >= b) for a, b in zip(flags, flags[1:]))
            rows.append(m.addConstr(failure == quicksum(flags)))
            health_lo = quicksum(int(w) * z for w, z in zip(np.diff(edges[:-1]), flags))
            health_hi = int(edges[1] - 1) + quicksum(
                int(w) * z for w, z in zip(np.diff(edges[1:]), flags))
            rows.append(m.addConstr(health >= health_lo, name=f"failure_health_lo_{r}"))
            rows.append(m.addConstr(health <= health_hi, name=f"failure_health_hi_{r}"))
            for sense in ("lo", "hi"):
                self._note_state(f"failure_health_{sense}_{r}", [(ly.ix_n(r, ly.G - 1), 1.0)])
        self._failure_rounding_rows = rows, variables
        self._failure_rates = rates

    def set_scene(self, scene) -> "StageSubproblem":
        """按场景把 Θ 写入 Ndef 行的系数：N - Θ n_in = 0。

        Θ 只作 n_in 的系数；右端为 0。Θ=0 的结构零也显式 setCoeff(0)。
        """
        if self.is_virtual:
            return self
        if self._state_vec is None:
            raise RuntimeError("set_scene 之前必须先 set_state")
        Ly = self.layout
        th = np.asarray(scene[1], dtype=float)
        if th.shape != (Ly.N_R, Ly.G, Ly.G + 1):
            raise ValueError(f"Θ 形状 {th.shape} ≠ {(Ly.N_R, Ly.G, Ly.G + 1)}")
        m = self.model
        if self.tier2:
            if self._directional_failure_rounding:
                self._set_failure_rounding(th)
            ct = tail_cdf(th)
            for r in range(Ly.N_R):
                for i in range(Ly.G):
                    j = Ly.ix_n(r, i)
                    for jj in range(i + 1, Ly.G + 1):
                        c = float(ct[r, i, jj])
                        row = self._tail_rows[(r, i, jj)]
                        m.setCoeff(row, self.x_in[j], -c)
                        vec = np.zeros(Ly.dim)
                        vec[j] = c
                        self._state_coeff[f"Tail_{r}_{i}_{jj}"] = vec
        else:
            for r in range(Ly.N_R):
                for i in range(Ly.G):
                    j = Ly.ix_n(r, i)
                    for jj in range(i, Ly.G + 1):
                        c = float(th[r, i, jj])
                        m.setCoeff(self._link_rows[(r, i, jj)], self.x_in[j], -c)
                        vec = np.zeros(Ly.dim)
                        vec[j] = c
                        self._state_coeff[f"Ndef_{r}_{i}_{jj}"] = vec
        self._scene = scene
        return self

    def set_point(self, x, scene, *, require_int: bool = False) -> "StageSubproblem":
        self.set_state(x, require_int=require_int)
        self.set_scene(scene)
        return self

    # ---------------------------------------------------------------- 求解
    def solve_mip(self, start=None) -> "StageSubproblem":
        if start is not None:
            try:
                vars_ = list(self.model.getVars())
                vals = [float(v) for v in np.asarray(start, dtype=float).ravel()]
                if len(vals) == len(vars_) and np.all(np.isfinite(vals)):
                    self.model.setMipStart(vars_, vals)
                    self.model.loadMipStart()
            except Exception:
                pass
        self._obj = ce.solve(self.model, mip=True)
        self._last_mip = True
        return self

    def solve_forward(self) -> "StageSubproblem":
        """前向策略：整数模式用 MIP，否则 LP。后向从不调用它。"""
        return self.solve_mip() if self.integer_enabled else self.solve_lp()

    def qperturb_step(self, x, scene, *, rng=None):
        """先解 base 前向问题，扰动 q 后固定 q 重解（旧启发式）。"""
        if self.is_virtual:
            raise RuntimeError("虚拟首阶段不走 q 扰动启发式")
        return qperturb_stage(self, x, scene, rng=rng)

    def heuristic_step(self, x, scene, *, stage_t=None, cuts_next=None,
                       rng=None):
        """SA 构造本阶段可行决策；不调用 LP/MIP。预期不可行返回 None。"""
        if self.is_virtual:
            raise RuntimeError("虚拟首阶段不走 SA 启发式")
        try:
            return forward_heuristic_step(
                prob=self.prob_data,
                t=int(self.t if stage_t is None else stage_t),
                x=x, scene=scene, cfg=self.cfg,
                cuts_next=cuts_next, rng=rng)
        except HeuristicInfeasible:
            return None

    def solve_lp(self) -> "StageSubproblem":
        if not self.is_virtual and self._scene is None:
            raise RuntimeError(f"stage {self.t}: 求解前未 set_scene")
        self._obj = ce.solve(self.model, mip=False)
        self._last_mip = False
        return self

    def solve_lb_mip(self) -> float:
        """阶段 0 的整数主问题下界。

        `auto_strict`：只有 MIP 证到最优（BestObj≈BestBnd）才读 BestObj；
        否则读 BestBnd。两者都是最小化问题的合法下界，绝不把未证 incumbent
        当 LB。
        """
        if not self.is_virtual:
            raise RuntimeError("solve_lb_mip 只用于阶段 0")
        info = ce.solve_bound(
            self.model,
            time_limit=float(getattr(self.cfg, "lb_time_limit", 60.0)),
            rel_gap=float(getattr(self.cfg, "lb_rel_gap", 1e-9)),
            abs_gap=float(getattr(self.cfg, "abs_gap", 1e-6)),
            value="auto_strict", exact_tol=1e-9, return_info=True)
        self._last_mip = True
        b = None if info is None else info.get("value")
        if b is None:
            raise RuntimeError("阶段 0 MIP 没有返回合法下界")
        return float(b)

    def solve_lift(self, pi, *, time_limit: float, rel_gap: float,
                   abs_gap: float = 0.0, safety_margin: float = 1e-6,
                   value: str = "exact",
                   warm_values=None, warm_source: str = "lp",
                   release_integrality: bool = False) -> float | None:
        """固定 LP 斜率 pi 的 Lagrangian 整数截距（Strengthened Benders）。

        解 min_{x_in free, integer} [f(z) - pi·x_in]；只临时释放 x_in 并
        把 x_in 的目标系数从 c_s 改为 c_s-pi。

        value="exact"：对标 SDDP.jl StrengthenedConicDuality，MIP 必须
        BestObj≈BestBnd 才接受；否则返回 None，调用方回退 LP 割。
        value="best_bnd"：超时也可用 BestBnd（合法但可能较弱），由调用方
        与 LP 割取 max；仅用于训练提速/诊断。
        """
        if self.is_virtual:
            raise RuntimeError("solve_lift 只用于真实阶段")
        if self._active_k > 1:
            raise RuntimeError("多割阶段不支持单 theta cut lift")
        if self._state_vec is None or self._scene is None:
            raise RuntimeError("solve_lift 前必须 set_state 和 set_scene")
        if value not in ("exact", "best_bnd", "best_obj"):
            raise ValueError(f"未知 lift value={value!r}")
        pi = np.asarray(pi, dtype=float).ravel()
        if pi.size != self.layout.dim:
            raise ValueError(f"pi 维度 {pi.size} ≠ {self.layout.dim}")
        m = self.model
        xbar = np.asarray(self._state_vec, dtype=float).copy()
        ub = np.asarray(self.layout.upper(self.prob_data), dtype=float)
        cs = self.state_cost()
        xin = self.x_in
        # 起点：默认当前 LP/MIP 解；也可由调用方给上一轮 lift 解等。
        all_vars = list(m.getVars())
        all_vals = ce.values(m, all_vars)
        old_types = [v.getType() for v in xin]
        start_ok = False
        start = None
        if warm_values is not None:
            wv = np.asarray(warm_values, dtype=float).ravel()
            if wv.size == len(all_vars) and np.all(np.isfinite(wv)):
                start = [float(v) for v in wv]
        if start is None and warm_source == "rounded_lp":
            start = [float(v) for v in all_vals]
            for i, var in enumerate(all_vars):
                if var.getType() != COPT.CONTINUOUS:
                    start[i] = float(round(start[i]))
        if start is None:
            start = [float(v) for v in all_vals]
        info = None
        try:
            if release_integrality:
                m.setVarType(xin, [COPT.CONTINUOUS] * self.layout.dim)
            m.setInfo(COPT.Info.LB, xin, [0.0] * self.layout.dim)
            m.setInfo(COPT.Info.UB, xin, [float(v) for v in ub])
            m.setInfo(COPT.Info.Obj, xin,
                      [float(cs[j] - pi[j]) for j in range(self.layout.dim)])
            try:
                m.setMipStart(all_vars, start)
                m.loadMipStart()
                start_ok = True
            except Exception:
                start_ok = False
            # exact 口径必须关掉相对 gap；否则 objective_value 仍可能是 incumbent。
            if value == "exact":
                lg, ag = 0.0, 0.0
            else:
                lg, ag = float(rel_gap), float(abs_gap)
            info = ce.solve_bound(
                m, time_limit=float(time_limit), rel_gap=lg,
                abs_gap=ag,
                restore_rel_gap=float(getattr(self.cfg, "mip_rel_gap", 1e-3)),
                restore_abs_gap=float(getattr(self.cfg, "abs_gap", 1e-6)),
                value=str(value), exact_tol=1e-9, return_info=True)
            self._last_mip = True
            try:
                self._last_lift_values = tuple(
                    float(v) for v in ce.values(m, all_vars))
                self._last_lift_xin = np.asarray(
                    ce.values(m, xin), dtype=float).copy()
            except Exception:
                self._last_lift_values = None
                self._last_lift_xin = None
        finally:
            if info is not None:
                info["warm_source"] = str(warm_source)
                info["warm_used"] = bool(warm_values is not None)
                info["start_ok"] = bool(start_ok)
            self._last_lift_info = info
            m.setInfo(COPT.Info.LB, xin, [float(v) for v in xbar])
            m.setInfo(COPT.Info.UB, xin, [float(v) for v in xbar])
            m.setInfo(COPT.Info.Obj, xin,
                      [float(v) for v in cs])
            if release_integrality:
                m.setVarType(xin, old_types)
        b = None if info is None else info.get("value")
        if b is None:
            return None
        return float(b) - float(safety_margin)

    def last_lift_values(self):
        """上一次 solve_lift 的解向量（与 getVars() 同序）；不可用返回 None。"""
        return self._last_lift_values

    def last_lift_xin(self):
        """上一次 solve_lift 的释放状态 x_in 取值；不可用返回 None。"""
        return self._last_lift_xin

    def solution_values(self):
        """当前模型求解结果的完整变量向量（getVars 同序）。"""
        return tuple(float(v) for v in ce.values(
            self.model, list(self.model.getVars())))

    def rounded_solution_values(self):
        """当前解，整数变量四舍五入；用于 LP-round 热启动。"""
        vars_ = list(self.model.getVars())
        vals = [float(v) for v in ce.values(self.model, vars_)]
        for i, var in enumerate(vars_):
            if var.getType() != COPT.CONTINUOUS:
                vals[i] = float(round(vals[i]))
        return tuple(vals)

    @property
    def last_lift_info(self):
        return self._last_lift_info

    @property
    def obj(self) -> float:
        if self._obj is None:
            raise RuntimeError(f"stage {self.t}：尚未求解")
        return float(self._obj)

    def theta_value(self) -> float:
        if not self._thetas:
            return 0.0
        vals = np.asarray(ce.values(self.model, self._thetas), dtype=float)
        return float(np.dot(self._theta_weights, vals))

    def stage_cost(self) -> float:
        """本期真实成本（不含 theta）。"""
        return self.obj - self.theta_value()

    def _snap_int_values(self, vals, label: str) -> np.ndarray:
        a = np.asarray(vals, dtype=float)
        iv = np.rint(a)
        dev = float(np.max(np.abs(a - iv))) if a.size else 0.0
        if dev > max(self.int_tol, 1e-6):
            raise RuntimeError(
                f"stage {self.t}: {label} 含非整数 {dev:.3e}（> IntTol）")
        return iv

    def out_state_vector(self) -> np.ndarray:
        """期末状态。虚拟阶段被钉住的分量用期初值。

        Tier 1 整数模式：I/o/q 精确吸附为整数并审计；n 仍按
        round_repair_n 处理（n 不声明整数）。LP 模式行为不变。
        """
        out = np.asarray(ce.values(self.model, self.x_out), dtype=float)
        if self._pin_map:
            for j in self._pin_map:
                out[j] = self._state_vec[j]
        Ly = self.layout
        if self.integer_enabled:
            out[self.int_indices] = self._snap_int_values(
                out[self.int_indices], "x_out")
            if not self.is_virtual:
                se = np.asarray(ce.values(self.model, self.S_end), dtype=float)
                self._snap_int_values(se, "S_end")
        n = out[Ly.off_n:Ly.off_n + Ly.n_n].reshape(Ly.N_R, Ly.G)
        if self.tier2 and self.integer_enabled:
            # Tier 2 的 n 由整数 N 的列和给出；不再做分数 round/repair。
            n = np.rint(n)
            excess = n.sum(axis=1) - self.prob_data.N
            if np.any(excess > float(self.prob_data.fleet_tol) + 1e-9):
                r = int(np.argmax(excess))
                raise RuntimeError(
                    f"stage {self.t}: 仓库 {r+1} 期末 Σn 超机队 "
                    f"{excess[r]:.3e} > fleet_tol={self.prob_data.fleet_tol:g}")
            out[Ly.off_n:Ly.off_n + Ly.n_n] = n.ravel()
        else:
            try:
                n_fixed = round_repair_n(
                    n, self.prob_data.N,
                    self.prob_data.state_round_digits,
                    self.prob_data.state_repair_tol)
            except ValueError as exc:
                raise RuntimeError(f"stage {self.t}: {exc}") from exc
            out[Ly.off_n:Ly.off_n + Ly.n_n] = n_fixed.ravel()
        return out

    def decision_values(self) -> dict:
        """仿真记录用的决策快照；整数模式下对物流决策精确吸附。"""
        Ly = self.layout

        def dec(vals, label):
            a = np.asarray(vals, dtype=float)
            if self.integer_enabled and self._last_mip:
                a = self._snap_int_values(a, label)
            return a

        out = {"q": [float(v) for v in dec(
                   ce.values(self.model, self.x_out[Ly.q_slice()]), "q")],
               "I_out": [float(v) for v in dec(
                   ce.values(self.model, self.x_out[:Ly.n_I]), "I_out")],
               "theta": self.theta_value()}
        if self.is_virtual:
            return out
        n_in = Ly.n(self._state_vec)
        n_out = Ly.n(self.out_state_vector())
        out.update({
            "taup": [float(v) for v in dec(ce.values(self.model, self.taup), "taup")],
            "taum": [float(v) for v in dec(ce.values(self.model, self.taum), "taum")],
            "S_end": [float(v) for v in dec(ce.values(self.model, self.S_end), "S_end")],
            "y": [[float(v) for v in dec(ce.values(self.model, row), "y")]
                  for row in self.y],
            "n_out": n_out.tolist(),
        })
        Nmat = np.zeros((Ly.N_R, Ly.G, Ly.G + 1), dtype=float)
        for r in range(Ly.N_R):
            for i in range(Ly.G):
                for j in range(i, Ly.G + 1):
                    val = float(ce.values(self.model, self.N[r][i][j]))
                    if self.tier2 and self.integer_enabled and self._last_mip:
                        val = float(self._snap_int_values([val], "N")[0])
                    Nmat[r, i, j] = val
        if self.tier2:
            out["N"] = Nmat.tolist()
        # 失效/待修诊断；Tier 2 的 N 来自整数转移，F 自动整数。
        F_new = [float(Nmat[r, :, Ly.G].sum()) for r in range(Ly.N_R)]
        W_in = [float(self.prob_data.N[r] - n_in[r].sum()) for r in range(Ly.N_R)]
        W_out = [float(self.prob_data.N[r] - n_out[r].sum()) for r in range(Ly.N_R)]
        out["F_new"] = F_new
        out["W_in"] = W_in
        out["W_out"] = W_out
        return out

    # ------------------------------------------------------- 对偶（割的斜率）
    def gradient(self, method: str = "dj") -> np.ndarray:
        """∂Q/∂x̄。dj 为生产路径；duals 为交叉验证。"""
        if method == "dj":
            if self._last_mip:
                raise RuntimeError(f"stage {self.t}：MIP 下取不到既约成本，请先 solve_lp")
            return np.asarray(ce.redcosts(self.model, self.x_in), dtype=float)
        if method == "duals":
            g = self.state_cost().copy()
            for name, a_c in self._state_coeff.items():
                pi = float(self.model.getInfo(COPT.Info.Dual, [self._row(name)])[0])
                g += a_c * pi
            return g
        raise ValueError(f"未知 method: {method}")

    def _row(self, name):
        if name not in self._rows:
            self._rows[name] = self.model.getConstrByName(name)
        return self._rows[name]

    def state_cost(self) -> np.ndarray:
        """状态在目标里的系数 c_s（q_in 的 C、I_in 的 h/2、n_in 的 −Cs）。"""
        Ly = self.layout
        c = np.zeros(Ly.dim)
        c[Ly.off_I:Ly.off_I + Ly.n_I] = self.prob_data.h / 2.0
        c[Ly.off_q:Ly.off_q + Ly.n_q] = self.prob_data.C
        c[Ly.off_n:Ly.off_n + Ly.n_n] = -self.prob_data.Cs
        return c

    def state_coeff(self) -> dict:
        return self._state_coeff

    def free(self) -> None:
        ce.close_model(self.model)
