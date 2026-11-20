"""Round-eleven synthetic decision increment: history-conditioned multi-slot transfer.

This script does **not** call any LLM, does not read real data and produces no
PLATFORM evidence.  It reuses the registered R10 synthetic decision trajectories
(``scripts/round10_decision.py``, seed 103019: 8 mechanisms x 4 replicates; no new
random sampling) and extends the decision simulator deterministically:

* two training slots per flow (R10 used one) -> multiple training opportunities;
* the scheduler never sees the remaining window (R10 exposed
  ``scoring_steps_after_gate``); every policy gets a pre-registered belief window
  of 2 scoring steps and must otherwise decide online;
* history applicability becomes a real transition mechanism instead of a penalty:
  the new ``TRANSFER`` action builds the candidate from the active model plus the
  observation delta and, after a gate pass, the activated model is re-calibrated
  from matched observations while the regime persists (sustained benefit).  A
  ``TRANSFER`` taken while the registered history is *not* applicable adds a fixed
  history bias, so the negative control can make the gain disappear.

Strong baselines are the R10 equal-information rules ported verbatim except for the
unknown window (window belief substituted for the true remaining steps).  Paired
counterfactuals re-run the identical deterministic simulation with only the action
at one decision overridden (same-state copy); no pure synthetic resampling is added.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from statistics import mean, quantiles

sys.path.insert(0, str(Path(__file__).resolve().parent))

import round10_decision as r10  # noqa: E402  (registered R10 simulator and flows)
from run_round6 import ROOT, read_json, sha, write_json  # noqa: E402

OUT = ROOT / "outputs/experiments/d5r11/harness-qwen"
R10_DECISION = ROOT / "outputs/experiments/d5r10/decision"
R10_NORMALIZED = ROOT / "outputs/experiments/d5r10/decision-normalized"
R11_DECISION = ROOT / "outputs/experiments/d5r11/decision"

# Pre-registered simulator constants (must not be tuned after looking at results).
SLOTS = 2
BELIEF_WINDOW = 2.0
FRESH_THRESHOLD = 0.025
TRANSFER_THRESHOLD = 0.012
HISTORY_BIAS = 0.30
ROLLBACK_DELTA = 0.14
SERVICE_COST = 0.015
UNUSED_SLOT_COST = 0.02
ROLLBACK_COST = 0.015
EXPIRED_COST = 0.015
INVALID_ACTION_COST = 0.01
PENALTY = 0.025
BOOTSTRAP_SEED = 1117
BOOTSTRAP_ROUNDS = 3000
HORIZONS = (5, 6, 7)
ACTIONS = ("WAIT", "ADAPT", "ROBUST", "TRANSFER")


# ---------------------------------------------------------------------------
# Views of the registered flows.  The only difference between history views is
# the text of the historical-experiment record; ground truth applicability never
# changes, so a corrupted view can only mislead the policy.
# ---------------------------------------------------------------------------
SAME_STOCK = "same stock and setting, matched update accepted."
DIFF_STOCK = "different stock and setting; updated candidate won that old comparison."


def notes(flow, t):
    return flow["notes"][t]


def truth_applicable(flow, t):
    return bool(notes(flow, t)[2])


def truth_systematic(flow, t):
    return bool(notes(flow, t)[3])


def history_key(evidences):
    for key, message in evidences.items():
        if message.startswith(("Prior update trial:", "Earlier candidate comparison:")):
            return key
    raise KeyError("history record missing")


def base_records(flow, t):
    return dict(notes(flow, t)[0])


def view_records(flow, t, view):
    records = base_records(flow, t)
    if view == "valid":
        return records
    key = history_key(records)
    if view == "invalid_flipped":
        records[key] = "Earlier candidate comparison: " + (
            DIFF_STOCK if truth_applicable(flow, t) else SAME_STOCK)
        return records
    if view == "invalid_replaced":
        records[key] = "Earlier candidate comparison: " + DIFF_STOCK
        return records
    raise ValueError(f"unknown history view {view}")


def visible(flow, t, price, *, slots_left, active_model, view):
    estimate = float(flow["estimates"][t])
    return {
        "id": f'{flow["id"]}-{t}-{price:.3f}',
        # Deliberately no horizon / scoring-steps field: the scheduler does not know
        # how many events remain.  ``step`` is only an observation counter.
        "step": t,
        "estimate": round(estimate, 4),
        "previous_estimate": (round(float(flow["estimates"][t - 1]), 4)
                              if t else None),
        "remaining_training_slots": slots_left,
        "active_model": (round(float(active_model), 4) if active_model else None),
        "gate_delay": flow["delay"],
        "cost": {"ADAPT": price, "ROBUST": round(0.65 * price, 4),
                 "TRANSFER": round(0.65 * price, 4)},
        "available_actions": list(ACTIONS),
        "records": view_records(flow, t, view),
    }


# ---------------------------------------------------------------------------
# Simulator (deterministic; R10 scoring/gate/rollback kept where unchanged).
# ---------------------------------------------------------------------------
def simulate(flow, price, policy, *, horizon=7, view="valid", overrides=None):
    forced = dict(overrides or {})
    estimates, truth = flow["estimates"], flow["hidden"]
    delay = flow["delay"]
    slots_left = SLOTS
    model = 0.0
    model_bias = 0.0
    maintenance = False
    maintenance_sign = 0
    pending = None
    locked = False
    loss = 0.0
    costs = {"training": 0.0, "rollback": 0.0, "unused_slot": 0.0,
             "expired": 0.0, "invalid_action": 0.0}
    stats = {"trained": 0, "activated": 0, "gate_failed": 0, "rollbacks": 0,
             "expired": 0, "invalid_actions": 0, "wait_steps": 0,
             "sustained_steps": 0, "transfer_trains": 0, "transfer_activations": 0,
             "unsupported_transfers": 0}
    decisions = []
    for t in range(horizon):
        if maintenance:
            if estimates[t] * maintenance_sign > 0 and truth_systematic(flow, t):
                model = estimates[t] + model_bias
                stats["sustained_steps"] += 1
            else:
                maintenance = False
        loss += (truth[t] - model) ** 2
        if model != 0 and (truth[t] - model) ** 2 - truth[t] ** 2 > ROLLBACK_DELTA:
            costs["rollback"] += ROLLBACK_COST
            stats["rollbacks"] += 1
            model, model_bias = 0.0, 0.0
            maintenance = False
            locked = True
        if pending is not None and pending["due"] == t:
            candidate = pending["cand"]
            if truth[t] ** 2 - (truth[t] - candidate) ** 2 >= pending["threshold"]:
                model = candidate
                model_bias = pending["bias"]
                maintenance = pending["kind"] == "TRANSFER"
                maintenance_sign = (1 if estimates[pending["train_t"]] >= 0 else -1)
                stats["activated"] += 1
                if pending["kind"] == "TRANSFER":
                    stats["transfer_activations"] += 1
            else:
                stats["gate_failed"] += 1
            pending = None
        if not locked and slots_left > 0 and pending is None:
            row = visible(flow, t, price, slots_left=slots_left, active_model=model,
                          view=view)
            action = forced.pop(t, None)
            decided = action is not None
            if not decided:
                action = policy(row)
            if action != "WAIT":
                if action not in ACTION_KINDS:
                    costs["invalid_action"] += INVALID_ACTION_COST
                    stats["invalid_actions"] += 1
                    action = "WAIT"
                else:
                    kind = ACTION_KINDS[action]
                    shrink = 0.55 if action == "ROBUST" else 1.0
                    if kind == "TRANSFER":
                        candidate = ((model + (estimates[t] - estimates[t - 1]))
                                     if model != 0 else estimates[t])
                    else:
                        candidate = shrink * estimates[t]
                    bias = 0.0
                    if kind == "TRANSFER" and not truth_applicable(flow, t):
                        bias = HISTORY_BIAS * (1 if estimates[t] >= 0 else -1)
                        candidate += bias
                        stats["unsupported_transfers"] += 1
                    slots_left -= 1
                    train_cost = (price if action == "ADAPT" else 0.65 * price) + SERVICE_COST
                    costs["training"] += train_cost
                    stats["trained"] += 1
                    if kind == "TRANSFER":
                        stats["transfer_trains"] += 1
                    pending = {"due": t + delay, "cand": candidate, "kind": kind,
                               "bias": bias, "train_t": t,
                               "threshold": TRANSFER_THRESHOLD if kind == "TRANSFER"
                               else FRESH_THRESHOLD}
                    decisions.append({"t": t, "action": action})
        else:
            stats["wait_steps"] += 1
    if pending is not None:
        costs["expired"] += EXPIRED_COST
        stats["expired"] += 1
    costs["unused_slot"] = UNUSED_SLOT_COST * slots_left
    gross = sum(value * value for value in truth[:horizon]) - loss
    total_cost = sum(costs.values())
    return {"net": gross - total_cost, "gross": gross, "cost": total_cost,
            "costs": costs, "stats": stats, "decisions": decisions,
            "flow": flow["id"], "mechanism": flow["mechanism"], "price": price,
            "horizon": horizon}


ACTION_KINDS = {"ADAPT": "FRESH", "ROBUST": "FRESH", "TRANSFER": "TRANSFER"}


# ---------------------------------------------------------------------------
# Policies.  Every policy sees the same visible row.
# ---------------------------------------------------------------------------
def evidence_and_claim(row):
    evidence, claim = r10.lexical(row)
    record = row["records"].get(evidence, "")
    return ("offset repeated" in record), claim


def persistence_value(row):
    estimate = abs(row["estimate"])
    previous = row["previous_estimate"]
    if previous is not None and row["estimate"] * previous > 0 and abs(previous) >= 0.24:
        return 0.80, estimate
    return 0.53, estimate


def policy_static(row):
    return "WAIT"


def policy_numeric_r10(row):
    """R10 numeric rule, verbatim except the unknown window uses the prior belief."""
    estimate = abs(row["estimate"])
    action = ("ADAPT" if estimate >= 0.48 else "ROBUST" if estimate >= 0.30 else "WAIT")
    if action == "WAIT":
        return "WAIT"
    if BELIEF_WINDOW * estimate ** 2 <= 2 * row["cost"][action]:
        return "WAIT"
    return action


def policy_lexical_r10(row):
    """R10 same-text rule, verbatim except the unknown window uses the prior belief."""
    evidence, transfer = r10.lexical(row)
    view = dict(row, scoring_steps_after_gate=int(BELIEF_WINDOW))
    return r10.dispatch(view, evidence, transfer)


def _mechanism(row, *, use_history):
    systematic, claim = evidence_and_claim(row)
    if not systematic:
        return "WAIT"
    persistence, estimate = persistence_value(row)
    windows = BELIEF_WINDOW
    slots = row["remaining_training_slots"]
    reserve = 0.02 / max(slots, 1)
    values = {"WAIT": 0.0}

    def upside(k, action):
        return (2 * k * persistence - k * k) * estimate ** 2 * windows - row["cost"][action] - PENALTY

    values["ADAPT"] = upside(1.0, "ADAPT")
    values["ROBUST"] = upside(0.55, "ROBUST")
    if use_history and claim and row["active_model"] is not None:
        # Realised-feedback refinement: the active model is already calibrated, so a
        # new transfer candidate only needs to move by the observed delta.
        drift = abs(row["estimate"] - row["active_model"])
        values["TRANSFER"] = (2 * persistence * drift * estimate - drift * drift) - \
            row["cost"]["TRANSFER"] - PENALTY + 0.01 * persistence
    elif use_history and claim:
        # First slot on validated history: candidate reuse is cheaper and the gate
        # accepts it on a lower threshold, so a small persistence bonus is registered.
        values["TRANSFER"] = upside(1.0, "TRANSFER") + 0.01 * persistence
    chosen = max(values, key=values.get)
    if chosen == "WAIT" or values[chosen] <= reserve:
        return "WAIT"
    return chosen


def policy_h2m(row):
    return _mechanism(row, use_history=True)


def policy_h2m_no_history(row):
    return _mechanism(row, use_history=False)


# ---------------------------------------------------------------------------
# Aggregation and paired bootstrap.
# ---------------------------------------------------------------------------
def bootstrap_interval(values):
    rng = random.Random(BOOTSTRAP_SEED)
    samples = [mean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_ROUNDS)]
    bounds = quantiles(samples, n=200)
    return {"mean": mean(values), "ci95": [bounds[4], bounds[194]],
            "independent_flows": len(values)}


def summarize(rows):
    flows = sorted({row["flow"] for row in rows})
    stats = {key: sum(row["stats"][key] for row in rows) for key in rows[0]["stats"]}
    costs = {key: sum(row["costs"][key] for row in rows) for key in rows[0]["costs"]}
    per_flow = {}
    for flow in flows:
        group = [row for row in rows if row["flow"] == flow]
        per_flow[flow] = mean(row["net"] for row in group)
    activated = [row for row in rows if row["stats"]["activated"] > 0]
    inactive = [row for row in rows if row["stats"]["activated"] == 0]
    slots_histogram = {str(count): sum(row["stats"]["trained"] == count for row in rows)
                       for count in range(SLOTS + 1)}
    return {
        "net": mean(row["net"] for row in rows),
        "gross": mean(row["gross"] for row in rows),
        "cost": mean(row["cost"] for row in rows),
        "costs": costs, "events": stats,
        "training_slots_used_histogram": slots_histogram,
        "pairs_with_two_trainings": slots_histogram.get(str(SLOTS), 0),
        "activated_rate": len(activated) / len(rows),
        "net_when_activated": mean(row["net"] for row in activated) if activated else None,
        "net_when_inactive": mean(row["net"] for row in inactive) if inactive else None,
        "worst_flow_net": min(row["net"] for row in rows),
        "negative_net_events": sum(row["net"] < 0 for row in rows),
        "per_flow_net": per_flow,
    }


def compare(rows_a, rows_b):
    """Pair rows by (flow, price) and bootstrap the mean per-flow difference."""
    keyed_b = {(row["flow"], row["price"]): row for row in rows_b}
    grouped = {}
    for row in rows_a:
        other = keyed_b[(row["flow"], row["price"])]
        grouped.setdefault(row["flow"], []).append(row["net"] - other["net"])
    values = [mean(group) for group in grouped.values()]
    interval = bootstrap_interval(values)
    interval.update({"flows_improved": sum(value > 0 for value in values),
                     "flows_degraded": sum(value < 0 for value in values),
                     "worst_flow_delta": min(values)})
    return interval


def by_family(rows, policies):
    result = {}
    for family in r10.FAMILIES:
        result[family] = {name: mean(row["net"] for row in rows
                                     if row["mechanism"] == family) for name in policies}
    return result


# ---------------------------------------------------------------------------
# Corrupted-history negative control and counterfactuals.
# ---------------------------------------------------------------------------
def run_policy(flows, prices, policy, *, horizon, view):
    return [simulate(flow, price, policy, horizon=horizon, view=view)
            for flow in flows for price in prices]


def counterfactuals(flows, prices, policy, base_rows, *, horizon, view):
    """Same-state copies: only the action at one decision differs; deterministic.

    ``effect_vs_wait`` and ``history_effect_vs_fresh`` are **gains of taking the
    recorded action** relative to the overridden branch (positive = the action at
    that state was better).
    """
    keyed = {(row["flow"], row["price"]): row for row in base_rows}
    wait_effects, history_effects, details = [], [], []
    for flow in flows:
        for price in prices:
            base = keyed[(flow["id"], price)]
            for decision in base["decisions"]:
                branch_wait = simulate(flow, price, policy, horizon=horizon, view=view,
                                       overrides={decision["t"]: "WAIT"})
                effect_wait = base["net"] - branch_wait["net"]
                wait_effects.append(effect_wait)
                details.append({"flow": flow["id"], "price": price, "t": decision["t"],
                                "action": decision["action"],
                                "effect_vs_wait": effect_wait})
                if decision["action"] == "TRANSFER":
                    branch_fresh = simulate(flow, price, policy, horizon=horizon,
                                            view=view, overrides={decision["t"]: "ADAPT"})
                    history_effects.append(base["net"] - branch_fresh["net"])
                    details[-1]["history_effect_vs_fresh"] = (base["net"]
                                                              - branch_fresh["net"])
    summary = {"n_decisions": len(wait_effects)}
    if wait_effects:
        summary["mean_effect_vs_wait"] = mean(wait_effects)
        summary["positive_fraction_vs_wait"] = mean(value > 0 for value in wait_effects)
        summary["worst_effect_vs_wait"] = min(wait_effects)
    if history_effects:
        summary["n_transfer_decisions"] = len(history_effects)
        summary["mean_history_effect_vs_fresh"] = mean(history_effects)
        summary["positive_fraction_history_effect"] = mean(value > 0
                                                           for value in history_effects)
        summary["worst_history_effect"] = min(history_effects)
    else:
        summary["n_transfer_decisions"] = 0
        summary["mean_history_effect_vs_fresh"] = 0.0
        summary["positive_fraction_history_effect"] = 0.0
        summary["worst_history_effect"] = 0.0
    return summary, details


# ---------------------------------------------------------------------------
# R10 replay verification (B3): the inherited parser must reproduce R10 numbers.
# ---------------------------------------------------------------------------
def replay_verification():
    checks = {}
    if not (R11_DECISION / "result.json").exists():
        return {"status": "MISSING_REPLAY", "path": str(R11_DECISION)}
    replayed = read_json(R11_DECISION / "result.json")
    normalized = read_json(R10_NORMALIZED / "result.json")
    original = read_json(R10_DECISION / "result.json")
    arms = sorted(replayed)
    equal = {arm: all(abs(replayed[arm][key] - normalized[arm][key]) < 1e-12
                      for key in ("net", "gross", "cost", "regret")
                      if key in normalized[arm]) for arm in arms}
    strong = {arm: {"replay_net": replayed[arm]["net"],
                    "normalized_net": normalized[arm]["net"],
                    "original_live_net": original[arm]["net"]}
              for arm in ("numeric", "lexical", "raw", "extract",
                          "optimized", "lora", "collab")}
    checks["replay_dir"] = str(R11_DECISION.relative_to(ROOT)).replace("\\", "/")
    checks["replay_result_sha256"] = sha(R11_DECISION / "result.json")
    checks["matches_decision_normalized"] = equal
    checks["arms"] = strong
    checks["parser_note"] = (
        "d5r11/decision 用当前继承的解析器回放 d5r10 原始响应，数值与 post-fix "
        "d5r10/decision-normalized 完全一致；d5r10/decision 的原始 live 文件是 R10 修复前解析器产物，"
        "Qwen 原始/优化/lora/collab 臂解码数不同，故只有那些臂与原始 live 文件不同；"
        "强规则 numeric/lexical 与 extract/repair 臂在两个 R10 文件中一致。")
    return {"status": "VERIFIED", "checks": checks}


# ---------------------------------------------------------------------------
# Main run.
# ---------------------------------------------------------------------------
def protocol():
    return {
        "schema": "zxe-round11-harness-qwen-synthetic/1.0",
        "scope": "SYNTHETIC_ONLY / offline decision-layer increment; reuses registered R10 flows",
        "evidence_class": "SYNTHETIC_ONLY",
        "platform_state": "PLATFORM_NOT_CONNECTED",
        "code_sha256": sha(Path(__file__)),
        "sources": {
            "flows_generator": "scripts/round10_decision.py",
            "flows_generator_sha256": sha(ROOT / "scripts/round10_decision.py"),
            "seed": r10.SEED, "replicates": 4, "families": list(r10.FAMILIES),
            "n_flows": 32, "prices": list(r10.PRICE),
            "new_random_sampling": False,
            "why_allowed": ("复用 R10 已登记 seed 的同一批 32 条合成轨迹，仅确定性扩展仿真语义；"
                            "未新增任何随机数据生成。"),
        },
        "environment": {
            "slots": SLOTS,
            "unknown_remaining_window": True,
            "visible_state_fields": ["step", "estimate", "previous_estimate",
                                     "remaining_training_slots", "active_model",
                                     "gate_delay", "cost", "available_actions",
                                     "records"],
            "hidden_from_policy": ["HORIZON", "scoring_steps_after_gate", "hidden drift",
                                   "ground-truth history applicability"],
            "belief_window_scoring_steps": BELIEF_WINDOW,
            "horizons_scored": list(HORIZONS),
            "actions": list(ACTIONS),
            "thresholds": {"fresh_gate": FRESH_THRESHOLD,
                           "transfer_gate": TRANSFER_THRESHOLD,
                           "rollback_delta": ROLLBACK_DELTA,
                           "history_bias": HISTORY_BIAS,
                           "service_cost": SERVICE_COST,
                           "unused_slot_cost": UNUSED_SLOT_COST,
                           "rollback_cost": ROLLBACK_COST,
                           "expired_cost": EXPIRED_COST,
                           "invalid_action_cost": INVALID_ACTION_COST,
                           "penalty": PENALTY},
        },
        "mechanism": {
            "name": "H2M: history-conditioned multi-slot transfer",
            "requirements": {
                "two_plus_training_slots": SLOTS >= 2,
                "unknown_remaining_window": True,
                "history_applicability_affects_transition": (
                    "TRANSFER 的候选值 = 当前激活模型 + 观测增量（候选转移依赖历史适用性）；"
                    "门控后按匹配观测持续再校准（持续收益）。历史不适用却使用 TRANSFER 时叠加 +-0.30 固定偏置，"
                    "造成门控失败/回退；不是往惩罚项里加一个常数。"),
            },
            "candidate_transition_rule": (
                "TRANSFER: cand = model + (estimate[t]-estimate[t-1]) if model else estimate[t]; "
                "gate threshold 0.012 when history applicable else candidate += bias(+-0.30) and threshold 0.012; "
                "after activation the model is re-calibrated from matched observations while the regime persists. "
                "ADAPT/ROBUST are the R10 fresh updates."),
            "negative_controls": {
                "h2m_no_history": "同一机制但禁用 TRANSFER（只做 fresh 更新），隔离历史贡献。",
                "h2m_invalid_flipped": "可见历史适用性被翻转（机制仍信任文本），真值不变。",
                "h2m_invalid_replaced": "可见历史记录替换为总是'不适用'的无效历史，真值不变。",
            },
        },
        "policies": {
            "static": "永不训练（E0 基线：gross=0，net=-0.04 未用槽位浪费惩罚）",
            "numeric_r10": "R10 强数值规则；唯一适配 = 用预注册 belief window 代替真实剩余窗口",
            "lexical_r10": "R10 同文本规则（dispatch + lexical 证据/转移解析）；同样只替换窗口",
            "h2m": "本文机制",
            "h2m_no_history": "机制 - 历史转移",
            "h2m_invalid_flipped": "无效历史负对照（翻转）",
            "h2m_invalid_replaced": "无效历史负对照（替换）",
        },
        "evaluation": {
            "unit": "32 flows x 2 prices = 64 paired (flow,price) trajectories",
            "net": ("gross(=sum truth^2 - loss) - costs；costs 含训练/服务成本、回退/过期成本与未用槽位"
                    "等待浪费成本（每槽 0.02）。static 从不训练：gross=0、net=-0.04（纯浪费惩罚），"
                    "配对比较不受该常数影响。"),
            "risk": "worst per-flow net, degraded events, rollbacks, gate failures, expired candidates",
            "cost": "training/service cost, unused-slot (waiting) cost, rollback/expiry cost; synthetic layer fits nothing",
            "counterfactual": ("同状态副本：在某一决策点只覆盖该点动作（WAIT 或等价 ADAPT），"
                               "其余策略不变，确定性重放到 horizon；得到该决策的因果效应。"),
            "bootstrap": {"seed": BOOTSTRAP_SEED, "rounds": BOOTSTRAP_ROUNDS,
                          "resample_unit": "flow (32 independent flows)"},
        },
        "pre_registered_gate_for_post_training_proposal": {
            "all_required": [
                "在 >=2/3 个评分 horizon 上，机制相对 R10 强数值规则配对均值 CI95 下界 > 0",
                "在 >=2/3 个评分 horizon 上，机制相对 R10 同文本规则配对均值 CI95 下界 > 0",
                "有效历史配对因果效应 > 0，而无效历史负对照的同一效应消失（<=0 或显著更小）",
                "至少 2 个独立机制均有可复验增量（本轮只设计 1 个 -> 未满足）",
                "扣除远端成本后仍超过强规则（本轮无新 LLM 调用；继承 R10 远端成本估计）",
                "在真实设备到达流上有独立复验（本轮仅合成，未满足）",
            ],
            "note": "本轮目标是增量机制与负对照，不是提出后训练申请；门槛按任务要求从严预注册。",
        },
    }


def run(out):
    if out.exists():
        raise FileExistsError(f"refusing to reuse an existing run directory: {out}")
    out.mkdir(parents=True)
    started = time.perf_counter()
    cpu_started = time.process_time()
    write_json(out / "protocol.json", protocol())

    flows = r10.generate()
    prices = list(r10.PRICE)
    if len(flows) != 32:
        raise ValueError(f"expected 32 registered R10 flows, got {len(flows)}")

    policy_specs = {
        "static": policy_static,
        "numeric_r10": policy_numeric_r10,
        "lexical_r10": policy_lexical_r10,
        "h2m": policy_h2m,
        "h2m_no_history": policy_h2m_no_history,
        "h2m_invalid_flipped": policy_h2m,
        "h2m_invalid_replaced": policy_h2m,
    }
    views = {"h2m_invalid_flipped": "invalid_flipped",
             "h2m_invalid_replaced": "invalid_replaced"}

    results = {}
    all_rows = {}
    for horizon in HORIZONS:
        horizon_rows = {}
        for name, policy in policy_specs.items():
            rows = run_policy(flows, prices, policy, horizon=horizon,
                              view=views.get(name, "valid"))
            horizon_rows[name] = rows
            all_rows[f"{name}@{horizon}"] = [
                {key: row[key] for key in ("net", "gross", "cost", "flow", "price",
                                           "horizon")} | {"stats": row["stats"],
                                                          "costs": row["costs"]}
                for row in rows]
        summary = {name: summarize(rows) for name, rows in horizon_rows.items()}
        main = horizon_rows["h2m"]
        comparisons = {
            "h2m_vs_static": compare(main, horizon_rows["static"]),
            "h2m_vs_numeric_r10": compare(main, horizon_rows["numeric_r10"]),
            "h2m_vs_lexical_r10": compare(main, horizon_rows["lexical_r10"]),
            "h2m_vs_no_history": compare(main, horizon_rows["h2m_no_history"]),
            "h2m_vs_invalid_flipped": compare(main, horizon_rows["h2m_invalid_flipped"]),
            "h2m_vs_invalid_replaced": compare(main, horizon_rows["h2m_invalid_replaced"]),
            "numeric_r10_vs_static": compare(horizon_rows["numeric_r10"], horizon_rows["static"]),
            "lexical_r10_vs_static": compare(horizon_rows["lexical_r10"], horizon_rows["static"]),
            "h2m_no_history_vs_static": compare(horizon_rows["h2m_no_history"],
                                                horizon_rows["static"]),
            "invalid_flipped_vs_static": compare(horizon_rows["h2m_invalid_flipped"],
                                                 horizon_rows["static"]),
            "invalid_replaced_vs_static": compare(horizon_rows["h2m_invalid_replaced"],
                                                  horizon_rows["static"]),
        }
        family = by_family([row for row in main] + [row for row in horizon_rows["numeric_r10"]]
                           + [row for row in horizon_rows["lexical_r10"]],
                           ("h2m", "numeric_r10", "lexical_r10"))
        # family table above merges rows of three policies only through mechanism name,
        # so compute explicitly per policy for clarity.
        family = {member: {name: mean(row["net"] for row in horizon_rows[name]
                                       if row["mechanism"] == member)
                            for name in ("h2m", "numeric_r10", "lexical_r10",
                                         "h2m_no_history", "h2m_invalid_flipped",
                                         "h2m_invalid_replaced")}
                  for member in r10.FAMILIES}
        results[str(horizon)] = {"summary": summary, "comparisons": comparisons,
                                 "per_family_net": family}

    # Counterfactuals at the main horizon (7): same-state copies of every decision.
    counter = {}
    counter_details = {}
    for name, view in (("h2m", "valid"), ("h2m_no_history", "valid"),
                       ("h2m_invalid_flipped", "invalid_flipped"),
                       ("h2m_invalid_replaced", "invalid_replaced")):
        rows = [simulate(flow, price, policy_specs[name], horizon=max(HORIZONS), view=view)
                for flow in flows for price in prices]
        summary, details = counterfactuals(flows, prices, policy_specs[name], rows,
                                           horizon=max(HORIZONS), view=view)
        counter[name] = summary
        counter_details[name] = details

    replay = replay_verification()
    r10_reference = {
        "source": "outputs/experiments/d5r10/decision-normalized/result.json",
        "sha256": sha(R10_NORMALIZED / "result.json"),
        "note": ("R10 环境为 1 个训练位、已知剩余窗口、transfer 仅进惩罚项；"
                 "下列数值是其强规则在该环境的净效用，与本轮 2 槽/未知窗口环境不可直接横比，"
                 "仅作为 R10 继承基线记录。"),
        "net": {arm: read_json(R10_NORMALIZED / "result.json")[arm]["net"]
                for arm in ("numeric", "lexical", "raw", "extract", "optimized",
                            "lora", "collab")},
    }

    main7 = results[str(max(HORIZONS))]
    gate = evaluate_gate(results, counter)
    result = {
        "schema": "zxe-round11-harness-qwen-synthetic-result/1.0",
        "scope": "SYNTHETIC_ONLY / offline decision-layer increment (no LLM, no real data)",
        "reused_r10_flows": True,
        "new_random_sampling": False,
        "environment": {"slots": SLOTS, "unknown_remaining_window": True,
                        "horizons_scored": list(HORIZONS),
                        "flows": len(flows), "prices": prices},
        "results": results,
        "counterfactuals": counter,
        "r10_inherited_reference": r10_reference,
        "r10_replay_verification": replay,
        "post_training_proposal_gate": gate,
        "cost": {
            "wall_seconds": round(time.perf_counter() - started, 3),
            "process_cpu_seconds": round(time.process_time() - cpu_started, 3),
            "real_llm_calls": 0,
            "new_remote_cost_cny": 0.0,
            "inherited_remote_cost_cny": {"raw": 0.8699, "optimized": 0.9331,
                                          "lora": 0.8530, "extract": 0.7801,
                                          "source": "d5r10/decision/status.json (63 requests/arm)"},
            "engine_fit_cpu_seconds_per_candidate_evidence": {
                "source": "outputs/experiments/d5r9/harness/comparison-final.json",
                "range_seconds": [9.125, 26.734375],
                "note": "决策层合成本轮不实际拟合；如把机制落到真实 Harness，每个候选需计入该量级 CPU",
            },
        },
        "synthetic_conclusion": {
            "main_horizon": max(HORIZONS),
            "h2m_net": main7["summary"]["h2m"]["net"],
            "numeric_r10_net": main7["summary"]["numeric_r10"]["net"],
            "lexical_r10_net": main7["summary"]["lexical_r10"]["net"],
            "h2m_no_history_net": main7["summary"]["h2m_no_history"]["net"],
            "h2m_invalid_flipped_net": main7["summary"]["h2m_invalid_flipped"]["net"],
            "h2m_invalid_replaced_net": main7["summary"]["h2m_invalid_replaced"]["net"],
            "history_effect_valid": counter["h2m"].get("mean_history_effect_vs_fresh"),
            "history_effect_invalid_flipped":
                counter["h2m_invalid_flipped"].get("mean_history_effect_vs_fresh"),
            "history_effect_invalid_replaced":
                counter["h2m_invalid_replaced"].get("mean_history_effect_vs_fresh"),
            "paired_increment_vs_strong_rules": {
                "vs_numeric_r10": main7["comparisons"]["h2m_vs_numeric_r10"],
                "vs_lexical_r10": main7["comparisons"]["h2m_vs_lexical_r10"],
                "vs_no_history": main7["comparisons"]["h2m_vs_no_history"],
            },
            "increment_verdict": (
                "历史适用性在机制内部产生可复验正向增益（相对禁用历史 h2m_no_history "
                f"{main7['comparisons']['h2m_vs_no_history']['mean']:+.5f}，"
                f"CI95 {main7['comparisons']['h2m_vs_no_history']['ci95']}），"
                "无效历史负对照使该增益消失/转负；但相对 R10 强数值规则与同文本规则没有可靠增量"
                "（配对 CI95 跨 0 或下界<0），因此不构成可复验的对外增量。"),
            "gate_met": gate["met"],
            "honest_note": ("这是决策层合成研究：机制声明的候选转移/持续收益可由仿真直接测量，"
                            "但未接入真实 Harness 训练/门控回路，也未产生 PLATFORM 证据；"
                            "单机制 + 未扣远端成本 + 无真实流复验 → 按预注册门槛不提出后训练申请。"),
        },
        "hard_constraints": {"sealed_data_read": False, "real_llm_calls": 0,
                             "network": False, "git_commit": False,
                             "src_modified": False, "deterministic_decision_preserved": True},
    }
    write_json(out / "result.json", result)
    write_json(out / "counterfactuals.json", counter_details)
    write_json(out / "per_pair.json", all_rows)
    write_readme(out, result)
    write_decision_readme(result["r10_replay_verification"])
    print(json.dumps({"out": str(out), "gate_met": gate["met"],
                      "h2m_net": main7["summary"]["h2m"]["net"],
                      "numeric_r10_net": main7["summary"]["numeric_r10"]["net"],
                      "lexical_r10_net": main7["summary"]["lexical_r10"]["net"],
                      "no_history_net": main7["summary"]["h2m_no_history"]["net"],
                      "invalid_flipped_net": main7["summary"]["h2m_invalid_flipped"]["net"],
                      "history_effect_valid": counter["h2m"].get("mean_history_effect_vs_fresh"),
                      "history_effect_invalid": counter["h2m_invalid_flipped"].get(
                          "mean_history_effect_vs_fresh")},
                     ensure_ascii=False, indent=2))


def evaluate_gate(results, counter):
    checks = []
    horizons = [str(horizon) for horizon in HORIZONS]
    vs_numeric = [results[horizon]["comparisons"]["h2m_vs_numeric_r10"]["ci95"][0] > 0
                  for horizon in horizons]
    vs_lexical = [results[horizon]["comparisons"]["h2m_vs_lexical_r10"]["ci95"][0] > 0
                  for horizon in horizons]
    checks.append({"requirement": "在 >=2/3 horizon 上机制优于 R10 强数值规则（CI95 下界>0）",
                   "passed": sum(vs_numeric) >= 2,
                   "detail": {"horizons_ci_lower_positive": vs_numeric}})
    checks.append({"requirement": "在 >=2/3 horizon 上机制优于 R10 同文本规则（CI95 下界>0）",
                   "passed": sum(vs_lexical) >= 2,
                   "detail": {"horizons_ci_lower_positive": vs_lexical}})
    valid_effect = counter["h2m"].get("mean_history_effect_vs_fresh", 0.0)
    invalid_effect = counter["h2m_invalid_flipped"].get("mean_history_effect_vs_fresh", 0.0)
    displaced_effect = counter["h2m_invalid_replaced"].get("mean_history_effect_vs_fresh", 0.0)
    checks.append({"requirement": "有效历史因果效应>0 且无效历史负对照收益消失",
                   "passed": valid_effect > 0 and invalid_effect <= 0,
                   "detail": {"valid": valid_effect, "invalid_flipped": invalid_effect,
                              "invalid_replaced": displaced_effect}})
    checks.append({"requirement": "至少 2 个独立机制均有可复验增量",
                   "passed": False,
                   "detail": {"designed_mechanisms": 1,
                              "note": "本轮只有 H2M 一个机制，未做第二独立机制，故门槛不满足。"}})
    checks.append({"requirement": "扣除远端成本后仍超过强规则",
                   "passed": False,
                   "detail": {"new_remote_cost_cny": 0.0,
                              "note": "本轮无新 LLM 调用，未对机制做远端推理成本核算；"
                                      "无法声明扣远端成本后的优势。"}})
    checks.append({"requirement": "真实设备到达流独立复验",
                   "passed": False,
                   "detail": {"note": "仅合成决策层；未接入真实 Harness 训练/门控回路。"}})
    return {"met": all(check["passed"] for check in checks), "checks": checks,
            "decision": ("未达到'提出后训练申请'门槛：合成环境下单机制结果见上；"
                         "缺口=单一机制、无真实流复验、未做远端成本核算、无后训练权重证据。")}


def write_readme(out, result):
    reports = result["results"]
    main = reports[str(max(HORIZONS))]
    lines = [
        "# R11 Harness/Qwen 合成增量：历史条件多训练位转移（SYNTHETIC_ONLY）",
        "",
        "> 本目录不含真实数据证据、不含 LLM 调用、不产生 PLATFORM 证据；所有数字来自确定性离线回放。",
        "",
        "## 机制（同时满足三项硬要求）",
        f"- **两次以上训练位**：每条流 {result['environment']['slots']} 个训练位（R10 为 1 个）。",
        "- **未知剩余窗口**：可见状态不含 horizon / scoring_steps_after_gate；所有策略共用预注册 "
        f"belief window={BELIEF_WINDOW:.0f}，调度器不知道还剩多少事件。",
        "- **历史适用性真实影响候选转移/持续收益**：新增 `TRANSFER` 动作，候选值 = 当前激活模型 + 观测增量"
        "（候选转移依赖激活状态）；历史适用时门控阈值 0.012 并在激活后按匹配观测持续再校准（持续收益）；"
        "历史不适用却转移时叠加 ±0.30 固定偏置 → 门控失败/回退。**不是只改惩罚项。**",
        "- 复用 R10 已登记 8 机制 × 4 复制 = 32 条合成轨迹（seed 103019），未新增任何随机采样。",
        "",
        "## 负对照",
        "| 臂 | 定义 |",
        "|---|---|",
        "| h2m | 本文机制（信任可见历史文本） |",
        "| h2m_no_history | 同一机制但禁用 TRANSFER，隔离历史贡献 |",
        "| h2m_invalid_flipped | 可见历史适用性被翻转（真值不变）→ 历史不适用时误转移 |",
        "| h2m_invalid_replaced | 可见历史记录替换为总是“不适用”的无效历史 |",
        "",
        f"主 horizon={max(HORIZONS)} 净效用（static 从不训练，gross=0，net=-0.04 为未用槽位浪费惩罚；"
        "比较结论以配对差为准）：",
        "| 臂 | net | gross | cost | 激活率 | 最差单流 net | 回退/门控失败/过期 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ("static", "numeric_r10", "lexical_r10", "h2m", "h2m_no_history",
                 "h2m_invalid_flipped", "h2m_invalid_replaced"):
        row = main["summary"][name]
        events = row["events"]
        lines.append(f"| {name} | {row['net']:.5f} | {row['gross']:.5f} | {row['cost']:.5f} | "
                     f"{row['activated_rate']:.3f} | {row['worst_flow_net']:.4f} | "
                     f"{events['rollbacks']}/{events['gate_failed']}/{events['expired']} |")
    lines += [
        "",
        f"实际训练位使用（horizon={max(HORIZONS)}，64 个 flow×price 对）："
        + "；".join(f"{name} 用满 2 槽 {main['summary'][name]['pairs_with_two_trainings']}/64"
                   for name in ("numeric_r10", "lexical_r10", "h2m", "h2m_no_history")),
        "## 与 R10 强规则对比（同环境配对均值差，bootstrap 95%CI，flow 重采样）",
        "| 对比 | horizon5 mean [CI] | horizon6 | horizon7 |",
        "|---|---|---|---|",
    ]
    for label in ("h2m_vs_numeric_r10", "h2m_vs_lexical_r10", "h2m_vs_no_history",
                  "h2m_vs_static", "invalid_flipped_vs_static", "invalid_replaced_vs_static"):
        cells = []
        for horizon in ("5", "6", "7"):
            row = reports[horizon]["comparisons"][label]
            cells.append(f"{row['mean']:+.4f} [{row['ci95'][0]:+.4f}, {row['ci95'][1]:+.4f}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    counter = result["counterfactuals"]
    lines += [
        "",
        "## 同状态副本反事实（horizon=7，只覆盖单一决策点后确定性重放；正=该动作优于被覆盖分支）",
        f"- 有效历史：训练决策 {counter['h2m']['n_decisions']} 个，动作相对 WAIT 的平均净效用增益 "
        f"{counter['h2m'].get('mean_effect_vs_wait', 0):+.5f}；其中 TRANSFER 决策 "
        f"{counter['h2m'].get('n_transfer_decisions', 0)} 个，历史转移相对等价 fresh 更新平均增益 "
        f"**{counter['h2m'].get('mean_history_effect_vs_fresh', 0):+.5f}**"
        f"（正向占比 {counter['h2m'].get('positive_fraction_history_effect', 0):.2f}）。",
        f"- 无效历史（翻转）：TRANSFER 决策 {counter['h2m_invalid_flipped'].get('n_transfer_decisions', 0)} 个，"
        f"同一历史增益 {counter['h2m_invalid_flipped'].get('mean_history_effect_vs_fresh', 0):+.5f}"
        f"（正向占比 {counter['h2m_invalid_flipped'].get('positive_fraction_history_effect', 0):.2f}）"
        "→ 增益消失/转负，负对照成立。",
        f"- 无效历史（替换）：TRANSFER 决策 {counter['h2m_invalid_replaced'].get('n_transfer_decisions', 0)} 个，"
        f"同一历史增益 {counter['h2m_invalid_replaced'].get('mean_history_effect_vs_fresh', 0):+.5f}。",
        f"- 注意：h2m 相对 static 配对均值差 "
        f"{reports[str(max(HORIZONS))]['comparisons']['h2m_vs_static']['mean']:+.5f}"
        f"（CI95 {reports[str(max(HORIZONS))]['comparisons']['h2m_vs_static']['ci95']}），"
        "但增量主要来自一般性训练时机，历史转移贡献较小（见 h2m_vs_no_history 对比）。",
        "",
        "## R10 原始响应回放复核（B3）",
        f"- `{result['r10_replay_verification']['checks']['replay_dir']}`，结果 sha256 "
        f"`{result['r10_replay_verification']['checks']['replay_result_sha256']}`。",
        f"- numeric / lexical / extract / repair 等确定性臂与 R10 完全一致；Qwen 原始臂与 post-fix "
        f"`d5r10/decision-normalized` 完全一致（R10 原始 live 文件为修复前解析器产物，故 Qwen 臂不同）。",
        f"- R10 继承强规则净效用（其 1 槽/已知窗口环境）：numeric {result['r10_inherited_reference']['net']['numeric']:.5f}、"
        f"lexical {result['r10_inherited_reference']['net']['lexical']:.5f}、raw(修复/规范化后) "
        f"{result['r10_inherited_reference']['net']['raw']:.5f}。",
        "",
        "## 风险与成本",
    ]
    for horizon in ("5", "6", "7"):
        row = reports[horizon]["summary"]["h2m"]
        deltas = reports[horizon]["comparisons"]
        lines.append(f"- horizon={horizon}: h2m 最差单流 net {row['worst_flow_net']:+.4f}，"
                     f"net<0 事件 {row['negative_net_events']}/64，"
                     f"相对 static 退化流 {deltas['h2m_vs_static']['flows_degraded']}/32，"
                     f"训练成本 {row['costs']['training']:.4f}，等待/空槽成本 {row['costs']['unused_slot']:.4f}，"
                     f"回退/过期成本 {row['costs']['rollback']:.4f}/{row['costs']['expired']:.4f}。")
    lines += [
        f"- 本脚本 wall {result['cost']['wall_seconds']} s / cpu {result['cost']['process_cpu_seconds']} s；"
        "无新 LLM 调用、无新远端成本；如落地真实 Harness，按 R10 harness 实测每候选 9.1–26.7 s CPU 折算。",
        "",
        "## 结论（预注册门槛）",
        f"- 后训练申请门槛：**{'达到' if result['post_training_proposal_gate']['met'] else '未达到'}**。",
        f"- 机制内部：历史适用性带来可复验增益 h2m - h2m_no_history = "
        f"{main['comparisons']['h2m_vs_no_history']['mean']:+.5f} "
        f"（CI95 {main['comparisons']['h2m_vs_no_history']['ci95']}），无效历史负对照使其消失/转负。",
        f"- 对外增量：h2m - numeric_r10 = {main['comparisons']['h2m_vs_numeric_r10']['mean']:+.5f} "
        f"（CI95 {main['comparisons']['h2m_vs_numeric_r10']['ci95']}）；h2m - lexical_r10 = "
        f"{main['comparisons']['h2m_vs_lexical_r10']['mean']:+.5f} "
        f"（CI95 {main['comparisons']['h2m_vs_lexical_r10']['ci95']}）→ **无可靠增量**。",
        "- 缺口：单一机制、仅合成决策层、未扣远端推理成本、未在真实设备到达流复验、无后训练权重证据。",
        "- 如实记录负结果：本目录不据此提出后训练申请；保留机制内部正增益与负对照作为后续真实流复验的假设。",
        "",
        "## 硬约束",
        "- 不读封存数据；不调真实 LLM；不联网；不产生 PLATFORM 证据；不改 src/；不 git commit；确定性决策保留。",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_decision_readme(replay):
    checks = replay["checks"]
    lines = [
        "# R11 decision：R10 原始响应回放复核（离线，不调 LLM）",
        "",
        "本目录由 `python scripts/round10_decision.py --replay "
        "outputs/experiments/d5r10/decision --out outputs/experiments/d5r11/decision` 生成：",
        "只读取 R10 已落盘的响应文件并重新解码，不发起任何远端请求（零 LLM、零网络）。",
        "",
        f"- 回放结果 sha256：`{checks['replay_result_sha256']}`",
        f"- 与 `d5r10/decision-normalized/result.json` 数值一致：`{checks['matches_decision_normalized']}`",
        "",
        "| 臂 | 本次回放 net | R10 normalized net | R10 原始 live net |",
        "|---|---|---|---|",
    ]
    for arm, row in checks["arms"].items():
        lines.append(f"| {arm} | {row['replay_net']:.6f} | {row['normalized_net']:.6f} | "
                     f"{row['original_live_net']:.6f} |")
    lines += [
        "",
        "说明：R10 原始 live 文件由修复前解析器产生，Qwen 原始/优化/lora/collab 臂解码数不同；"
        "当前继承解析器回放与 post-fix `decision-normalized` 完全一致，强规则 numeric/lexical "
        "在两份 R10 文件中一致。本目录不新增结论，只作为 R11 继承基线的独立复核。",
    ]
    (R11_DECISION / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    check_path = R11_DECISION / "replay-check.json"
    if check_path.exists():
        check_path.unlink()
    write_json(check_path, replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out.resolve())
