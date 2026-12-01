"""Selected non-Gateway studies with explicit mechanisms and primary evidence."""
from build import digest, load


def studies(historical):
    ref = "r26-runs/ablation-results.json"
    path = historical / ref
    a = load(path)["tasks"]["A"]
    variants = [v for v in a["variants"] if v["arm"].startswith("r26_a_hist_share")]
    yield (
        "history-share-dose", "A", "R20 chain development", ref, digest(path),
        {"基准": a["baseline"], "对照": [{"factor": v["factor"], "measured": v["measured"]} for v in variants]},
        "当前十轮公开流里，增减回放配额均降低主分数。较强历史回放还伴随最差批次和最低类别召回下降。"
        "在新批次上保持初始父模型、更新预算和门控一致，做自然采样与有限回放的配对，分别检查受支持类别及新旧批表现。",
    )
    ref = "r25-runs/ablation-matrix-results.json"
    path = historical / ref
    raw = load(path)["tasks"]
    b = raw["B"]
    arms = [v for v in b["variants"] if "guard" not in v["arm"]]
    yield (
        "bearing-sampling-ablation", "B", "R20 chain development", ref, digest(path),
        {"任务": "分钟制 RUL 回归", "同轮 FIT": "按原 N 可匹配的采样对照",
         "变更": [{"factor": v["factor"], "change": v["change"], "measured": v["measured"]} for v in arms]},
        "按设备均衡与按 RUL 分箱是不同假设。当前比较支持保留分箱作为候选，并同时检查被稀释的设备和寿命阶段。"
        "十轮选择形成不同继承链。要识别某一轮的采样效应，应从同父、同投影、同总样本量和同更新步数重新配对。",
    )
    c = raw["C"]
    arms = [v for v in c["variants"] if v["arm"] in ("r25_c_ep5", "r25_c_overest15", "r25_c_fd_equal")]
    yield (
        "cmapss-objective-tradeoff", "C", "R20 chain development", ref, digest(path),
        {"任务": "循环制 RUL 回归", "候选": [{"factor": v["factor"], "measured": v["measured"]} for v in arms]},
        "分别核对 RMSE、MAE、NASA 与严重高估率。直接按 MAE 选模型可能接受 NASA 退化。"
        "将高估权重视为新的候选假设，保持样本、更新强度和发布门控固定，按 FD 及阶段报告签名误差。",
    )
    ref = "d2-hetero/engine-tree-20261112T073327Z-49d340d8/comparison.json"
    path = historical / ref
    d = load(path)
    assert d["evaluation"]["window_alignment_equal"]
    yield (
        "temporal-feature-contract", "C", "legacy DEV_CONTROL", ref, digest(path),
        {"拟合和验证": d["evaluation"], "单周期": d["single_cycle_tree"]["overall"],
         "因果30周期": d["window_30_summary_tree"]["overall"], "误差分层": d["representation_comparison"]},
        "当前旧协议下的同族受控对照支持继续验证同设备过去 30 周期摘要。"
        "开发部署必须先验证设备隔离、窗口热启动和恢复。R20 上应重新配对并独立检查 FD 和单机风险。",
    )
