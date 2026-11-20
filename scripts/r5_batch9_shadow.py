"""Offline policy counterexamples. Does not enable any formal gate."""
from r5_batch9_incremental import INDEPENDENT, OUT, ROOT, read, write


def outcome(rule, parent, candidate, *, complete=True, opportunity=True):
    if not complete:
        return {"action": "WAIT", "reason": "FIT_FRONTIER_UNVERIFIED"}
    if not opportunity:
        return {"action": "WAIT", "reason": "NO_NEW_COVERAGE_OR_DRIFT_SIGNAL"}
    if candidate is None:
        return {"action": "TRAIN_SHADOW", "reason": "VERIFIED_COVERAGE_OR_DRIFT_OPPORTUNITY"}
    support = candidate["actual_support"]
    minimum = rule["min_true_support"]
    blocked = []
    for i, key, margin in ((0, "recall_1", rule["max_recall_1_drop"]),
                           (3, "recall_4", rule["max_recall_4_drop"]),
                           (5, "recall_6_proposal", .05)):
        if support[i] >= minimum[i] and candidate["recall"][i] < parent["recall"][i] - margin:
            blocked.append(key)
    for i, c in ((3, 4), (5, 6)):
        predictions = candidate["predicted_support"][i]
        if support[i] >= minimum[i] and (predictions == 0 or
                (predictions >= rule["min_r6_predicted_support"] and candidate["precision"][i] < max(
                    rule[f"min_precision_{c}"], parent["precision"][i] - rule[f"max_precision_{c}_drop"]))):
            blocked.append(f"precision_{c}")
    if blocked:
        return {"action": "KEEP", "reason": "CLASS_RISK", "violations": blocked}
    gaps = [i+1 for i, (n,k) in enumerate(zip(support,minimum)) if n<k]
    predicted_gaps = [i+1 for i in (3,5) if candidate["predicted_support"][i] < rule["min_r6_predicted_support"]]
    if gaps or predicted_gaps or sum(support) < rule["min_total"]:
        return {"action": "WAIT", "reason": "INSUFFICIENT_SUPPORT",
                "actual_support_gaps": gaps, "prediction_support_gaps": predicted_gaps}
    return {"action": "SHADOW_ONLY", "reason": "REQUIRES_APPROVED_INDEPENDENT_AND_HOST_EVIDENCE"}


if __name__ == "__main__":
    rule = read(ROOT/"configs/r3/batch9.json")["decision"]
    old = read(INDEPENDENT/"evaluation.json")["arms"]
    groups = read(OUT/"development-evaluation.json")["groups"]
    current = groups["batch9_dev_holdout_unseen_by_split_arms"]
    anchor = groups["old_domain_audit"]
    pairs = {
        "original_b9_macro_win_critical_loss": (old["H1"], old["R6"], "KEEP", "CLASS_RISK"),
        "historic_only_loses_toluene": (current["E0"]["native"],current["E1"]["native"],"KEEP","CLASS_RISK"),
        "stable_aggregate_masks_old_acetaldehyde_loss": (anchor["E0"]["native"],anchor["E4"]["native"],"KEEP","CLASS_RISK"),
        "incremental_good_scores_thin_support": (current["E0"]["native"],current["E2_holdout"]["native"],
                                                   "WAIT","INSUFFICIENT_SUPPORT"),
    }
    results = {}
    for name,(parent,candidate,action,reason) in pairs.items():
        res = outcome(rule,parent,candidate)
        assert (res["action"],res["reason"])==(action,reason), (name,res)
        results[name]=res
    results["incomplete_ledger"] = outcome(rule,None,None,complete=False)
    results["no_new_signal"] = outcome(rule,None,None,opportunity=False)
    results["verified_opportunity"] = outcome(rule,None,None)
    assert [results[n]["action"] for n in ("incomplete_ledger","no_new_signal","verified_opportunity")] == ["WAIT","WAIT","TRAIN_SHADOW"]
    write(OUT/"harness-shadow-verification.json",{"scope":"DEVELOPMENT_EVALUATION",
        "formal_gate_changed":False,"toluene_recall_guard_proposed_only":.05,
        "train_inputs":["FIT independently verified support per class","recent unique rows per class",
                        "per-class repeated exposures","class conditional feature shift","high-confidence errors"],
        "promotion_dependencies":["independent preregistered test with sufficient class support",
                                  "paired forward metrics and complete existing risk guards",
                                  "real host ledger, ACK and verified parent checkpoint/Adam/steps"],
        "rollback":"Retain last accepted parent; restore model/Adam on approved rollback while preserving committed data frontier.",
        "longitudinal_monitoring":"Log per-class paired deltas for each approved projection and verify recurring regressions before rollback.",
        "cases":results})
