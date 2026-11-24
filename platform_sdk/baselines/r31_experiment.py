"""Bounded pre-training planning and candidate execution for the R31 A pilot."""
from collections import Counter
from datetime import datetime, timezone
import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

from baselines.model import Model
from baselines import r31_rul
import numpy as np
from baselines.train import metrics, select_recipe, source_batch_numbers, train_run
from contest_harness.errors import HarnessError
import lineage
import r27_aux
from round_decision import candidate_guard, receipt_diagnostic, summary_metrics
import trial2_policy

SCHEMA = "zhixun.r31.experiment-plan/1"
FEATURES = "checkpoint_features_v1"
SAMPLING = {
    "natural": "r25_a_raw_pool",
    "boundary_quota": "r25_a_quota_mild",
    "batch_replay": "r25_a_hist_limited",
}
GAS_FAMILIES = ("mlp", "random_forest", "extra_trees")
PRODUCTION_FAMILIES = {"A": ("mlp",), "B": ("mlp", "mlp_sqrt_ens3"), "C": ("mlp", "hgb")}
MAX_ROWS = 15000
DEFAULT_CONFIG = {"thinking": False, "tokens": 2048, "evidence": "compact"}
CANDIDATE_FIELDS = {"family", "features", "fit", "sampling", "epochs", "learning_rate",
                    "history_share", "expected_macro_f1_gain", "risk"}
PLAN_FIELDS = {"schema", "diagnosis", "evidence_ids", "hypothesis", "action", "candidate_count",
               "estimated_work_units", "candidates"}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def json_file(path, value):
    path.write_text(canonical(value) + "\n", encoding="utf-8")


def score_components(predictor, validation, checkpoint):
    """Capture component metrics and the actual inference composition."""
    schema = hashlib.sha256(canonical(predictor.meta["paths"]).encode()).hexdigest()
    scores = {"feature_schema_sha256": schema, "feature_count": len(predictor.meta["paths"]),
              "main": {"family": "mlp", "sha256": digest(checkpoint),
                       "identity": lineage.model_identity(predictor),
                       "optimizer_sha256": lineage.optimizer_sha256(predictor)},
              "validation_sha256": validation["sha256"],
              "deployed": summary_metrics(metrics(predictor, validation))}
    if not isinstance(predictor, r27_aux.AuxBlendedModel):
        scores["main"]["metrics"] = scores["deployed"]
        scores["aux"] = None
        return scores
    scores["main"]["metrics"] = summary_metrics(metrics(predictor._main, validation))
    family = SimpleNamespace(meta=predictor.meta, predict=predictor.family_predictions)
    scores["aux"] = {
        "family": predictor._declaration["family"], "weight": predictor._weight,
        "blend_space": predictor._blend_space, "target_transform": predictor._target_transform,
        "files": r27_aux.aux_inventory(Path(checkpoint).parent),
        "fit_ids_sha256": predictor._declaration.get("train_ids_sha256"),
        "metrics": None if predictor._degraded else summary_metrics(metrics(family, validation)),
        "prediction_fallback": predictor._degraded,
    }
    return scores


def family_registry(dataset):
    return {
        "production": list(PRODUCTION_FAMILIES[dataset]),
        "planner": {
            "mlp": {"migration": "continue_checkpoint_and_adam", "aux_cost": 0},
            **{name: {"migration": "continue_mlp_and_fit_optional_auxiliary_blend", "aux_cost": 4}
               for name in GAS_FAMILIES[1:] if name in r27_aux.families()},
        } if dataset == "A" else {},
        "planner_disabled_reason": None if dataset == "A" else "production_path_only_in_r31_phase_1",
    }


def _coverage(data):
    fields = Counter(field for row in data["meta"] for field in row)
    return {"rows": len(data["ids"]), "projection_sha256": data["sha256"], "labels": "complete",
            "metadata_field_coverage": dict(fields),
            "groups": dict(sorted(Counter(group for group in data["groups"] if group is not None).items()))}


def capability(rnd, fit, validation, parent, checkpoint, *, inherited, history_pool, slots=2,
               work_units=5, remaining_seconds=None, candidate_byte_limit=64 * 1024 ** 2):
    dataset = rnd.dataset_key
    overlap = set(fit["ids"]).intersection(validation["ids"])
    if overlap:
        raise ValueError("FIT and validation projections overlap")
    registry = family_registry(dataset) if dataset == "A" else r31_rul.registry(dataset)
    meta = parent.meta
    reasons = {}
    try:
        batches = source_batch_numbers(fit.get("groups"), len(fit["ids"]))
        if len(set(batches.tolist())) < 2:
            reasons["batch_replay"] = "requires at least two authorized FIT source batches"
    except ValueError as exc:
        reasons["batch_replay"] = str(exc)
    if dataset == "A":
        cfg = json.loads(Path(__file__).with_name("configs").joinpath("A.json").read_bytes())
        default = select_recipe(cfg, SAMPLING["natural"])
        expected = (cfg["classes"], default["parent_contract"]["hidden"],
                    default["budget"]["seed"], default["budget"]["batch_size"])
        actual = (meta.get("classes"), meta.get("hidden"), meta.get("seed"), meta.get("batch_size"))
        if (actual != expected or len(meta["paths"]) != 128 or meta.get("profile") != "A"
                or meta["paths"] != fit["paths"] or meta["paths"] != validation["paths"]):
            reasons["all"] = "incompatible A checkpoint, feature schema, or optimizer contract"
    row_limit = MAX_ROWS if dataset == "A" else r31_rul.BOUNDS[dataset]
    contract = None if dataset == "A" else r31_rul.planning(dataset, fit, meta, validation, reasons)
    if dataset != "A":
        reasons.update(registry["unavailable"])
        reasons.pop("batch_replay", None)
    if not inherited or history_pool or len(fit["ids"]) > row_limit:
        reasons["all"] = ("parent lineage mismatch" if not inherited else "separate history pool is disabled for planning"
                          if history_pool else "FIT exceeds R31 pilot row budget")
    if candidate_byte_limit < Path(checkpoint).stat().st_size:
        reasons["all"] = "candidate byte budget smaller than the parent checkpoint"
    if remaining_seconds is not None and remaining_seconds <= 10:
        reasons["all"] = "insufficient remaining round time"
    fit_info = _coverage(fit)
    if dataset == "A":
        fit_info["class_counts"] = {name: int((fit["y"] == n).sum()) for n, name in enumerate(meta["classes"])}
        if sum(count > 0 for count in fit_info["class_counts"].values()) < 2:
            for family in GAS_FAMILIES[1:]:
                reasons[family] = "requires at least two observed FIT classes"
    feature_hash = hashlib.sha256(canonical(meta["paths"]).encode()).hexdigest()
    return {"dataset": dataset, "round": rnd.round_index, "fit": fit_info,
            "validation": _coverage(validation), "registry": registry, "unavailable": reasons,
            **({"planning": contract} if contract else {}),
            "features": {"id": FEATURES, "count": len(meta["paths"]), "schema_sha256": feature_hash,
                         "normalization": "inherit_checkpoint", "inputs": sorted(
                             {json.loads(path)[0][1] for path in meta["paths"]})},
            "checkpoint": {"artifact_id": rnd.parent.artifact_id, "sha256": digest(checkpoint),
                           "steps": meta["steps"], "seed": meta["seed"], "batch_size": meta["batch_size"],
                           "optimizer_sha256": lineage.optimizer_sha256(parent),
                           "identity": lineage.model_identity(parent), "aux": meta.get("r27_aux")},
            "limits": {"slots": slots, "work_units": work_units, "fit_rows": row_limit, "mlp_steps_per_epoch": (len(fit["ids"]) + meta["batch_size"] - 1) // meta["batch_size"],
                       "epochs": [1, 5], "learning_rate": [0.0001, 0.003],
                       "history_share": [0.25, 0.65], "aux_candidates": 1,
                       "candidate_bytes": candidate_byte_limit, "remaining_wall_seconds": remaining_seconds},
            "code_contract": {"entry": "baselines.train.train_run", "family": "r27_aux.build_candidate",
                              "profile_sha256": digest(Path(__file__).parent / "configs/A.json")
                              if dataset == "A" else None, "sampling_templates": SAMPLING if dataset == "A" else {}}}


def _number(value, lo, hi):
    return type(value) in (int, float) and lo <= value <= hi


def _text(value, limit):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit


def _reject_constant(value):
    raise ValueError("non-finite JSON constant " + value)


def parse_plan(text):
    from baselines.data import unique_object
    try:
        if not isinstance(text, str) or len(text) > 16000:
            return None, "invalid_plan_text"
        return json.loads(text, object_pairs_hook=unique_object, parse_constant=_reject_constant), None
    except (ValueError, RecursionError):
        return None, "invalid_plan_json"


def validate_plan(plan, cap, evidence_ids):
    if not isinstance(plan, dict) or set(plan) != PLAN_FIELDS or plan["schema"] != SCHEMA:
        return "plan_schema"
    if not _text(plan["diagnosis"], 800) or not _text(plan["hypothesis"], 800):
        return "diagnosis_or_hypothesis"
    refs = plan["evidence_ids"]
    if (not isinstance(refs, list) or not 1 <= len(refs) <= 6
            or any(not isinstance(ref, str) or ref not in evidence_ids for ref in refs)
            or len(set(refs)) != len(refs)):
        return "evidence_ids"
    candidates = plan["candidates"]
    slots = cap["limits"]["slots"]
    if (not isinstance(candidates, list) or not 0 <= len(candidates) <= slots
            or type(plan["candidate_count"]) is not int or plan["candidate_count"] != len(candidates)
            or plan["action"] != ("TRAIN" if candidates else "WAIT")
            or type(plan["estimated_work_units"]) is not int):
        return "action_count_or_cost"
    if candidates and "all" in cap["unavailable"]:
        return cap["unavailable"]["all"]
    contract = cap.get("planning") or {}
    gain_key = contract.get("gain_field", "expected_macro_f1_gain")
    fields = (CANDIDATE_FIELDS - {"expected_macro_f1_gain"}) | {gain_key}
    work = aux_count = 0
    options = set()
    for item in candidates:
        if not isinstance(item, dict) or set(item) != fields:
            return "candidate_schema"
        family, sampling = item["family"], item["sampling"]
        tools = cap["registry"]["planner"]
        if not isinstance(family, str) or family not in tools or family in cap["unavailable"]:
            return "family_unavailable"
        if item["features"] != FEATURES or item["fit"] not in contract.get("fit_scopes", ["authorized_cumulative_fit"]):
            return "feature_or_data_scope"
        if not isinstance(sampling, str) or sampling not in contract.get("sampling", SAMPLING) or sampling in cap["unavailable"]:
            return "sampling_unavailable"
        limits = cap["limits"]
        if (type(item["epochs"]) is not int or not _number(item["epochs"], *limits["epochs"])
                or not _number(item["learning_rate"], *limits["learning_rate"])
                or not _number(item[gain_key], *contract.get("gain_range", [-1, 1]))
                or not _text(item["risk"], 500)):
            return "parameters_or_validation_target"
        share = item["history_share"]
        if (not _number(share, *limits["history_share"]) if sampling == "batch_replay" else share is not None):
            return "history_share"
        signature = (family, item["fit"], sampling, item["epochs"], item["learning_rate"], share)
        if signature in options:
            return "duplicate_candidate"
        options.add(signature)
        cost = item["epochs"] + tools[family]["aux_cost"]
        if cost > limits.get("candidate_work_units", limits["work_units"]):
            return "resource_budget"
        work += cost
        aux_count += family != "mlp"
    if (work > cap["limits"]["work_units"] or aux_count > cap["limits"]["aux_candidates"]
            or plan["estimated_work_units"] != work):
        return "resource_budget"
    return None


def planner_request(rnd, cap, evidence, state_path, *, deadline=None, instruction="", neutral=False, extra_check=None, review=False, fact_check=False):
    cfg = {**DEFAULT_CONFIG, **getattr(rnd, "r31_planner_config", {})}
    limit = min(cfg["tokens"], rnd.max_output_tokens)
    examples = {"schema": SCHEMA, "diagnosis": "...", "evidence_ids": ["capability", "incumbent"],
                "hypothesis": "... measurable on public validation ...", "action": "TRAIN",
                "candidate_count": 1, "estimated_work_units": 2,
                "candidates": [{"family": "mlp", "features": FEATURES, "fit": "authorized_cumulative_fit",
                                "sampling": "boundary_quota", "epochs": 2, "learning_rate": 0.001,
                                "history_share": None, "expected_macro_f1_gain": 0.003, "risk": "..."}]}
    prompt = ("Plan experiments before training. Reply with one JSON object and no markdown. Use only "
              "listed inputs and FIT data. Training and evaluation have separate data. WAIT has an empty "
              "candidate list and zero cost. Work units are sum of each candidate's epochs plus aux_cost. "
              "Sampling choices are natural, boundary_quota, batch_replay (history_share required only "
              "for batch_replay). expected_macro_f1_gain applies to fixed-six Macro-F1 against the "
              "deployed predictor. The risk and promotion gates are immutable. Cite the exact evidence IDs. "
              "Use the keys from this example, with your own choices: " + canonical(examples))
    contract = cap.get("planning")
    if contract:
        neutral = True
    if neutral:
        template = {
            "schema": SCHEMA, "diagnosis": "<one short sentence>", "evidence_ids": ["<top-level ID>"],
            "hypothesis": "<one measurable sentence>", "action": "TRAIN",
            "candidate_count": "<integer>", "estimated_work_units": "<integer>",
            "candidates": [{"family": "<available family>", "features": FEATURES,
                            "fit": "authorized_cumulative_fit", "sampling": "<available sampling>",
                            "epochs": "<integer>", "learning_rate": "<number>",
                            "history_share": "<number for batch_replay or null>", "expected_macro_f1_gain": "<number>",
                            "risk": "<one short sentence>"}],
        }
        if contract:
            candidate = template["candidates"][0]
            candidate.pop("expected_macro_f1_gain")
            candidate.update(history_share=None, fit="<one capability.planning.fit_scopes enum>",
                             expected_rmse_reduction="<finite number in target units>")
        if review:
            template["feedback_review"] = {"round": "<current integer round>",
                                           "outcome": "<eligible|rejected|failed|unobserved>",
                                           "failed_checks": ["<actual failed check ID, or empty list>"],
                                           "hypothesis_signal": "<met_target|below_target|no_measurement>"}
        if fact_check:
            template["decision_basis"] = {"fact_id": "<one verified_facts ID>",
                                          "remaining_work": "<integer>",
                                          "mechanism": "<chosen sampling enum, or none for WAIT>"}
        prompt = prompt.split("Use the keys from this example", 1)[0] + (
            "Exact JSON shape: " + canonical(template) + ". Replace placeholders with the specified JSON types. "
            "Use uppercase TRAIN or WAIT. Copy the literal fit value authorized_cumulative_fit, never a digest. "
            "Copy the literal features value. Never use null for learning_rate. For WAIT, use zero counts "
            "and an empty list.")
    if contract:
        prompt = (prompt.split("Sampling choices are natural", 1)[0] +
                  "Regression target: positive parent RMSE minus candidate RMSE in " + contract["unit"] +
                  ". Compare the full deployed predictor. Fit and sampling are exact capability.planning enums. "
                  "Choose only available tools. Risk gates are immutable. " + "Exact JSON shape:" + prompt.split("Exact JSON shape:", 1)[-1].replace(
                      "Copy the literal fit value authorized_cumulative_fit, never a digest. ",
                      "Keep the chosen FIT scope enum exactly; never put a digest in fit. "))
    if instruction:
        prompt += instruction + (" evidence_ids must contain 1–6 distinct strings, chosen only from these "
                                 "top-level input keys: " + canonical(sorted(evidence)) +
                                 ". Cite detailed values in the diagnosis rather than listing nested paths.")
    pack = (canonical(evidence) if cfg["evidence"] == "compact"
            else "\n".join(key + "\n" + json.dumps(block, ensure_ascii=False, indent=1)
                           for key, block in evidence.items()))
    messages = [{"role": "user", "content": prompt + "\n" + pack}]
    record = {"config": cfg, "requested_at": stamp(), "attempts": [], "plan": None}
    json_file(state_path, record)
    for _ in range(2):
        sent = stamp()
        started = time.monotonic()
        try:
            receipt = rnd.model(messages, max_tokens=limit, enable_thinking=cfg["thinking"], temperature=0)
        except HarnessError as exc:
            record["attempts"].append({"error": exc.code, "sent_at": sent,
                                       "latency_seconds": time.monotonic() - started})
            json_file(state_path, record)
            raise
        diagnostic = receipt_diagnostic(receipt, limit, parser=parse_plan)
        parsed = diagnostic["parsed_action"]
        derived = ({"feedback_review"} if review else set()) | ({"decision_basis"} if fact_check else set())
        core = ({key: value for key, value in parsed.items() if key not in derived}
                if derived and isinstance(parsed, dict) else parsed)
        error = diagnostic["parse_error"] or validate_plan(core, cap, evidence)
        if error is None and extra_check is not None:
            error = extra_check(parsed)
        record["attempts"].append({"call_id": receipt.call_id, "sent_at": sent, "received_at": stamp(),
                                   "latency_seconds": time.monotonic() - started,
                                   "response": receipt.response, "validation_error": error})
        if error is None:
            record["plan"] = diagnostic["parsed_action"]
            record["plan_sha256"] = hashlib.sha256(canonical(record["plan"]).encode()).hexdigest()
        json_file(state_path, record)
        if error is None or (deadline is not None and time.monotonic() + 10 >= deadline):
            break
        repair = "Return a corrected complete plan. Use WAIT if infeasible."
        if neutral and error in {"action_count_or_cost", "feature_or_data_scope", "parameters_or_validation_target"}:
            repair = ("Correct the formatting while keeping your intended action if it remains feasible. "
                      "Use uppercase TRAIN or WAIT, the literal authorized_cumulative_fit for fit, "
                      "checkpoint_features_v1 for features and a legal numeric learning_rate.")
        if error in ("decision_basis_schema", "decision_basis_mismatch"):
            repair = ("Correct only the decision_basis fields using the allowed fact key, the literal available "
                      "remaining_work and the sampling enum or none. Keep your intended action if it is still legal.")
        if error == "feedback_review_mismatch":
            repair = ("Correct feedback_review using the measured CURRENT round and experiment_feedback fields. "
                      "If feedback is absent, use unobserved, no_measurement and empty failed_checks. "
                      "Continue to choose TRAIN or WAIT according to the available evidence.")
        messages = [*messages, {"role": "user", "content": "Previous answer was rejected: " + error + ". " + repair}]
    return record


def feedback(prior_records):
    return [{"round": row["round"], "plan_sha256": trial.get("plan_sha256"),
             "candidates": [{key: candidate[key] for key in
                             ("spec", "status", "macro_f1_gain", "guard_reason", "error")
                             if key in candidate} for candidate in trial.get("candidates", [])], "selected_artifact_id": row["selected_artifact_id"],
             "gate_reason": row.get("candidate_guard_reason"), "fallback": trial.get("fallback")}
            for row in prior_records[-2:] if (trial := row.get("r31_experiment"))]


def ranking(pick):
    candidate = pick[0]
    return candidate["eligible_locally"], candidate.get("gain", candidate.get("macro_f1_gain")), -candidate["slot"]


def run_candidates(rnd, parent, deployed_parent, cap, planned, prepared, root, training_window, *, start_slot=1):
    fit, validation = prepared
    dataset = cap.get("dataset", "A")
    is_rul = dataset != "A"
    before = summary_metrics(metrics(deployed_parent, validation))
    outcomes, choices = [], []
    for index, spec in enumerate(planned["candidates"], start_slot):
        result = {"slot": index, "spec": spec, "started_at": stamp(),
                  "parent_checkpoint_sha256": cap["checkpoint"]["sha256"],
                  "parent_optimizer_sha256": cap["checkpoint"]["optimizer_sha256"],
                  "parent_artifact_id": cap["checkpoint"]["artifact_id"],
                  "fit_sha256": fit["sha256"], "validation_sha256": validation["sha256"]}
        if is_rul:
            result.update(dataset=dataset, primary_metric="rmse")
        outcomes.append(result)
        output = root / ("training-%d" % index)
        path = output / "checkpoint.npz"
        cpu, wall = time.process_time(), time.monotonic()
        try:
            with training_window():
                if digest(parent) != cap["checkpoint"]["sha256"]:
                    raise ValueError("parent_changed_before_candidate")
                # Training loads its own weights and Adam state. Both projections
                # are copied, including metadata, so even a mutating trainer is isolated.
                legal_fit = r31_rul.selected_fit(fit, spec["fit"]) if is_rul else fit
                options = (r31_rul.training_options(dataset, spec) if is_rul else
                           {"recipe_id": SAMPLING[spec["sampling"]],
                            "gas_plan_parameters": {key: spec[key] for key in ("epochs", "learning_rate", "history_share")}})
                report = train_run(dataset, rnd.data.train_path, rnd.data.validation_path, output,
                                   resume=parent, stage_id=f"r31-{dataset}-r{rnd.round_index}-c{index}",
                                   prepared=copy.deepcopy((legal_fit, validation)), **options)
                main = Model.load(path)
                ok, reason = lineage.continuation_check(report, cap["checkpoint"]["sha256"], digest(path))
                if not ok:
                    raise ValueError(reason)
                built = None
                model = main
                if spec["family"] != "mlp":
                    built = r27_aux.build_candidate(dataset, main.meta["task"], legal_fit, validation, main,
                                family_name=spec["family"], seed=main.meta["seed"], round_index=rnd.round_index,
                                plan={"enabled": True, "reason": "r31_experiment"}, parent_model=deployed_parent,
                                **({"regression_rule": r31_rul.regression_rule(dataset)} if dataset == "C" else {}))
                    result["auxiliary_trial"] = {"attached": built["attached"], "weight": built["weight"],
                                                  "reason": built["reason"], "parameters": built["family_params"],
                                                  "selection": built["selection"]}
                    if built["attached"]:
                        r27_aux.save_aux(output, built)
                        model = r27_aux.load_checkpoint_predictor(path)
                        if not isinstance(model, r27_aux.AuxBlendedModel):
                            raise ValueError("auxiliary_roundtrip_failed")
                        if is_rul and not np.allclose(model.predict(validation["x"]), built["model"].predict(validation["x"]),
                                                      rtol=1e-10, atol=1e-10):
                            raise ValueError("auxiliary_roundtrip_prediction_mismatch")
                artifacts = r27_aux.aux_inventory(output)
                artifact_bytes = path.stat().st_size + sum(item["bytes"] for item in artifacts.values())
                result["artifact_bytes"] = artifact_bytes
                if artifact_bytes > cap["limits"]["candidate_bytes"]:
                    raise ValueError("candidate_artifact_byte_budget")
                component = score_components(model, validation, path)
                if (component.get("aux") or {}).get("prediction_fallback"):
                    raise ValueError("auxiliary_inference_degraded")
                after = component["deployed"]
                if is_rul:
                    risk, passed, reason = r31_rul.assess(rnd, deployed_parent, model, validation, before, after)
                    gain = before["rmse"] - after["rmse"]
                    target = spec[r31_rul.GAIN]
                    configuration = {"fit_scope": spec["fit"], "fit_rows": len(legal_fit["ids"]),
                                     "fit_ids_sha256": hashlib.sha256(canonical(legal_fit["ids"]).encode()).hexdigest(),
                                     "sampling": report.get("sampling"), "overestimate_weight": report.get("overestimate_weight", 1)}
                    result.update(gain=gain, regression_feedback=r31_rul.compact_risk(risk))
                else:
                    risk = trial2_policy.gas_risk(rnd, deployed_parent, model, prepared=validation)
                    passed, reason = candidate_guard("A", before, after, after)
                    passed = passed and risk["passed"]
                    gain = after["macro_f1_fixed6"] - before["macro_f1_fixed6"]
                    target = spec["expected_macro_f1_gain"]
                    configuration = {"recipe": report["training_recipe"]["identity"], "fit": report["training_recipe"]["fit"]}
                    result["macro_f1_gain"] = gain
                result.update(status="validated", component=component, eligible_locally=passed,
                              guard_reason=(None if passed else reason or risk.get("decision_reason")) if is_rul
                                           else reason or risk.get("decision_reason"), risk=risk,
                              configuration={**configuration,
                                             "epochs": report["final_epochs"] - report["initial_epochs"],
                                             "learning_rate": report["learning_rate"],
                                             "steps": report["final_steps"] - report["initial_steps"]},
                              expected_gain_met=gain >= target)
                choices.append((result, output, report, built))
        except (ValueError, ArithmeticError, OSError, MemoryError, RuntimeError) as exc:
            result.update(status="failed", error_type=type(exc).__name__, error=str(exc)[:300])
        finally:
            result.update(finished_at=stamp(), cpu_seconds=time.process_time() - cpu,
                          wall_seconds=time.monotonic() - wall)
            json_file(root / f"candidate-{index}.json", result)
    selected = max(choices, key=ranking, default=None)
    return outcomes, selected

