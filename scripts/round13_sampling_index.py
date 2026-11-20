"""Round-thirteen cross-track sampling coverage index (protocol section 5.1).

Consolidates the per-track coverage registrations written by the three
industrial work packages into one machine-readable index, without copying any
raw data:

* gas   -- ``outputs/experiments/d5r13/gas-perf/sample-index.json``
           (9,840 row-level entries; per-round availability and actual training
           coverage; per-candidate repeat draws)
* engine-- ``outputs/experiments/d5r13/engine/coverage/per_machine_coverage.json``
* bearing-- ``outputs/experiments/d5r13/bearing/per-root-coverage.json``

It also folds in the sample-size / diversity ablation arms reported by the gas
track, and states explicitly what is *not* measured (so the index cannot be
read as a larger claim than the underlying runs support).

Usage:
    python scripts/round13_sampling_index.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r13/sampling-index"

GAS_INDEX = ROOT / "outputs/experiments/d5r13/gas-perf/sample-index.json"
GAS_RESULT = ROOT / "outputs/experiments/d5r13/gas-perf/result.json"
ENGINE_COVERAGE = (
    ROOT / "outputs/experiments/d5r13/engine/coverage/per_machine_coverage.json")
BEARING_COVERAGE = (
    ROOT / "outputs/experiments/d5r13/bearing/per-root-coverage.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def source_entry(path: Path, payload) -> dict:
    entry = {"path": path.relative_to(ROOT).as_posix(),
             "exists": path.is_file()}
    if path.is_file():
        entry["bytes"] = path.stat().st_size
        entry["sha256"] = sha256_file(path)
    entry["loaded"] = payload is not None
    return entry


def gas_section() -> dict:
    payload = load(GAS_INDEX)
    section = {"source": source_entry(GAS_INDEX, payload)}
    if not payload:
        section["status"] = "MISSING_OR_UNREADABLE"
        return section
    rounds = []
    for row in payload.get("per_round") or []:
        rounds.append({
            "round_index": row.get("round_index"),
            "available_unique_rows": row.get("available_unique_rows"),
            "trained_unique_rows_any_arm": row.get(
                "trained_unique_rows_any_arm"),
            "available_per_batch": row.get("available_per_batch"),
            "available_per_class": row.get("available_per_class"),
        })
    counts = payload.get("counts") or {}
    per_candidate = payload.get("per_candidate") or {}
    repeat = {}
    unique_rate = {}
    draw_concentration = {}
    for key, entry in per_candidate.items():
        if not isinstance(entry, dict):
            continue
        conc = entry.get("draw_concentration") or {}
        repeat[key] = entry.get("repeat_draws",
                                conc.get("n_repeat_draws"))
        unique_rate[key] = entry.get("unique_rate", conc.get("unique_rate"))
        draw_concentration[key] = {
            "n_selected": conc.get("n_selected"),
            "n_unique": conc.get("n_unique"),
            "unique_rate": conc.get("unique_rate"),
            "n_repeat_draws": conc.get("n_repeat_draws"),
            "max_repeat": conc.get("max_repeat"),
            "gini_draws": conc.get("gini_draws"),
            "top10_draw_share": conc.get("top10_draw_share"),
            "ess_draws": conc.get("ess_draws"),
            "sampling_source": entry.get("sampling_source"),
            "replication_matches_record": (
                entry.get("replication_validation") or {}).get(
                    "matches_record"),
            "per_batch_draws": entry.get("per_batch_draws"),
            "per_class_draws": entry.get("per_class_draws"),
        }
    rows = payload.get("rows") or []
    batch_coverage: dict[str, int] = {}
    class_coverage: dict[str, int] = {}
    for row in rows:
        batch = str(row.get("batch"))
        batch_coverage[batch] = batch_coverage.get(batch, 0) + 1
        cls = str(row.get("class"))
        class_coverage[cls] = class_coverage.get(cls, 0) + 1
    section.update({
        "status": "OK",
        "counts": counts,
        "n_row_records": len(rows),
        "per_round": rounds,
        "rows_per_batch": batch_coverage,
        "rows_per_class": class_coverage,
        "repeat_draws_per_candidate": repeat,
        "unique_rate_per_candidate": unique_rate,
        "draw_concentration_per_candidate": draw_concentration,
        "rules": payload.get("rules"),
        "unit_file_sha256": payload.get("unit_file_sha256"),
        "old_domain_fit_violations": counts.get("old_domain_fit_violations"),
    })
    return section


def gas_ablation() -> dict:
    payload = load(GAS_RESULT)
    if not payload:
        return {"status": "MISSING_OR_UNREADABLE"}
    raw_arms = payload.get("arms") or payload.get("results") or {}
    if isinstance(raw_arms, list):
        arms = {str(entry.get("arm_id")): entry
                for entry in raw_arms if isinstance(entry, dict)}
    else:
        arms = raw_arms
    wanted = ("ABL-dedup", "ABL-batch-class-stratified", "ABL-half-sample",
              "BUD-R6-e8", "BUD-R6-e12")
    table = {}
    for arm in wanted:
        entry = arms.get(arm) or {}
        if not entry:
            continue
        table[arm] = {
            "macro_f1": entry.get("E2_six_batch_equal_weight")
            or entry.get("macro_f1"),
            "E0_six_batch_equal_weight":
                entry.get("E0_six_batch_equal_weight"),
            "delta_vs_control": entry.get("delta_vs_A0")
            or entry.get("delta_vs_control"),
            "worst_batch": entry.get("worst_batch"),
            "unique_rate": entry.get("unique_rate"),
            "repeat_draws": entry.get("repeat_draws"),
            "gate_pass": entry.get("gate_pass"),
            "status": entry.get("status"),
            "check_failures": entry.get("check_failures"),
        }
    ablation_payload = payload.get("sampling_ablation")
    if isinstance(ablation_payload, dict):
        table["_sampling_ablation_summary"] = {
            key: ablation_payload.get(key)
            for key in ("note", "controlled_variables", "conclusion",
                        "extra_budget_triggered")
            if key in ablation_payload}
    return {"source": source_entry(GAS_RESULT, payload),
            "status": "OK" if table else "NO_ABLATION_ARMS_FOUND",
            "arms": table}


def engine_section() -> dict:
    payload = load(ENGINE_COVERAGE)
    section = {"source": source_entry(ENGINE_COVERAGE, payload)}
    if not payload:
        section["status"] = "MISSING_OR_UNREADABLE"
        return section
    machines = payload.get("machines") or []
    role_counts: dict[str, int] = {}
    scoring_rows = 0
    scoring_units = 0
    for row in machines:
        for role in set(row.get("roles") or []):
            role_counts[str(role)] = role_counts.get(str(role), 0) + 1
        if row.get("scoring_only_rows"):
            scoring_rows += int(row.get("scoring_only_rows") or 0)
    for entry in (payload.get("scoring_only") or {}).values():
        if isinstance(entry, dict):
            scoring_units += int(entry.get("machines") or 0)
            scoring_rows += int(entry.get("rows") or 0)
    dp = payload.get("decision_point_coverage") or {}
    dp_table = {}
    fitted_machines = 0
    fitted_rows = 0
    for key, entry in dp.items():
        if not isinstance(entry, dict):
            continue
        dp_table[key] = {
            "evaluate_event": entry.get("evaluate_event"),
            "fit_machines": entry.get("fit_machines"),
            "fit_rows": entry.get("fit_rows"),
        }
        fitted_machines = max(fitted_machines,
                              int(entry.get("fit_machines") or 0))
        fitted_rows = max(fitted_rows, int(entry.get("fit_rows") or 0))
    section.update({
        "status": "OK",
        "available_machines": payload.get("available_machines"),
        "available_rows": payload.get("available_rows"),
        "machines_fitted_in_any_decision_point": fitted_machines,
        "fitted_rows_total_at_latest_decision_point": fitted_rows,
        "machines_by_availability_role": role_counts,
        "machines_with_scoring_only_rows": sum(
            1 for row in machines if row.get("scoring_only_rows")),
        "scoring_only_rows_total": scoring_rows,
        "scoring_only_units_total": scoring_units,
        "repeat_draws": payload.get("repeat_draws"),
        "decision_point_coverage": dp_table,
        "scoring_only": payload.get("scoring_only"),
        "note": payload.get("note"),
        "data_quality_note": (
            "per-machine `fitted_in_decision_points` arrays are empty in the "
            "producer file; the aggregate fitted-machine and fitted-row counts "
            "below are derived from `decision_point_coverage` (max over the 12 "
            "decision points) and from the availability roles, not from that "
            "per-machine field"),
    })
    return section


def bearing_section() -> dict:
    payload = load(BEARING_COVERAGE)
    section = {"source": source_entry(BEARING_COVERAGE, payload)}
    if not payload:
        section["status"] = "MISSING_OR_UNREADABLE"
        return section
    roots = payload.get("roots") or {}
    by_role: dict[str, int] = {}
    fit_rows = 0
    scoring_rows = 0
    roots_out = {}
    for name, entry in roots.items():
        role = entry.get("r13_role")
        by_role[role] = by_role.get(role, 0) + 1
        fit_rows += int(entry.get("actually_fitted_rows") or 0)
        scoring_rows += int(entry.get("scoring_only_in_r13") or 0)
        roots_out[name] = {
            "condition": entry.get("condition"),
            "available": entry.get("available"),
            "available_rows": entry.get("available_rows"),
            "base_model_exposure": entry.get("base_model_exposure"),
            "legal_release_round": entry.get("legal_release_round"),
            "r13_role": role,
            "actually_fitted_rows": entry.get("actually_fitted_rows"),
            "scoring_only_in_r13": entry.get("scoring_only_in_r13"),
        }
    section.update({
        "status": "OK",
        "unit": payload.get("unit"),
        "sealed_unit_never_read": payload.get("sealed_unit_never_read"),
        "totals": payload.get("totals"),
        "sampling": payload.get("sampling"),
        "n_roots": len(roots),
        "roots_per_role": by_role,
        "actually_fitted_rows_total": fit_rows,
        "scoring_only_rows_total": scoring_rows,
        "roots": roots_out,
    })
    return section


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gas = gas_section()
    engine = engine_section()
    bearing = bearing_section()
    covered: list[str] = []
    missing: list[str] = []
    for name, section in (("gas", gas), ("engine", engine),
                          ("bearing", bearing)):
        (covered if section.get("status") == "OK" else missing).append(name)
    index = {
        "schema": "zxe-round13-sampling-index/1.0",
        "round": 13,
        "purpose": ("one place listing, per track, the available / actually "
                    "fitted / scoring-only sampling coverage, the repeat-draw "
                    "counts and the sample-size/diversity ablation; it copies no "
                    "raw data and adds no new experiment"),
        "tracks_covered": covered,
        "tracks_missing": missing,
        "gas": gas,
        "engine": engine,
        "bearing": bearing,
        "gas_ablation": gas_ablation(),
        "not_measured": [
            "no new independent batch or device was available this round, so "
            "the coverage-to-performance curve cannot be extended beyond the "
            "already released development stream",
            "per-row deduplicated cost in CPU seconds was recorded only for the "
            "gas ablation arms; engine and bearing report total fit cost, not "
            "per-row cost",
            "extra random seeds after the frozen ones do not add independent "
            "sample coverage and are counted as one source",
        ],
        "order_rule_reference": ("protocol.tracks.sampling_index.order_rule: "
                                 "seal -> feedback release -> fit eligibility "
                                 "-> effective"),
    }
    path = OUT / "sampling-index.json"
    path.write_text(json.dumps(index, ensure_ascii=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(path),
        "tracks_covered": covered,
        "tracks_missing": missing,
        "gas_counts": gas.get("counts"),
        "engine_available": {
            "machines": engine.get("available_machines"),
            "rows": engine.get("available_rows"),
            "fitted_machines":
                engine.get("machines_fitted_in_any_decision_point"),
        },
        "bearing_available": {
            "roots": bearing.get("n_roots"),
            "roles": bearing.get("roots_per_role"),
        },
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
