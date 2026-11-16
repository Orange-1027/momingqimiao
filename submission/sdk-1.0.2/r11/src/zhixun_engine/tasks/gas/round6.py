"""Round-six decision and replay experiments using the frozen gas driver."""

from collections import Counter, defaultdict

import numpy as np

from zhixun_engine.harness.live_stream import DecisionRecord
from zhixun_engine.harness.training_opportunity import affected_events
from zhixun_engine.tasks.gas.stream_driver import GasStreamDriver, _replay_fit_samples


class Round6GasDriver(GasStreamDriver):
    def trigger(self, *, event, arm_metrics, static_metrics, history, trigger_rule):
        config = self.config["round6"]
        if not affected_events(current=event.arrival_order,
                               scored_horizon=int(config["scored_horizon"])):
            return DecisionRecord("KEEP", "RULE", "Gate leaves no scoring window",
                                  reason_code="NO_EFFECTIVE_SCORED_EVENT")
        frozen = super().trigger(event=event, arm_metrics=arm_metrics,
                                 static_metrics=static_metrics, history=history,
                                 trigger_rule=trigger_rule)
        if config["policy"] == "horizon_only":
            return frozen

        previous = [row for row in history if row.get("judgeable")
                    and row["arrival_order"] < event.arrival_order]
        prior_classes = {name for row in previous
                         for name, stats in row["scores"]["E2"]["classes"].items()
                         if stats["support"] >= 20}
        new_classes = [name for name, stats in arm_metrics["classes"].items()
                       if name not in prior_classes and stats["support"] >= 20]
        c4 = arm_metrics["classes"]["4"]
        risk = c4["support"] >= 20 and c4["recall"] <= 0.5
        change = 0.0
        if previous:
            old = previous[-1]["scores"]["E2"]["classes"]
            now = arm_metrics["classes"]
            old_total = sum(row["support"] for row in old.values())
            now_total = sum(row["support"] for row in now.values())
            change = 0.5 * sum(abs(now[name]["support"] / now_total -
                                   old[name]["support"] / old_total) for name in now)
        expand = bool(new_classes) and change >= 0.20
        first = not previous
        if first or risk or expand:
            return DecisionRecord(
                "TRAIN", "RULE",
                f"bootstrap={first}, class4_risk={risk}, "
                f"new_supported_classes={new_classes}, class_mix_tv={change:.4f}",
                preset_id=self.config["fit_rule"]["presets"][0]["preset_id"],
                reason_code="SUPPORTED_UPDATE")
        return DecisionRecord("KEEP", "RULE",
                              f"class4_risk={risk}, new_supported_classes={new_classes}, "
                              f"class_mix_tv={change:.4f}",
                              reason_code="WAIT_FOR_UPDATE_EVIDENCE")

    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        recent = preset.get("round6_recent_replay", False) and round_index > 1
        if not recent:
            return super().train_candidate(
                base=base, fit_samples=fit_samples, preset=preset, out_dir=out_dir,
                candidate_id=candidate_id, round_index=round_index)

        quotas = Counter(int(sample.label) for sample in
                         _replay_fit_samples(fit_samples, preset["replay"]))
        by_class = defaultdict(list)
        for sample in fit_samples:
            by_class[int(sample.label)].append(sample)
        latest = max(sample.source_event_id for sample in fit_samples
                     if sample.source_event_id != "init_fit")
        rng = np.random.default_rng(42)
        selected = []
        for label, count in sorted(quotas.items()):
            rows = by_class[label]
            weights = np.asarray([2.0 if sample.source_event_id == latest else 1.0
                                  for sample in rows])
            weights /= weights.sum()
            # Prefer unique rows, then duplicate only if the frozen quota
            # exceeds the available class support.
            unique = rng.choice(len(rows), size=min(count, len(rows)),
                                replace=False, p=weights)
            extra = rng.choice(len(rows), size=max(0, count - len(rows)), p=weights)
            selected.extend(rows[index] for index in np.concatenate((unique, extra)))
        if len(selected) != len(fit_samples):
            raise ValueError("Replay changed the frozen sample count")
        candidate = super().train_candidate(
            base=base, fit_samples=selected, preset={**preset, "replay": ""},
            out_dir=out_dir, candidate_id=candidate_id, round_index=round_index)
        candidate.fit_summary["round6_replay"] = {
            "latest_source_event": latest, "latest_weight": 2.0,
            "class_quotas": dict(quotas), "selected_rows": len(selected),
            "source_counts": dict(Counter(row.source_event_id for row in selected)),
        }
        return candidate
