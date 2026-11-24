"""Run a small paired R31 experiment on legal R20 development projections."""
import argparse
from contextlib import redirect_stderr
import json
import os
from pathlib import Path
import time

# Must be set before NumPy is imported, including in PyTRiO children.
for name in ("BASELINE_CPU_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "2"

import psutil

from run_r20_replay import Protocol, ReplayHost, ReplayRound
from r17_qwen import qwen_live
from baselines import r31_experiment
from contest_harness.errors import HarnessError
import contest_submission as submission

_LOCAL_JOB = None

MATRIX = {
    "G2-off-2048-compact": {"thinking": False, "tokens": 2048, "evidence": "compact"},
    "G2-on-2048-compact": {"thinking": True, "tokens": 2048, "evidence": "compact"},
    "G2-off-4096-compact": {"thinking": False, "tokens": 4096, "evidence": "compact"},
    "G2-off-2048-sections": {"thinking": False, "tokens": 2048, "evidence": "sections"},
}


def cap_local_process():
    process = psutil.Process()
    cpus = process.cpu_affinity()[:2]
    process.cpu_affinity(cpus)
    memory = 4 * 1024 ** 3
    if os.name != "nt":
        # On Linux use an externally enforced cgroup/Limits if strict resident
        # memory control is required. Address space is additionally bounded.
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        resource.setrlimit(resource.RLIMIT_AS, (memory if soft < 0 else min(soft, memory), hard))
        return {"affinity": cpus, "address_space_cap_bytes": memory}
    _windows_job_limit(memory)
    return {"affinity": cpus, "job_memory_cap_bytes": memory}


def _windows_job_limit(memory):
    import ctypes
    from ctypes import wintypes

    size = ctypes.c_size_t
    integer = ctypes.c_int64

    class BasicLimit(ctypes.Structure):
        _fields_ = [("per_process_time", integer), ("per_job_time", integer),
                    ("flags", wintypes.DWORD), ("minimum_working_set", size),
                    ("maximum_working_set", size), ("active_processes", wintypes.DWORD),
                    ("affinity", size), ("priority", wintypes.DWORD),
                    ("scheduling_class", wintypes.DWORD)]

    class ExtendedLimit(ctypes.Structure):
        _fields_ = [("basic", BasicLimit), ("io", ctypes.c_uint64 * 6),
                    ("process_memory_limit", size), ("job_memory_limit", size),
                    ("peak_process_memory", size), ("peak_job_memory", size)]

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    api.SetInformationJobObject.restype = wintypes.BOOL
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    api.AssignProcessToJobObject.restype = wintypes.BOOL
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    limit = ExtendedLimit()
    limit.basic.flags = 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
    limit.job_memory_limit = memory
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    if not (api.SetInformationJobObject(job, 9, ctypes.byref(limit), ctypes.sizeof(limit))
            and api.AssignProcessToJobObject(job, api.GetCurrentProcess())):
        error = ctypes.get_last_error()
        api.CloseHandle(job)
        raise ctypes.WinError(error)
    global _LOCAL_JOB
    _LOCAL_JOB = job


class LocalRound(ReplayRound):
    def history(self):
        return [dict(entry) for entry in self.host.history]

    def model(self, messages, **options):
        is_plan = bool(messages and messages[0]["content"].startswith("Plan experiments before training."))
        if self.arm in {"FIXTURE", "FIXTURE-AUX"}:
            if not is_plan:
                return super().model(messages, **options)
            from types import SimpleNamespace
            self.fixture_calls = getattr(self, "fixture_calls", 0) + 1
            candidates = []
            for epochs, rate in ((1, 0.0006), (2, 0.0012)):
                candidates.append({"family": "mlp", "features": r31_experiment.FEATURES,
                                   "fit": "authorized_cumulative_fit", "sampling": "boundary_quota",
                                   "epochs": epochs, "learning_rate": rate, "history_share": None,
                                   "expected_macro_f1_gain": 0.002, "risk": "Inspect each class recall."})
            plan = {"schema": r31_experiment.SCHEMA, "diagnosis": "Check class performance on current validation.",
                    "evidence_ids": ["incumbent", "capability"],
                    "hypothesis": "Milder updates can preserve class recall and increase fixed-six Macro-F1.",
                    "action": "TRAIN", "candidate_count": len(candidates),
                    "estimated_work_units": sum(c["epochs"] for c in candidates), "candidates": candidates}
            if self.arm == "FIXTURE-AUX":
                candidates[:] = [dict(candidates[0], family="extra_trees")]
                plan.update(candidate_count=1, estimated_work_units=5)
            if self.fixture_calls == 1:
                plan["estimated_work_units"] = -1  # Exercise receipt-backed revision.
            return SimpleNamespace(call_id=f"fixture-{self.round_index}-{self.fixture_calls}",
                response={"choices": [{"message": {"content": json.dumps(plan)}, "finish_reason": "stop"}]})
        if self.arm == "G0":
            return super().model(messages, **options)
        # This only emulates the SDK host's system context injection. It has
        # no platform endpoint or official trial account.
        system = (f"Task {self.dataset_key} round {self.round_index}. {self.prompt} "
                  "Only the current authorized FIT can be used to train. Public validation is for assessment.")
        if self.shim is None:
            self.shim = qwen_live.RoundShim(dataset_key=self.dataset_key, round_index=self.round_index,
                model_name=self.model_name, max_output_tokens=self.max_output_tokens,
                validation_path=self.data.validation_path, checkpoint_sha256=self.parent.checkpoint_sha256,
                provider=self.provider, model_id=self.model_name, batch=self.arm,
                label_prefix=f"a-simulated-{self.arm}", prompt_version=self.prompt_version)
        try:
            return self.shim.model([{"role": "system", "content": system}, *messages], **options)
        except qwen_live.LiveCallError as exc:
            raise HarnessError(exc.record.get("error_code") or "LOCAL_LIVE_CALL_FAILED") from exc


def run_arm(args, protocol, projections, arm, provider):
    root = args.output / arm
    root.mkdir()
    (root / "work").mkdir()
    host = ReplayHost(protocol, root)
    os.environ.update(CONTEST_WORK=str(root / "work"), CONTEST_TRIAL2="1", CONTEST_R25_MODE="fixed",
                      CONTEST_GAS_HISTORY="off", CONTEST_R31_PLANNER="1" if arm.startswith("G2") or arm in {"FIXTURE", "FIXTURE-AUX"} else "0",
                      CONTEST_TRAINING_POLICY="qwen" if arm == "G1" else "legacy",
                      CONTEST_OBSERVE_ROUNDS="1", CONTEST_ON_DEMAND="1")
    os.environ.pop("CONTEST_R19_ARM_" + args.task, None)
    for number, paths, projection in projections:
        # R1 is paired. Subsequent rounds are branch replays and require
        # matching parent digests before any cross-arm comparison.
        rnd = LocalRound(host, round_index=number, parent_artifact=host.artifacts[host.parent_id],
                         train_path=paths["train"], validation_path=paths["validation"],
                         state_source=host.state_source(number), reply="KEEP", call_prefix=f"r31-{arm}")
        rnd.dataset_key = args.task
        rnd.task = {"task": protocol.model.meta["task"]}
        rnd.r20_projection = projection
        rnd.max_output_tokens = 16384
        rnd.model_name = qwen_live.MODELS["27b"]
        rnd.wall_seconds = args.wall
        rnd.prompt = args.prompt or f"Improve {args.task} on authorized public validation while preserving risk controls, parent lineage and SDK contract."
        rnd.prompt_version = "local-task-objective" if not args.prompt else "provided-host-prompt"
        rnd.r31_planner_config = MATRIX.get(arm, {})
        rnd.r31_candidate_slots = 2 if arm == "FIXTURE" else 1
        rnd.arm, rnd.provider, rnd.shim = arm, provider, None
        cpu = time.process_time()
        wall = time.monotonic()
        error = None
        with (root / f"round-{number:02d}.events.jsonl").open("x", encoding="utf-8") as events:
            try:
                with redirect_stderr(events):
                    submission.train(rnd)
            except HarnessError as exc:
                error = exc.code
        result = {"arm": arm, "task": args.task, "round": number, "projection": projection, "error": error,
                  "cpu_seconds": time.process_time() - cpu, "wall_seconds": time.monotonic() - wall,
                  "lifetime_peak_rss_bytes": getattr(psutil.Process().memory_info(), "peak_wset", None),
                  "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
                  "model_receipt_kind": "mock_host" if arm in {"G0", "FIXTURE", "FIXTURE-AUX"} else "pytrio",
                  "calls": rnd.shim.records if rnd.shim else [], "artifact_id": rnd.candidate_id,
                  "completed": len(rnd.finish_calls) == 1}
        if result["completed"]:
            record = rnd.state_saved / f"{args.task}-r{number:02d}" / "decision.json"
            decision = json.loads(record.read_bytes())
            result.update({key: decision.get(key) for key in
                ("local_public_parent", "local_public_candidate", "deterministic_guard_passed",
                 "candidate_guard_reason", "selected_artifact_id", "training_decision", "r31_experiment",
                 "r19_continuation", "experiment", "gas_key_class_risk", "predictors", "regression_layer_risk", "device_guard")})
            result["selected_metrics"] = (result["local_public_candidate"] if
                rnd.candidate_id is not None and rnd.candidate_id == result["selected_artifact_id"] else
                result["local_public_parent"])
            # Carry genuine history and feedback without imposing an artificial
            # parent. Subsequent cross-arm cases are paired only when parent
            # identity remains the same (reported below).
            if result["selected_artifact_id"]:
                host.parent_id = result["selected_artifact_id"]
            host.state_sources[number + 1] = rnd.state_saved
            host.history.append({"id": f"{arm}/r{number}", "round": number,
                                 **rnd.finish_calls[0]})
        r31_experiment.json_file(root / f"round-{number:02d}.json", result)
        print(arm, number, result["completed"], error, result.get("selected_metrics"), flush=True)
        if error:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol-dir", "baseline", "data", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--task", choices=("A", "B", "C"), default="A")
    parser.add_argument("--arms", nargs="+", choices=("G0", "G1", "FIXTURE", "FIXTURE-AUX", *MATRIX), required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 2), default=1)
    parser.add_argument("--wall", type=int, default=120)
    parser.add_argument("--gateway-timeout-s", type=int, default=25)
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if args.gateway_timeout_s < 5 or args.gateway_timeout_s + 20 >= args.wall:
        parser.error("gateway timeout must leave time for the bridge and round completion")
    if args.task != "A" and args.arms != ["G0"]:
        parser.error("B/C pilot runs the production path only")
    args.output.mkdir(parents=True)
    caps = cap_local_process()
    qwen_live.EVID = args.output / "model-evidence"
    qwen_live.LEDGER = qwen_live.EVID / "calls.jsonl"
    qwen_live.RAW_CALLS = qwen_live.EVID / "raw"
    qwen_live.PAYLOAD_DIR = qwen_live.EVID / "payloads"
    qwen_live.PROVIDER_AUDIT = qwen_live.EVID / "provider"
    live = any(arm == "G1" or arm.startswith("G2") for arm in args.arms)
    provider = None
    if live:
        qwen_live.assert_live_enabled()
        provider = qwen_live.build_provider(qwen_live.MODELS["27b"], max_tokens=4096,
                                          thinking=False, max_calls=20, timeout_s=args.gateway_timeout_s)
        provider.config["bridge_overhead_s"] = 10
    r31_experiment.json_file(args.output / "conditions.json", {"resources": caps, "arms": args.arms,
                            "sdk": __import__("contest_harness").__file__, "scope": "A_SIMULATED",
                            "matrix": MATRIX, "max_rounds": args.rounds,
                            "paired_candidate_slots": 1, "max_work_units": 5})
    protocol = Protocol(args.protocol_dir, "high_utilization", args.task, args.baseline, args.data)
    projections = [(number, *protocol.project(number, args.output / f"projection-{number:02d}"))
                   for number in range(1, args.rounds + 1)]
    for arm in args.arms:
        run_arm(args, protocol, projections, arm, provider)


if __name__ == "__main__":
    main()

