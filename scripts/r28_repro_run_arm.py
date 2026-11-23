"""R28-A verification wrapper: run the R25/R27 benchmark with a forced R27 mode.

Why this exists
---------------
``scripts/run_r25_benchmark.py`` clears every inherited ``CONTEST_*`` variable and
only exports ``CONTEST_R27_MODE`` when ``--r27-mode`` is not ``"off"``.  Commit
``1d2714b`` (R27 finalisation, *after* the R27 final runs) changed
``platform_sdk/r27_aux.py`` so that an unset mode resolves to per-dataset
registered defaults (``DEFAULT_MODES = {A: off, B: auto, C: off}``).  Therefore
an *exact-flag* rerun of the R27 ``E1-B`` arm (``--r27-mode off``) would silently
execute nested-family ``auto`` on B and no longer reproduce the R27 record.

This wrapper forces the effective R27 mode **after** importing ``r27_aux`` and
**before** the benchmark runner imports ``contest_submission``, so everything
else (data protocol, training recipes, gates, env clearing) stays byte-identical
to the frozen runner.  It is verification scaffolding only; it does not modify
the platform or the runner.

Usage
-----
    python scripts/r28_repro_run_arm.py --force-r27-mode off -- <run_r25_benchmark args>

The runner's ``frozen-config.json`` still records the un-patched file hashes;
the wrapper writes no extra files itself.  Callers should record the override in
their own provenance note (see ``outputs/experiments/r28-repro/_provenance/``).
"""
import runpy
import sys
from pathlib import Path


def main(argv):
    if "--" not in argv:
        raise SystemExit("usage: r28_repro_run_arm.py --force-r27-mode MODE [--force-r27-family F] -- <runner args>")
    split = argv.index("--")
    wrapper_args, runner_args = argv[:split], argv[split + 1:]
    mode = family = None
    start_round = None
    index = 0
    while index < len(wrapper_args):
        token = wrapper_args[index]
        if token == "--force-r27-mode":
            mode = wrapper_args[index + 1]
            index += 2
        elif token == "--force-r27-family":
            family = wrapper_args[index + 1]
            index += 2
        elif token == "--force-r27-start-round":
            start_round = int(wrapper_args[index + 1])
            index += 2
        else:
            raise SystemExit("unknown wrapper argument: %s" % token)
    if mode not in ("off", "fixed", "auto"):
        raise SystemExit("--force-r27-mode must be off|fixed|auto")

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "platform_sdk/sdk"), str(root / "scripts"),
                    str(root / "platform_sdk"), str(root / "src")]
    import r27_aux

    forced_mode = {"r27_mode": mode, "r27_mode_source": "forced_by_r28_repro_wrapper"}
    r27_aux.mode = lambda: dict(forced_mode)
    r27_aux.dataset_mode = lambda dataset: dict(forced_mode)
    if family is not None:
        forced_family = {"r27_family": family, "r27_family_source": "forced_by_r28_repro_wrapper"}
        r27_aux.family = lambda task: dict(forced_family)
    if start_round is not None:
        r27_aux.start_round = lambda dataset=None: start_round
        r27_aux.start_round_source = lambda: "forced_by_r28_repro_wrapper"
    sys.argv = [str(root / "scripts/run_r25_benchmark.py")] + runner_args
    runpy.run_path(str(root / "scripts/run_r25_benchmark.py"), run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
