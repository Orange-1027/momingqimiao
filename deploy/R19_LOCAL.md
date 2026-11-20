# R19 local release

The development protocol is in `configs/experiments/r19_a_simulated.json`. The simulator starts from the three SHA-pinned official checkpoints, continues only with FIT data released by that round, and keeps current and historical validation outside fitting. The arrival schedule and label mappings are local simulation conventions. The platform-side training entry uses the FIT projection mounted by the host. R3 gas history recovery remains opt-in for a host that explicitly authorizes and identifies historical FIT rows.

## Build, check and restore

Run these commands from the repository root with Docker Desktop running. `selection.json` is the development selection that was frozen before evaluation. The build helper verifies the two locally available base images and SDK archive. Platform SDK 1.0.2 source remains available in `platform_sdk/sdk` behind the older build.

```powershell
python deploy/build_r19.py --sdk <sdk-1.0.4.tar.gz> --selection <selection.json>
docker run --rm --network none --read-only --cpus 4 --memory 8g zhixun-engine:r19-local describe
python deploy/verify_r19_container.py --baseline <official-package-root> --output <new-path>
```

The portable release can be loaded directly with `docker load -i zhixun-engine-r19-local.tar`. Compare SHA-256 hashes with the release manifest before loading. Run the same `describe` command after loading. Next-round inference must use the checkpoint selected by the host. The three separately exported `A_SIMULATED` checkpoints are local reproducibility artifacts.

Import the Git bundle on Linux or a WSL Linux filesystem. The preexisting tracked `platform_sdk/aux` name collides with a Windows reserved filename when checking out a fresh worktree.

```bash
git clone -b dev/a-simulated-r19 /path/to/zhixun-engine-r19.bundle zhixun-engine-r19
git -C zhixun-engine-r19 log -1 --oneline
```

The known local R18 rollback image is `zhixun-r11-sdk:r18-candidate` at image ID `sha256:513ca56de562d3b1b83f1b609eb045d502859338f972ea238fe17c151a7f3e2e`. For SDK 1.0.4 testing, the prior local recovery image is `zhixun-r11-sdk:official-trial2-sdk104-20261118`. Restore the matching source, image and confirmed state together. A platform round may select an eligible previous artifact after rechecking the public projection and requiring the host acknowledgement.

The platform integration still requires host confirmation of candidate scoring through the submission predict entry, effective limits, prior artifact restoration, and the authoritative release schedule. The model capsule contains the runtime and SDK. The official parent and round data are host-provided.
