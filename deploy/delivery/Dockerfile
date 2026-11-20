# ZhiXun Engine eleventh-round delivery candidate image (actual Harness, not only
# the official protocol test harness).  Build from the repository root:
#
#   docker build -f deploy/delivery/Dockerfile -t zhixun-r11-delivery:local .
#
# Runtime contract (all inputs are mounts, nothing host-specific is baked in):
#   /baseline :ro   official CPU packages (cpu-a/b/c-guide-20261110-v1)
#   /data     :ro   raw A-package data root
#   /out             writable state / experiment output root
#   /evidence :ro   optional extra read-only evidence for prediction acceptance
#
# Two isolated environments are intentional: the Harness runs on the pinned
# main-environment lock (numpy 2.1.3), while the official packages declare
# numpy 1.26.4 and must be run with their own interpreter.
# syntax=docker/dockerfile:1

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# xgboost needs the GNU OpenMP runtime; nothing else is required at runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Harness environment: pins from requirements.lock.txt [ENV main].
# xgboost is installed with --no-deps because its default dependency set pulls
# the NVIDIA CUDA runtime (~417 MiB) which is unusable in the no-GPU target
# environment; numpy/scipy are already present.
RUN python -m venv /opt/harness \
    && /opt/harness/bin/pip install --upgrade pip==24.0 \
    && /opt/harness/bin/pip install \
        numpy==2.1.3 scikit-learn==1.5.2 scipy==1.17.1 joblib==1.6.0 \
        psutil==7.2.2 pillow==12.0.0 threadpoolctl==3.8.0 pyyaml==6.0.3 \
    && /opt/harness/bin/pip install --no-deps xgboost==3.2.0

# Official-package environment: the official design requires numpy 1.26.4.
# ``worker-python`` is a de-referenced copy of the venv interpreter: the stream
# drivers call ``Path(worker_python).resolve()``, which would follow the venv's
# ``python -> /usr/local/bin/python`` symlink and lose the venv site-packages on
# Linux; the copy still detects /opt/official through pyvenv.cfg.
RUN python -m venv /opt/official \
    && /opt/official/bin/pip install --upgrade pip==24.0 \
    && /opt/official/bin/pip install numpy==1.26.4 \
    && cp -L /opt/official/bin/python /opt/official/bin/worker-python \
    && chmod 755 /opt/official/bin/worker-python

# Cross-OS artifact determinism.
# ``zipfile.ZipInfo`` defaults ``create_system`` to 0 on Windows and 3 on POSIX, so
# the *same* checkpoint written by the (unmodified) official ``Model.save`` hashes
# differently on Linux and Windows.  The evidence binding records the Windows-
# produced byte sha.  Both in-image interpreters (the Harness driver process that
# materialises official-format candidates, and the official worker environment)
# therefore pin the field to 0 via sitecustomize; this changes ZIP metadata only,
# never model content or official logic.
RUN for env in /opt/harness /opt/official; do \
        printf '%s\n' \
            'import zipfile as _zipfile' \
            '_orig_init = _zipfile.ZipInfo.__init__' \
            'def _init(self, *args, **kwargs):' \
            '    _orig_init(self, *args, **kwargs)' \
            '    self.create_system = 0' \
            '_zipfile.ZipInfo.__init__ = _init' \
            > "$env/lib/python3.11/site-packages/sitecustomize.py"; \
    done

WORKDIR /opt/zhixun
COPY src ./src
COPY scripts ./scripts
COPY configs ./configs
COPY deploy ./deploy
COPY requirements.lock.txt README.md AGENTS.md ./
# Frozen runtime resources required by the delivery entries (initial official
# artifacts, D0-4 freeze manifest, T1 index/freeze).  These are fixed resources,
# not dynamic run records; the build driver assembles and digests this allowlist.
COPY outputs ./outputs

ENV PYTHONPATH=/opt/zhixun/src \
    BASELINE_ROOT=/baseline \
    ZHIXUN_DATA_ROOT=/data \
    ZHIXUN_WORKER_PYTHON=/opt/official/bin/worker-python \
    CUDA_VISIBLE_DEVICES="" \
    OPENBLAS_NUM_THREADS=2 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

# The image runs without network; the acceptance driver re-checks that this is
# true inside the container before trusting any measurement.
ENTRYPOINT ["/opt/harness/bin/python"]
CMD ["scripts/round11_delivery.py", "--help"]
