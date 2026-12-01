# Standalone reproducible Dockerfile for zhixun-v54:final-20261130
# Builds an equivalent runtime image directly from this directory (正式版本/).
# Note: The formally submitted harness.tar was built by layering the 8 updated
# Python modules onto base image `zhixun-r32-p9-c-stage31:trial-20261129-final`;
# every file under ./app/ is SHA-256 byte-identical to /app in the submitted image
# (verified in SHA256SUMS.txt).

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm -f /tmp/requirements.txt

# Install official contest-harness SDK 1.0.5 (place wheel/source in ./sdk if rebuilding offline)
# RUN pip install --no-cache-dir contest-harness==1.0.5

COPY app/ /app/

ENV PYTHONPATH=/app \
    CONTEST_SUBMISSION=p9_c_stage3_submission \
    CONTEST_STAGE31_MODE=combined-fast-io \
    CONTEST_TRIAL2=1 \
    CONTEST_TRAINING_POLICY=legacy \
    CONTEST_R25_MODE=fixed \
    CONTEST_GAS_RECIPE=legacy \
    CONTEST_GAS_HISTORY=off \
    CONTEST_AUX_MODE=off \
    CONTEST_OBSERVE_ROUNDS=1 \
    CONTEST_ON_DEMAND=0 \
    CONTEST_P7_WORK_BUDGET=10 \
    CONTEST_P7_MAX_SLOTS=2 \
    ZHIXUN_P7_HYBRID=1 \
    BASELINE_CPU_THREADS=1 \
    CONTEST_TREE_THREADS=1 \
    CUDA_VISIBLE_DEVICES= \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    LOKY_MAX_CPU_COUNT=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["python3", "/app/harness.py"]
CMD ["describe"]
