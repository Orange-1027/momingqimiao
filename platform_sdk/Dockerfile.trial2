ARG SDK_BASE=zhixun-r11-sdk:r4-guard-final-20261118
ARG PYTHON_BASE=python:3.11-slim
FROM ${SDK_BASE} AS deps
USER root
COPY sdk/ /opt/sdk104/
RUN /opt/official/bin/python -m pip install --no-index --no-deps --no-build-isolation /opt/sdk104 \
    && find /opt/official/lib/python3.11/site-packages/numpy -type d -name tests -prune -exec rm -rf {} +
FROM ${PYTHON_BASE}
WORKDIR /app
COPY --from=deps /opt/official /opt/official
COPY runtime/ /app/
ENV PATH="/opt/official/bin:${PATH}" PYTHONPATH=/app \
    CONTEST_SUBMISSION=contest_submission CONTEST_TRIAL2=1 \
    CONTEST_TRAINING_POLICY=qwen CONTEST_STRATEGY_THINKING=0 \
    CONTEST_GAS_RECIPE=legacy CONTEST_GAS_HISTORY=state \
    CONTEST_GAS_HISTORY_PROJECTION=incremental \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
CMD ["describe"]
