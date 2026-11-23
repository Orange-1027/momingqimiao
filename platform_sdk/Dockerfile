ARG BASE_IMAGE=zhixun-r11-delivery:local
FROM ${BASE_IMAGE}
ARG TRAINING_POLICY=legacy
ARG R25_MODE=fixed
ARG AUX_MODE=off
ARG B_TEMPER=0.995
WORKDIR /app
ENV PATH="/opt/official/bin:${PATH}" \
    PYTHONPATH=/app \
    CONTEST_TRAINING_POLICY=${TRAINING_POLICY} \
    CONTEST_R25_MODE=${R25_MODE} \
    CONTEST_SUBMISSION=contest_submission \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY sdk/pyproject.toml sdk/README.md /opt/contest-sdk/
COPY sdk/contest_harness /opt/contest-sdk/contest_harness
RUN /opt/official/bin/python -m pip install --no-index --no-deps --no-build-isolation /opt/contest-sdk
COPY sdk/template/harness.py contest_submission.py round_decision.py training_strategy.py r25_strategy.py r27_aux.py aux_family.py numpy_family.py r28_bearing_family.py r25-risk.json lineage.py r3_history_guard.py r17_budget.py trial2_policy.py trial2-gas-risk.json eval_adequacy.py aux_models.py /app/
COPY baselines /app/baselines
COPY aux /app/aux
ENV CONTEST_AUX_MODE=${AUX_MODE} \
    CONTEST_AUX_DIR=/app/aux \
    CONTEST_B_TEMPER=${B_TEMPER}
RUN rm -f /opt/zhixun/outputs/d0-1/baseline/A/checkpoint.npz
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
CMD ["describe"]
