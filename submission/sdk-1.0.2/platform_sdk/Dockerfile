ARG BASE_IMAGE=zhixun-r11-delivery:local
FROM ${BASE_IMAGE}
WORKDIR /app
ENV PATH="/opt/official/bin:${PATH}" \
    PYTHONPATH=/app \
    CONTEST_SUBMISSION=contest_submission \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY sdk/pyproject.toml sdk/README.md /opt/contest-sdk/
COPY sdk/contest_harness /opt/contest-sdk/contest_harness
RUN /opt/official/bin/python -m pip install --no-index --no-deps --no-build-isolation /opt/contest-sdk
COPY sdk/template/harness.py contest_submission.py /app/
COPY baselines /app/baselines
RUN rm -f /opt/zhixun/outputs/d0-1/baseline/A/checkpoint.npz
USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
CMD ["describe"]
