FROM python:3.12-slim

WORKDIR /opt/contest-harness
COPY contest_harness /opt/contest-harness/contest_harness

RUN pip install --no-cache-dir --default-timeout=120 --retries=5 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple numpy==1.26.4

WORKDIR /app
COPY app/harness.py /app/harness.py
COPY app/contest_submission.py /app/contest_submission.py
COPY app/assets /app/assets

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/contest-harness \
    CONTEST_SUBMISSION=contest_submission

ENTRYPOINT ["python3", "/app/harness.py"]
