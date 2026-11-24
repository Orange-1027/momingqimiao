FROM python:3.11.18-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535
WORKDIR /research
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/research.lock
RUN python -m pip install --no-cache-dir -r /tmp/research.lock && python -m pip check
CMD ["python", "--version"]
