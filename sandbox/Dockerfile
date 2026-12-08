# Disposable environment for running the workspace tests. Build needs network; test runs have none.
FROM python:3.12-slim
RUN pip install --no-cache-dir pytest
WORKDIR /work
