FROM python:3.12-slim

WORKDIR /app

# 1 thread for torch/numpy math: many sessions = many threads, without overloading the CPU
ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    RPS_MAX_SESSIONS=30

COPY requirements.txt .
# CPU build of torch (~200 MB instead of several GB with CUDA) - the server only runs the model
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY app/ app/

EXPOSE 8000

# --ws-max-size: the client only sends small JSON commands
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "4096"]
