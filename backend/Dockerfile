FROM python:3.12-slim

WORKDIR /app

# 1 watek na obliczenia torch/numpy: wiele sesji = wiele watkow, bez przeciazania CPU
ENV PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    RPS_MAX_SESSIONS=30

COPY requirements.txt .
# torch w wersji CPU (~200 MB zamiast kilku GB z CUDA) - serwer tylko odpala model
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY app/ app/

EXPOSE 8000

# --ws-max-size: klient wysyla tylko male komendy JSON
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "4096"]
