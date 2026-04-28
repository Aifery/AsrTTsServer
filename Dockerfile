# ── Stage 1: 依赖构建层 ─────────────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# 只装构建工具
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ && \
    rm -rf /var/lib/apt/lists/*

# 先复制 requirements，利用 Docker 缓存层
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: 运行时层（最小化）────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

WORKDIR /app

# 运行时系统依赖（音频处理最小集）
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 从 builder 层复制已安装的 Python 包
COPY --from=builder /install /usr/local

# 复制应用代码
COPY app/ ./app/

# 创建模型挂载点（实际文件通过 volume 挂载）
RUN mkdir -p /models/tts /models/asr

# 非 root 用户运行
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app /models
USER appuser

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
