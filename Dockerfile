# =============================================================================
# Stage 1: Builder - 构建依赖和应用
# =============================================================================
FROM python:3.11-slim AS builder

# 设置工作目录
WORKDIR /build

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# 安装 Python 依赖。构建 wheel 前必须先复制项目元数据和源码。
COPY pyproject.toml README.md ./
COPY mnemos/ ./mnemos/
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir build && \
    pip wheel --no-cache-dir --wheel-dir /build/wheels .

# =============================================================================
# Stage 2: Runtime - 最小化运行时镜像
# =============================================================================
FROM python:3.11-slim AS runtime

# 设置环境变量
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# 创建非 root 用户
RUN groupadd -r mnemos && useradd -r -g mnemos mnemos

# 安装运行时依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 从 builder 阶段复制 wheels
COPY --from=builder /build/wheels /tmp/wheels

# 安装应用依赖
RUN pip install --no-cache-dir /tmp/wheels/*.whl && \
    rm -rf /tmp/wheels

# JioNLP expands its bundled dictionaries on first use. Prepare them while
# the image is built so the non-root runtime can read them without writing.
RUN python -c "import jionlp as jio; from datetime import datetime; jio.ner.extract_time('明天', time_base=datetime(2026, 1, 1))"

# 复制应用代码
COPY --chown=mnemos:mnemos mnemos/ ./mnemos/
COPY --chown=mnemos:mnemos evaluation/ ./evaluation/
COPY --chown=mnemos:mnemos alembic/ ./alembic/
COPY --chown=mnemos:mnemos alembic.ini ./

# 切换到非 root 用户
USER mnemos

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 暴露端口
EXPOSE 8000

# 默认命令 (启动 API 服务)
CMD ["uvicorn", "mnemos.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

# =============================================================================
# Optional test target - only built by the Compose "test" profile
# =============================================================================
FROM runtime AS test

USER root
COPY pyproject.toml requirements-test.txt ./
RUN pip install --no-cache-dir -r requirements-test.txt
COPY --chown=mnemos:mnemos tests/ ./tests/
COPY --chown=mnemos:mnemos scripts/ ./scripts/
RUN chown -R mnemos:mnemos /app
USER mnemos

CMD ["pytest", "tests/unit", "--no-cov"]
