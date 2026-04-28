#!/usr/bin/env bash
# ============================================================
# 镜像打包导出脚本（在联网机器构建，导出给离线环境使用）
# ============================================================
set -euo pipefail

IMAGE_NAME="asr-tts-service:202601"
OUTPUT="asr-tts-service.tar.gz"

echo "[1/3] 构建镜像..."
docker build -t "$IMAGE_NAME" "."

echo "[2/3] 导出镜像: $OUTPUT"
docker save "$IMAGE_NAME" | gzip > "$OUTPUT"

SIZE=$(du -sh "$OUTPUT" | cut -f1)
echo "[3/3] ✓ 完成，文件大小: $SIZE"