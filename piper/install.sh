#!/bin/bash
# ============================================================
# Piper TTS 安装脚本 (macOS) - Baseline 模型
# ============================================================
set -e

echo "=== 安装 Piper TTS ==="

# 创建独立虚拟环境
python3 -m venv venv_piper
source venv_piper/bin/activate

pip install --upgrade pip
pip install piper-tts psutil soundfile

# 下载中文模型（zh_CN-huayan-medium 自然度最好）
MODELS_DIR="models"
mkdir -p "$MODELS_DIR"

echo "下载中文语音模型..."
# Piper 中文模型：huayan-medium（推荐）
MODEL_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/zh/zh_CN/huayan/medium"
curl -L -o "$MODELS_DIR/zh_CN-huayan-medium.onnx" \
    "${MODEL_BASE}/zh_CN-huayan-medium.onnx"
curl -L -o "$MODELS_DIR/zh_CN-huayan-medium.onnx.json" \
    "${MODEL_BASE}/zh_CN-huayan-medium.onnx.json"

echo "模型下载完成: $MODELS_DIR/"

# 验证安装
python -c "from piper import PiperVoice; print('Piper 安装成功 ✓')"

echo "=== Piper 安装完成 ==="
echo "激活环境: source venv_piper/bin/activate"
