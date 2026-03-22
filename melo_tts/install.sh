#!/bin/bash
# ============================================================
# MeloTTS 安装脚本 (macOS)
# ============================================================
set -e

echo "=== 安装 MeloTTS ==="

# 创建独立虚拟环境
python3 -m venv venv_melo
source venv_melo/bin/activate

# 升级 pip
pip install --upgrade pip

# 安装 MeloTTS
pip install melo-tts

# 安装中文语言包
python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')" || true

# 验证安装
python -c "from melo.api import TTS; print('MeloTTS 安装成功 ✓')"

echo "=== 安装完成 ==="
echo "激活环境: source venv_melo/bin/activate"
