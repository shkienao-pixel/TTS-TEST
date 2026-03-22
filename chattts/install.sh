#!/bin/bash
# ============================================================
# ChatTTS 安装脚本 (macOS)
# ============================================================
set -e

echo "=== 安装 ChatTTS ==="

# 创建独立虚拟环境
python3 -m venv venv_chattts
source venv_chattts/bin/activate

pip install --upgrade pip

# 安装 ChatTTS（包含所有依赖）
pip install chattts

# macOS 上安装 CPU 版本 PyTorch（如未安装）
python -c "import torch; print(f'PyTorch: {torch.__version__}')" || \
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# 验证安装
python -c "
import ChatTTS
print('ChatTTS 安装成功 ✓')
"

# 音频处理工具
pip install soundfile psutil

echo "=== ChatTTS 安装完成 ==="
echo "激活环境: source venv_chattts/bin/activate"
echo "注意：首次运行 demo.py 时会自动下载模型（约 1GB）"
