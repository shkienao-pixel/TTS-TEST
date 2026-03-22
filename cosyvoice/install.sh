#!/bin/bash
# ============================================================
# CosyVoice 安装脚本 (macOS)
# ============================================================
set -e

echo "=== 安装 CosyVoice ==="

# 检查 git-lfs
if ! command -v git-lfs &> /dev/null; then
    echo "安装 git-lfs..."
    brew install git-lfs
    git lfs install
fi

# 创建独立虚拟环境
python3 -m venv venv_cosyvoice
source venv_cosyvoice/bin/activate

pip install --upgrade pip

# 克隆 CosyVoice 仓库
if [ ! -d "CosyVoice" ]; then
    git clone https://github.com/FunAudioLLM/CosyVoice.git
    cd CosyVoice
    git submodule update --init --recursive
    cd ..
fi

cd CosyVoice

# 安装依赖（macOS CPU 版本）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 下载预训练模型（CosyVoice2-0.5B 轻量版）
python -c "
from modelscope import snapshot_download
snapshot_download('iic/CosyVoice2-0.5B', local_dir='pretrained_models/CosyVoice2-0.5B')
print('模型下载完成 ✓')
"

cd ..
echo "=== CosyVoice 安装完成 ==="
echo "激活环境: source venv_cosyvoice/bin/activate"
