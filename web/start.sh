#!/bin/bash
# ============================================================
# 启动 Jarvis TTS 评测服务
# ============================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== Jarvis TTS 可视化评测台 ==="

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "❌ 需要 Python 3.9+"
    exit 1
fi

# 安装 Flask（如未安装）
python3 -c "import flask" 2>/dev/null || {
    echo "安装 Flask..."
    pip3 install flask
}

echo ""
echo "  浏览器将在 3 秒后自动打开..."
echo "  手动访问: http://localhost:7860"
echo ""

# macOS 自动打开浏览器
(sleep 3 && open "http://localhost:7860") &

# 启动服务
python3 server.py
