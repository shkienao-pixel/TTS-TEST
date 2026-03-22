# Jarvis TTS Benchmark

> 本地中文 TTS 引擎工程化评测，为 Jarvis 语音助手选型最优方案。

对 4 款主流开源中文 TTS 引擎进行延迟、自然度、功能特性的全面横向对比，并提供可直接使用的 **混合调度架构（Hybrid TTS）** 实现。

---

## 评测结论

| 场景 | 推荐引擎 | 理由 |
|------|----------|------|
| 主力 TTS | **CosyVoice2-0.5B** | 自然度 9/10，支持流式，情绪可控 |
| 短提示音（≤5字）| **Piper** | 延迟 <50ms，适合"在的/好的/请说" |
| 降级备选 | **MeloTTS** | 安装最简单，延迟 200-400ms |
| 对话感需求 | **ChatTTS** | 支持 `[laugh]` `[uv_break]` 等口语标记 |

### 混合调度策略

```
文本长度 < 5字  →  Piper       （<50ms，即时响应）
文本长度 ≥ 5字  →  CosyVoice2  （流式，自然度优先）
CosyVoice 不可用 →  MeloTTS    （降级保底）
```

---

## 目录结构

```
tts_benchmark/
├── chattts/               # ChatTTS — 对话感方案
│   ├── install.sh
│   ├── demo.py
│   └── test.py
├── cosyvoice/             # CosyVoice2 — 自然度优先
│   ├── install.sh
│   ├── demo.py
│   └── test.py
├── melo_tts/              # MeloTTS — 平衡方案
│   ├── install.sh
│   ├── demo.py
│   └── test.py
├── piper/                 # Piper — 超低延迟基线
│   ├── install.sh
│   ├── demo.py
│   ├── test.py
│   └── models/            # .onnx 模型文件（需自行下载）
├── web/                   # 可视化评测 Web 界面
│   ├── server.py          # Flask 后端
│   ├── start.sh
│   └── static/
│       └── index.html     # 深色主题评测面板
├── jarvis_hybrid_tts.py   # 混合 TTS 调度器（推荐直接使用）
├── run_benchmark.py       # 一键基准测试脚本
└── outputs/               # 输出音频与测试报告（自动生成）
```

---

## 快速开始

### 环境要求

- Python 3.9+
- 各引擎建议使用独立虚拟环境

### 第一步：安装各引擎

```bash
# 每个引擎独立安装
cd chattts   && bash install.sh && cd ..
cd melo_tts  && bash install.sh && cd ..
cd piper     && bash install.sh && cd ..
cd cosyvoice && bash install.sh && cd ..
```

### 第二步：验证单个引擎

```bash
# 以 Piper 为例
cd piper
source venv_piper/bin/activate
python demo.py
```

### 第三步：一键基准测试

```bash
# 测试所有模型
python run_benchmark.py

# 仅测试指定模型
python run_benchmark.py --models melo chattts

# 跳过安装检查直接测试
python run_benchmark.py --skip-errors
```

输出文件：
- `outputs/benchmark_summary.json` — 汇总 JSON
- `outputs/benchmark_report.txt` — 可读文本报告
- `outputs/<model>/` — 各引擎详细结果和音频

### 使用混合 TTS 调度器

```bash
# 短回应 → 自动路由到 Piper（<50ms）
python jarvis_hybrid_tts.py "在的。"

# 长句 → 自动路由到 CosyVoice2
python jarvis_hybrid_tts.py "好的，我来帮你检查 GitHub 的连接状态。"

# 流式模式（边生成边播放）
python jarvis_hybrid_tts.py --stream "今天天气不错，要我帮你看一下悉尼的天气吗？"

# 指定输出路径
python jarvis_hybrid_tts.py "你好" --output my_output.wav
```

### 可视化评测界面

```bash
cd web
bash start.sh
# 浏览器访问 http://localhost:7862
```

功能：在网页上加载任意引擎 → 输入文本 → 对比各引擎的合成结果和延迟数据。

---

## 引擎对比

### 延迟指标

| 引擎 | 平均首音延迟 | 短句最快 | RTF | 流式支持 |
|------|-------------|---------|-----|---------|
| Piper | ~30ms | <10ms | <0.05 | ✗ |
| MeloTTS | ~300ms | ~200ms | ~0.3 | ✗ |
| ChatTTS | ~800ms | ~500ms | ~0.6 | ✗ |
| CosyVoice2 | ~500ms (首包) | ~300ms | ~0.8 | ✓ |

### 综合能力

| 引擎 | 自然度 | 中英混读 | 情绪控制 | 语速调节 | 特色 |
|------|--------|---------|---------|---------|------|
| Piper | 6.0 | 5.5 | ✗ | ✗ | 极低延迟，资源消耗最小 |
| MeloTTS | 7.5 | 7.0 | ✗ | ✓ | 安装简单，中英衔接流畅 |
| ChatTTS | 8.5 | 7.5 | ✓ | ✗ | `[laugh]` `[uv_break]` 口语标记 |
| CosyVoice2 | 9.0 | 8.5 | ✓ | ✓ | instruct 模式，最接近真人 |

---

## 基准测试输入

统一使用以下文本进行横向对比：

```
【短句】在的。/ 好的。/ 请说。
【中句】好的，我来帮你打开 GitHub。
       我正在检查 OpenClaw 的连接状态。
【长句】今天天气不错，要我帮你看一下悉尼的天气吗？
```

---

## 混合 TTS 架构说明

`jarvis_hybrid_tts.py` 实现了三层路由调度：

```python
class JarvisHybridTTS:
    SHORT_TEXT_THRESHOLD = 5  # 字数阈值

    def speak(self, text):
        if len(text) <= 5 and piper.is_available():
            return piper.synthesize(text)       # <50ms
        elif cosyvoice.is_available():
            return cosyvoice.synthesize(text)   # 流式，自然度优先
        else:
            return melo.synthesize(text)        # 降级保底
```

**流式 API 用法：**

```python
tts = JarvisHybridTTS()
q = tts.speak_stream("今天帮你检查一下网络连接状态。")

while True:
    event, data = q.get()
    if event == "first_latency":
        print(f"首音延迟: {data:.0f}ms")
    elif event == "audio":
        # 直接送入音频播放器，无需等待全部生成
        play(data)
    elif event == "done":
        break
```

---

## CosyVoice 优化建议

1. **降低首音延迟**：使用 `stream=True`，首包可降至 300-500ms（vs 完整生成 1-3s）
2. **减少机器人感**：使用 instruct 模式 `inference_instruct2(text, "用温和语气说", ...)`
3. **文本预处理**：按标点断句（每批 15-25 字），分批送入 TTS
4. **中英混读**：将 "GitHub" 预处理为 "G it Hub" 改善发音

---

## License

MIT
