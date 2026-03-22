"""
=====================================
Jarvis Hybrid TTS 推荐架构
=====================================
策略：
  - 文本 < 5字  → Piper（极低延迟 <50ms，适合"在的/好的"）
  - 文本 ≥ 5字  → CosyVoice2 流式（自然度最高）
  - 降级备选    → MeloTTS（CosyVoice 不可用时）

用法:
  python jarvis_hybrid_tts.py "你好，请帮我打开 GitHub"
  python jarvis_hybrid_tts.py --text "在的。"
"""

import sys
import os
import time
import argparse
import threading
import queue
from pathlib import Path

# -------- 文本预处理 --------

def preprocess_text(text: str) -> list[str]:
    """
    将长文本按标点断句，每句 15-25 字
    目的：降低 TTS 首音延迟（流式分批推理）
    """
    import re
    # 在标点后断句
    sentences = re.split(r'(?<=[。！？，；…])', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # 合并过短的片段（< 5字）避免碎片化
    merged = []
    buf = ""
    for s in sentences:
        buf += s
        if len(buf) >= 8:
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)

    return merged if merged else [text]


def normalize_mixed_lang(text: str) -> str:
    """
    中英混读预处理：改善英文单词发音
    例如: GitHub → G it Hub（可选，按需启用）
    """
    replacements = {
        "GitHub":   "G it Hub",
        "OpenAI":   "Open A I",
        "ChatGPT":  "Chat G P T",
        "OpenClaw": "Open Claw",
        "Jarvis":   "Jarvis",  # 保持原样，TTS 通常处理得好
    }
    for orig, replacement in replacements.items():
        text = text.replace(orig, replacement)
    return text


# -------- Piper 后端（短提示音）--------

class PiperBackend:
    """极低延迟后端，专门处理短回应"""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self._voice = None

    def _load(self):
        if self._voice is None:
            from piper import PiperVoice
            self._voice = PiperVoice.load(self.model_path)

    def synthesize(self, text: str, output_path: str) -> float:
        """返回合成耗时(ms)"""
        self._load()
        import wave
        t0 = time.time()
        with wave.open(output_path, "w") as wf:
            self._voice.synthesize(text, wf)
        return (time.time() - t0) * 1000

    def is_available(self) -> bool:
        return os.path.exists(self.model_path)


# -------- CosyVoice 流式后端（主力）--------

class CosyVoiceStreamBackend:
    """流式合成后端，首包即可开始播放"""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._model = None

    def _load(self):
        if self._model is None:
            cosyvoice_dir = Path(__file__).parent / "cosyvoice" / "CosyVoice"
            sys.path.insert(0, str(cosyvoice_dir))
            from cosyvoice.cli.cosyvoice import CosyVoice2
            self._model = CosyVoice2(self.model_dir, load_jit=False, load_trt=False)

    def synthesize_stream(self, text: str, output_queue: queue.Queue, speaker: str = "中文女"):
        """
        流式生成：每生成一个 chunk 就 put 到 queue
        调用方可边收边播，无需等待全部完成
        """
        self._load()
        import torch

        t_start = time.time()
        first_chunk = True

        for chunk in self._model.inference_sft(text, speaker, stream=True):
            audio = chunk["tts_speech"]
            if first_chunk:
                first_latency = (time.time() - t_start) * 1000
                output_queue.put(("first_latency", first_latency))
                first_chunk = False
            output_queue.put(("audio", audio))

        output_queue.put(("done", None))

    def synthesize(self, text: str, output_path: str, speaker: str = "中文女") -> float:
        """非流式合成（兼容接口），返回耗时(ms)"""
        self._load()
        import torch
        import torchaudio

        chunks = []
        t0 = time.time()
        for chunk in self._model.inference_sft(text, speaker, stream=False):
            chunks.append(chunk["tts_speech"])
        elapsed = (time.time() - t0) * 1000

        audio = torch.cat(chunks, dim=-1)
        torchaudio.save(output_path, audio, self._model.sample_rate)
        return elapsed

    def is_available(self) -> bool:
        return os.path.exists(self.model_dir)


# -------- MeloTTS 降级后端 --------

class MeloBackend:
    """降级后端：CosyVoice 不可用时使用"""

    def __init__(self):
        self._model = None
        self._speaker_id = None

    def _load(self):
        if self._model is None:
            from melo.api import TTS
            self._model = TTS(language="ZH", device="auto")
            speaker_ids = self._model.hps.data.spk2id
            self._speaker_id = list(speaker_ids.values())[0]

    def synthesize(self, text: str, output_path: str) -> float:
        self._load()
        t0 = time.time()
        self._model.tts_to_file(text, self._speaker_id, output_path, speed=1.0)
        return (time.time() - t0) * 1000

    def is_available(self) -> bool:
        try:
            import melo
            return True
        except ImportError:
            return False


# -------- Hybrid TTS 调度器 --------

class JarvisHybridTTS:
    """
    Jarvis TTS 调度器
    根据文本长度自动选择最优后端
    """

    # 短文本阈值（字数）
    SHORT_TEXT_THRESHOLD = 5

    def __init__(self):
        # 路径配置
        base = Path(__file__).parent
        self.piper_model = str(base / "piper/models/zh_CN-huayan-medium.onnx")
        cosyvoice_model = str(base / "cosyvoice/CosyVoice/pretrained_models/CosyVoice2-0.5B")

        self._piper = PiperBackend(self.piper_model)
        self._cosyvoice = CosyVoiceStreamBackend(cosyvoice_model)
        self._melo = MeloBackend()

    def speak(self, text: str, output_path: str = "output.wav") -> dict:
        """
        主入口：根据文本自动路由到最优后端
        返回：{"backend": ..., "latency_ms": ..., "output": ...}
        """
        text = text.strip()
        char_count = len(text)

        # ---- 路由决策 ----
        if char_count <= self.SHORT_TEXT_THRESHOLD and self._piper.is_available():
            backend_name = "Piper"
            latency_ms = self._piper.synthesize(text, output_path)

        elif self._cosyvoice.is_available():
            backend_name = "CosyVoice2"
            latency_ms = self._cosyvoice.synthesize(text, output_path)

        elif self._melo.is_available():
            backend_name = "MeloTTS (fallback)"
            latency_ms = self._melo.synthesize(text, output_path)

        else:
            raise RuntimeError("没有可用的 TTS 后端！请先运行安装脚本。")

        return {
            "backend": backend_name,
            "text": text,
            "char_count": char_count,
            "latency_ms": round(latency_ms, 1),
            "output": output_path,
        }

    def speak_stream(self, text: str) -> queue.Queue:
        """
        流式接口：立即返回 Queue，后台生成音频 chunk
        调用方监听 Queue:
          ("first_latency", ms)  → 首包到达
          ("audio", tensor)      → 音频数据块（可直接播放）
          ("done", None)         → 生成完毕
        """
        result_queue = queue.Queue()

        if not self._cosyvoice.is_available():
            result_queue.put(("error", "CosyVoice 不可用"))
            return result_queue

        def worker():
            try:
                self._cosyvoice.synthesize_stream(text, result_queue)
            except Exception as e:
                result_queue.put(("error", str(e)))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        return result_queue


# -------- 命令行入口 --------

def main():
    parser = argparse.ArgumentParser(description="Jarvis Hybrid TTS Demo")
    parser.add_argument("text", nargs="?", default="在的。",
                        help="要合成的文本")
    parser.add_argument("--text", dest="text_flag",
                        help="通过 --text 指定（同上）")
    parser.add_argument("--output", default="outputs/jarvis_output.wav",
                        help="输出 wav 路径")
    parser.add_argument("--stream", action="store_true",
                        help="使用流式模式（CosyVoice）")
    args = parser.parse_args()

    text = args.text_flag or args.text
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print(f"\n=== Jarvis Hybrid TTS ===")
    print(f"输入文本: {text}")
    print(f"文本长度: {len(text)} 字")

    tts = JarvisHybridTTS()

    if args.stream:
        print("\n[流式模式]")
        q = tts.speak_stream(text)
        while True:
            event, data = q.get()
            if event == "first_latency":
                print(f"首音延迟: {data:.0f}ms ✓")
            elif event == "audio":
                print(f"  收到音频 chunk: {data.shape[-1]} samples")
            elif event == "done":
                print("生成完毕")
                break
            elif event == "error":
                print(f"错误: {data}")
                break
    else:
        result = tts.speak(text, args.output)
        print(f"\n后端: {result['backend']}")
        print(f"延迟: {result['latency_ms']}ms")
        print(f"输出: {result['output']}")


if __name__ == "__main__":
    main()
