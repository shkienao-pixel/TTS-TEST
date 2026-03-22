"""
CosyVoice 自动化测试脚本
========================================
运行: python test.py
"""
import sys
import os
import time
import json
import wave
import psutil

COSYVOICE_DIR = os.path.join(os.path.dirname(__file__), "CosyVoice")
sys.path.insert(0, COSYVOICE_DIR)

TEST_SENTENCES = {
    "short_1": "在的。",
    "short_2": "好的。",
    "short_3": "请说。",
    "mid_1":   "好的，我来帮你打开 GitHub。",
    "mid_2":   "我正在检查 OpenClaw 的连接状态。",
    "long_1":  "今天天气不错，要我帮你看一下悉尼的天气吗？",
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs/cosyvoice")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_tests() -> dict:
    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
        import torchaudio
    except ImportError as e:
        print(f"[ERROR] 请先运行 install.sh: {e}")
        return {"model": "CosyVoice", "error": str(e)}

    results = {}
    print("=== CosyVoice 测试开始 ===\n")

    model_dir = os.path.join(COSYVOICE_DIR, "pretrained_models/CosyVoice2-0.5B")
    print("正在加载模型...")
    model_load_start = time.time()
    cosyvoice = CosyVoice2(model_dir, load_jit=False, load_trt=False)
    model_load_time = time.time() - model_load_start
    print(f"模型加载耗时: {model_load_time:.2f}s\n")

    pid = os.getpid()

    for key, text in TEST_SENTENCES.items():
        output_path = os.path.join(OUTPUT_DIR, f"{key}.wav")
        print(f"[{key}] 合成: {text}")

        t_start = time.time()

        # --- 流式模式：记录首包时间 ---
        first_chunk_time = None
        chunks = []
        for chunk in cosyvoice.inference_sft(text, "中文女", stream=True):
            if first_chunk_time is None:
                first_chunk_time = time.time()
            chunks.append(chunk["tts_speech"])

        t_end = time.time()

        # 合并所有 chunk 并保存
        import torch
        audio = torch.cat(chunks, dim=-1)
        torchaudio.save(output_path, audio, cosyvoice.sample_rate)

        first_latency_ms = (first_chunk_time - t_start) * 1000 if first_chunk_time else -1
        full_time_ms = (t_end - t_start) * 1000

        # 计算音频时长
        audio_duration_ms = (audio.shape[-1] / cosyvoice.sample_rate) * 1000
        rtf = full_time_ms / audio_duration_ms

        cpu_usage = psutil.Process(pid).cpu_percent(interval=0.1)

        results[key] = {
            "text": text,
            "first_audio_latency_ms": round(first_latency_ms, 1),
            "full_synthesis_time_ms": round(full_time_ms, 1),
            "audio_duration_ms": round(audio_duration_ms, 1),
            "real_time_factor": round(rtf, 3),
            "cpu_percent": round(cpu_usage, 1),
            "output_file": output_path,
        }

        print(f"  ├── 首音延迟: {first_latency_ms:.0f}ms")
        print(f"  ├── 全程耗时: {full_time_ms:.0f}ms")
        print(f"  ├── RTF: {rtf:.3f}")
        print(f"  └── CPU: {cpu_usage:.1f}%\n")

    latencies = [v["first_audio_latency_ms"] for v in results.values() if v["first_audio_latency_ms"] > 0]
    summary = {
        "model": "CosyVoice",
        "model_load_time_s": round(model_load_time, 2),
        "avg_first_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else -1,
        "min_latency_ms": round(min(latencies), 1) if latencies else -1,
        "max_latency_ms": round(max(latencies), 1) if latencies else -1,
        "streaming_support": True,
        "emotion_control": True,    # 支持 instruct 模式控制情绪
        "speed_control": True,
        "sentences": results,
    }

    report_path = os.path.join(OUTPUT_DIR, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"=== CosyVoice 测试完成 ===")
    print(f"平均首音延迟: {summary['avg_first_latency_ms']}ms")
    print(f"报告已保存: {report_path}\n")

    return summary


if __name__ == "__main__":
    run_tests()
