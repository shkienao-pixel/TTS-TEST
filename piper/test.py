"""
Piper TTS 自动化测试脚本
========================================
Piper 是 Baseline：超低延迟，适合短提示音
运行: python test.py
"""
import time
import os
import json
import wave
import psutil

TEST_SENTENCES = {
    "short_1": "在的。",
    "short_2": "好的。",
    "short_3": "请说。",
    "mid_1":   "好的，我来帮你打开 GitHub。",
    "mid_2":   "我正在检查 OpenClaw 的连接状态。",
    "long_1":  "今天天气不错，要我帮你看一下悉尼的天气吗？",
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs/piper")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_tests() -> dict:
    try:
        from piper import PiperVoice
    except ImportError as e:
        print(f"[ERROR] 请先运行 install.sh: {e}")
        return {"model": "Piper", "error": str(e)}

    model_path = os.path.join(os.path.dirname(__file__), "models/zh_CN-huayan-medium.onnx")
    if not os.path.exists(model_path):
        print(f"[ERROR] 模型文件不存在: {model_path}")
        print("请先运行 install.sh")
        return {"model": "Piper", "error": "model not found"}

    results = {}
    print("=== Piper TTS 测试开始 ===\n")

    print("正在加载模型...")
    model_load_start = time.time()
    voice = PiperVoice.load(model_path)
    model_load_time = time.time() - model_load_start
    print(f"模型加载耗时: {model_load_time:.2f}s\n")

    pid = os.getpid()

    for key, text in TEST_SENTENCES.items():
        output_path = os.path.join(OUTPUT_DIR, f"{key}.wav")
        print(f"[{key}] 合成: {text}")

        t_start = time.time()
        with wave.open(output_path, "w") as wav_file:
            voice.synthesize(text, wav_file)
        t_end = time.time()

        elapsed_ms = (t_end - t_start) * 1000

        with wave.open(output_path, 'r') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            audio_duration_ms = (frames / rate) * 1000

        rtf = elapsed_ms / audio_duration_ms
        cpu_usage = psutil.Process(pid).cpu_percent(interval=0.1)

        results[key] = {
            "text": text,
            "first_audio_latency_ms": round(elapsed_ms, 1),
            "full_synthesis_time_ms": round(elapsed_ms, 1),
            "audio_duration_ms": round(audio_duration_ms, 1),
            "real_time_factor": round(rtf, 3),
            "cpu_percent": round(cpu_usage, 1),
            "output_file": output_path,
        }

        print(f"  ├── 合成耗时: {elapsed_ms:.0f}ms")
        print(f"  ├── 音频时长: {audio_duration_ms:.0f}ms")
        print(f"  ├── RTF: {rtf:.3f} ({'快于实时 ✓' if rtf < 1 else '慢于实时 ✗'})")
        print(f"  └── CPU: {cpu_usage:.1f}%\n")

    latencies = [v["first_audio_latency_ms"] for v in results.values()]
    summary = {
        "model": "Piper",
        "model_load_time_s": round(model_load_time, 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "min_latency_ms": round(min(latencies), 1),
        "max_latency_ms": round(max(latencies), 1),
        "streaming_support": False,
        "emotion_control": False,
        "speed_control": True,
        "sentences": results,
    }

    report_path = os.path.join(OUTPUT_DIR, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"=== Piper 测试完成 ===")
    print(f"平均延迟: {summary['avg_latency_ms']}ms")
    print(f"报告已保存: {report_path}\n")

    return summary


if __name__ == "__main__":
    run_tests()
