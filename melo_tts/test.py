"""
MeloTTS 自动化测试脚本
========================================
输出指标：
  - first_audio_latency (首音延迟)
  - full_synthesis_time (整句生成时间)
  - 每条测试句的 wav 文件
  - CPU 占用率
运行: python test.py
"""
import time
import os
import json
import psutil

# ---- 统一测试输入（所有模型保持一致）----
TEST_SENTENCES = {
    "short_1": "在的。",
    "short_2": "好的。",
    "short_3": "请说。",
    "mid_1":   "好的，我来帮你打开 GitHub。",
    "mid_2":   "我正在检查 OpenClaw 的连接状态。",
    "long_1":  "今天天气不错，要我帮你看一下悉尼的天气吗？",
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs/melo_tts")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def measure_cpu(pid: int, duration: float = 0.5) -> float:
    """简单采样 CPU 占用率"""
    try:
        proc = psutil.Process(pid)
        return proc.cpu_percent(interval=duration)
    except Exception:
        return -1.0


def run_tests() -> dict:
    from melo.api import TTS

    results = {}

    print("=== MeloTTS 测试开始 ===\n")
    print("正在加载模型（首次加载需要下载权重）...")
    model_load_start = time.time()
    tts = TTS(language="ZH", device="auto")
    speaker_ids = tts.hps.data.spk2id
    speaker_id = list(speaker_ids.values())[0]
    model_load_time = time.time() - model_load_start
    print(f"模型加载耗时: {model_load_time:.2f}s\n")

    pid = os.getpid()

    for key, text in TEST_SENTENCES.items():
        output_path = os.path.join(OUTPUT_DIR, f"{key}.wav")
        print(f"[{key}] 合成: {text}")

        # --- 首音延迟：MeloTTS 非流式，整体生成时间即首音延迟 ---
        proc_before = psutil.Process(pid)
        cpu_before = proc_before.cpu_percent(interval=None)

        t_start = time.time()
        tts.tts_to_file(text, speaker_id, output_path, speed=1.0)
        t_end = time.time()

        elapsed_ms = (t_end - t_start) * 1000
        cpu_usage = psutil.Process(pid).cpu_percent(interval=0.1)

        # 计算音频时长
        import wave
        with wave.open(output_path, 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            audio_duration_ms = (frames / rate) * 1000

        rtf = elapsed_ms / audio_duration_ms  # Real-Time Factor（越小越好）

        results[key] = {
            "text": text,
            "first_audio_latency_ms": round(elapsed_ms, 1),   # 非流式，首音=全程
            "full_synthesis_time_ms": round(elapsed_ms, 1),
            "audio_duration_ms": round(audio_duration_ms, 1),
            "real_time_factor": round(rtf, 3),                # <1.0 = 比实时快
            "cpu_percent": round(cpu_usage, 1),
            "output_file": output_path,
        }

        print(f"  ├── 合成耗时: {elapsed_ms:.0f}ms")
        print(f"  ├── 音频时长: {audio_duration_ms:.0f}ms")
        print(f"  ├── RTF: {rtf:.3f} ({'快于实时 ✓' if rtf < 1 else '慢于实时 ✗'})")
        print(f"  └── CPU: {cpu_usage:.1f}%\n")

    # 汇总统计
    latencies = [v["first_audio_latency_ms"] for v in results.values()]
    summary = {
        "model": "MeloTTS",
        "model_load_time_s": round(model_load_time, 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "min_latency_ms": round(min(latencies), 1),
        "max_latency_ms": round(max(latencies), 1),
        "streaming_support": False,
        "emotion_control": False,
        "speed_control": True,
        "sentences": results,
    }

    # 保存 JSON 报告
    report_path = os.path.join(OUTPUT_DIR, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"=== MeloTTS 测试完成 ===")
    print(f"平均延迟: {summary['avg_latency_ms']}ms")
    print(f"报告已保存: {report_path}\n")

    return summary


if __name__ == "__main__":
    run_tests()
