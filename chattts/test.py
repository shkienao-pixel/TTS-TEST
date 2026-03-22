"""
ChatTTS 自动化测试脚本
========================================
运行: python test.py
"""
import time
import os
import json
import psutil
import numpy as np

TEST_SENTENCES = {
    "short_1": "在的。",
    "short_2": "好的。",
    "short_3": "请说。",
    "mid_1":   "好的，我来帮你打开 GitHub。",
    "mid_2":   "我正在检查 OpenClaw 的连接状态。",
    "long_1":  "今天天气不错，要我帮你看一下悉尼的天气吗？",
}

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs/chattts")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def run_tests() -> dict:
    try:
        import ChatTTS
        import soundfile as sf
    except ImportError as e:
        print(f"[ERROR] 请先运行 install.sh: {e}")
        return {"model": "ChatTTS", "error": str(e)}

    results = {}
    print("=== ChatTTS 测试开始 ===\n")

    print("正在加载模型...")
    chat = ChatTTS.Chat()
    model_load_start = time.time()
    chat.load(compile=False)
    model_load_time = time.time() - model_load_start
    print(f"模型加载耗时: {model_load_time:.2f}s\n")

    # 固定 Speaker 保证可复现
    rand_spk = chat.sample_random_speaker()
    params_infer = ChatTTS.Chat.InferCodeParams(spk_emb=rand_spk)

    pid = os.getpid()
    sample_rate = 24000  # ChatTTS 固定 24kHz

    for key, text in TEST_SENTENCES.items():
        output_path = os.path.join(OUTPUT_DIR, f"{key}.wav")
        print(f"[{key}] 合成: {text}")

        t_start = time.time()
        wavs = chat.infer([text], params_infer_code=params_infer)
        t_end = time.time()

        audio_data = np.array(wavs[0]).flatten()
        sf.write(output_path, audio_data, sample_rate)

        elapsed_ms = (t_end - t_start) * 1000
        audio_duration_ms = (len(audio_data) / sample_rate) * 1000
        rtf = elapsed_ms / audio_duration_ms
        cpu_usage = psutil.Process(pid).cpu_percent(interval=0.1)

        results[key] = {
            "text": text,
            # ChatTTS 非流式，首音延迟 ≈ 整体合成时间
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
        "model": "ChatTTS",
        "model_load_time_s": round(model_load_time, 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1),
        "min_latency_ms": round(min(latencies), 1),
        "max_latency_ms": round(max(latencies), 1),
        "streaming_support": False,  # 官方暂不支持真正流式
        "emotion_control": True,     # 支持 [laugh] [uv_break] 等标记
        "speed_control": True,       # 通过 speed 参数控制
        "sentences": results,
    }

    report_path = os.path.join(OUTPUT_DIR, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"=== ChatTTS 测试完成 ===")
    print(f"平均延迟: {summary['avg_latency_ms']}ms")
    print(f"报告已保存: {report_path}\n")

    return summary


if __name__ == "__main__":
    run_tests()
