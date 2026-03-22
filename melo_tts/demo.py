"""
MeloTTS 最小可运行 Demo
========================================
运行: python demo.py
"""
import time
import os

def run_demo():
    from melo.api import TTS

    print("=== MeloTTS Demo ===")
    print("正在加载模型...")

    t0 = time.time()
    tts = TTS(language="ZH", device="auto")
    speaker_ids = tts.hps.data.spk2id
    load_time = time.time() - t0
    print(f"模型加载耗时: {load_time:.2f}s")
    print(f"可用 Speaker IDs: {speaker_ids}")

    # 选择第一个可用 speaker
    speaker_id = list(speaker_ids.values())[0]

    text = "你好，我是 Jarvis，请问有什么我可以帮你的？"
    output_path = "outputs/melo_demo.wav"
    os.makedirs("outputs", exist_ok=True)

    print(f"\n合成文本: {text}")
    t1 = time.time()
    tts.tts_to_file(text, speaker_id, output_path, speed=1.0)
    synth_time = time.time() - t1

    print(f"合成耗时: {synth_time*1000:.0f}ms")
    print(f"输出文件: {output_path}")
    print("=== Demo 完成 ===")


if __name__ == "__main__":
    run_demo()
