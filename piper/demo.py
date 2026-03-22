"""
Piper TTS 最小可运行 Demo
========================================
优势：极低延迟（<100ms），适合短提示音
运行: python demo.py
"""
import time
import os
import wave
import struct

def run_demo():
    from piper import PiperVoice

    print("=== Piper TTS Demo ===")

    model_path = os.path.join(os.path.dirname(__file__), "models/zh_CN-huayan-medium.onnx")
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        print("请先运行 install.sh 下载模型")
        return

    print("正在加载模型...")
    t0 = time.time()
    voice = PiperVoice.load(model_path)
    load_time = time.time() - t0
    print(f"模型加载耗时: {load_time:.2f}s")

    text = "你好，我是 Jarvis，请问有什么我可以帮你的？"
    print(f"\n合成文本: {text}")

    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/piper_demo.wav"

    t1 = time.time()
    with wave.open(output_path, "w") as wav_file:
        voice.synthesize(text, wav_file)
    synth_time = time.time() - t1

    # 获取音频信息
    with wave.open(output_path, 'r') as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        duration_ms = (frames / rate) * 1000

    print(f"合成耗时: {synth_time*1000:.0f}ms")
    print(f"音频时长: {duration_ms:.0f}ms")
    print(f"RTF: {(synth_time*1000)/duration_ms:.3f}")
    print(f"输出文件: {output_path}")
    print("=== Demo 完成 ===")


if __name__ == "__main__":
    run_demo()
