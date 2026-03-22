"""
ChatTTS 最小可运行 Demo
========================================
特点：对话感强，支持笑声/停顿标记
运行: python demo.py
"""
import time
import os
import numpy as np

def run_demo():
    import ChatTTS
    import torch
    import soundfile as sf

    print("=== ChatTTS Demo ===")
    print("正在加载模型（首次需要下载 ~1GB）...")

    chat = ChatTTS.Chat()
    t0 = time.time()
    chat.load(compile=False)  # compile=True 可加速但耗时更长
    load_time = time.time() - t0
    print(f"模型加载耗时: {load_time:.2f}s")

    # 固定随机种子保证可复现
    rand_spk = chat.sample_random_speaker()
    params_infer = ChatTTS.Chat.InferCodeParams(spk_emb=rand_spk)

    text = "你好，我是 Jarvis，请问有什么我可以帮你的？"
    print(f"\n合成文本: {text}")

    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/chattts_demo.wav"

    t1 = time.time()
    wavs = chat.infer([text], params_infer_code=params_infer)
    synth_time = time.time() - t1

    # ChatTTS 输出为 numpy float32，采样率 24000Hz
    audio_data = np.array(wavs[0]).flatten()
    sf.write(output_path, audio_data, 24000)

    print(f"合成耗时: {synth_time*1000:.0f}ms")
    print(f"输出文件: {output_path}")

    # 演示：带停顿标记（对话感增强）
    text_with_pause = "好的。[uv_break] 我来帮你打开 GitHub。"
    output_path2 = "outputs/chattts_demo_pause.wav"
    t2 = time.time()
    wavs2 = chat.infer([text_with_pause], params_infer_code=params_infer)
    pause_time = time.time() - t2
    audio_data2 = np.array(wavs2[0]).flatten()
    sf.write(output_path2, audio_data2, 24000)
    print(f"\n[带停顿] 合成耗时: {pause_time*1000:.0f}ms")
    print(f"输出文件: {output_path2}")

    print("=== Demo 完成 ===")


if __name__ == "__main__":
    run_demo()
