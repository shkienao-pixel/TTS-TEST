"""
CosyVoice 最小可运行 Demo
========================================
前置: 已运行 install.sh，CosyVoice/ 目录存在
运行: python demo.py
"""
import sys
import os
import time

# 将 CosyVoice 加入路径
COSYVOICE_DIR = os.path.join(os.path.dirname(__file__), "CosyVoice")
sys.path.insert(0, COSYVOICE_DIR)

def run_demo():
    print("=== CosyVoice Demo ===")
    print("正在加载模型（首次约需 30s）...")

    try:
        from cosyvoice.cli.cosyvoice import CosyVoice2
        import torchaudio

        model_dir = os.path.join(COSYVOICE_DIR, "pretrained_models/CosyVoice2-0.5B")
        t0 = time.time()
        cosyvoice = CosyVoice2(model_dir, load_jit=False, load_trt=False)
        load_time = time.time() - t0
        print(f"模型加载耗时: {load_time:.2f}s")

        text = "你好，我是 Jarvis，请问有什么我可以帮你的？"
        print(f"\n合成文本: {text}")

        os.makedirs("outputs", exist_ok=True)
        output_path = "outputs/cosyvoice_demo.wav"

        t1 = time.time()
        output = cosyvoice.inference_sft(text, "中文女", stream=False)
        audio = list(output)[0]["tts_speech"]
        synth_time = time.time() - t1

        torchaudio.save(output_path, audio, cosyvoice.sample_rate)
        print(f"合成耗时: {synth_time*1000:.0f}ms")
        print(f"输出文件: {output_path}")

    except ImportError as e:
        print(f"导入失败，请先运行 install.sh: {e}")
        sys.exit(1)

    print("=== Demo 完成 ===")


if __name__ == "__main__":
    run_demo()
