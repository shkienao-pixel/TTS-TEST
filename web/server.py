#!/usr/bin/env python3
"""
Jarvis TTS 可视化评测服务
========================================
启动: python server.py
然后浏览器打开: http://localhost:7860
"""

import sys
import os
import time
import uuid
import json
import wave
import threading
import subprocess
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory

# 路径配置
BASE_DIR = Path(__file__).parent.parent
AUDIO_DIR = BASE_DIR / "outputs" / "web_audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_DIR))

app = Flask(__name__, static_folder="static")

# ============================================================
# 模型注册表
# ============================================================

MODELS = {
    "piper": {
        "name": "Piper",
        "tag": "baseline · 超低延迟",
        "color": "#6366f1",
        "loaded": False,
        "instance": None,
    },
    "melo": {
        "name": "MeloTTS",
        "tag": "平衡 · 轻量",
        "color": "#06b6d4",
        "loaded": False,
        "instance": None,
    },
    "chattts": {
        "name": "ChatTTS",
        "tag": "对话感 · 情绪标记",
        "color": "#f59e0b",
        "loaded": False,
        "instance": None,
    },
    "cosyvoice": {
        "name": "CosyVoice2",
        "tag": "自然度最高 · 流式",
        "color": "#10b981",
        "loaded": False,
        "instance": None,
    },
}

model_lock = threading.Lock()


# ============================================================
# 各模型加载 & 合成
# ============================================================

def load_piper():
    try:
        from piper import PiperVoice
        model_path = str(BASE_DIR / "piper/models/zh_CN-huayan-medium.onnx")
        if not os.path.exists(model_path):
            return None, "模型文件不存在，请先运行 piper/install.sh"
        voice = PiperVoice.load(model_path)
        return voice, None
    except ImportError:
        return None, "piper 未安装，请运行 piper/install.sh"
    except Exception as e:
        return None, str(e)


def synth_piper(voice, text: str, output_path: str) -> float:
    import io
    t0 = time.time()
    buf = io.BytesIO()
    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(voice.config.sample_rate)
        for chunk in voice.synthesize(text):
            wf.writeframes(chunk.audio_int16_bytes)
    elapsed = (time.time() - t0) * 1000
    buf.seek(0)
    with open(output_path, "wb") as f:
        f.write(buf.read())
    return elapsed


def load_melo():
    try:
        # 源码安装路径
        melo_src = str(BASE_DIR.parent / "MeloTTS_src")
        if os.path.exists(melo_src) and melo_src not in sys.path:
            sys.path.insert(0, melo_src)
        from melo.api import TTS
        model = TTS(language="ZH", device="cpu")
        speaker_ids = model.hps.data.spk2id
        speaker_id = list(speaker_ids.values())[0]
        return (model, speaker_id), None
    except ImportError:
        return None, "melo-tts 未安装，请运行 melo_tts/install.sh"
    except Exception as e:
        return None, str(e)


def synth_melo(instance, text: str, output_path: str) -> float:
    model, speaker_id = instance
    t0 = time.time()
    model.tts_to_file(text, speaker_id, output_path, speed=1.0)
    return (time.time() - t0) * 1000


def load_chattts():
    try:
        import ChatTTS
        chat = ChatTTS.Chat()
        # 优先用本地已下载路径
        model_path = str(BASE_DIR.parent / "chattts_models")
        if os.path.exists(model_path):
            ok = chat.load(compile=False, source="custom", custom_path=model_path)
        else:
            ok = chat.load(compile=False)
        if not ok:
            return None, "ChatTTS 模型加载失败，请检查模型是否已下载"
        rand_spk = chat.sample_random_speaker()
        params = ChatTTS.Chat.InferCodeParams(spk_emb=rand_spk)
        return (chat, params), None
    except ImportError:
        return None, "chattts 未安装，请运行 chattts/install.sh"
    except Exception as e:
        return None, str(e)


def synth_chattts(instance, text: str, output_path: str) -> float:
    import numpy as np
    import soundfile as sf
    chat, params = instance
    t0 = time.time()
    wavs = chat.infer([text], params_infer_code=params)
    elapsed = (time.time() - t0) * 1000
    audio = np.array(wavs[0]).flatten()
    sf.write(output_path, audio, 24000)
    return elapsed


def load_cosyvoice():
    try:
        cosyvoice_dir = BASE_DIR / "cosyvoice" / "CosyVoice"
        sys.path.insert(0, str(cosyvoice_dir))
        from cosyvoice.cli.cosyvoice import CosyVoice2
        model_dir = str(cosyvoice_dir / "pretrained_models/CosyVoice2-0.5B")
        if not os.path.exists(model_dir):
            return None, "CosyVoice 模型未下载，请运行 cosyvoice/install.sh"
        model = CosyVoice2(model_dir, load_jit=False, load_trt=False)
        return model, None
    except ImportError:
        return None, "CosyVoice 未安装，请运行 cosyvoice/install.sh"
    except Exception as e:
        return None, str(e)


def synth_cosyvoice(model, text: str, output_path: str) -> float:
    import torch
    import torchaudio
    chunks = []
    t0 = time.time()
    for chunk in model.inference_sft(text, "中文女", stream=False):
        chunks.append(chunk["tts_speech"])
    elapsed = (time.time() - t0) * 1000
    audio = torch.cat(chunks, dim=-1)
    torchaudio.save(output_path, audio, model.sample_rate)
    return elapsed


LOADERS = {
    "piper":     (load_piper,     synth_piper),
    "melo":      (load_melo,      synth_melo),
    "chattts":   (load_chattts,   synth_chattts),
    "cosyvoice": (load_cosyvoice, synth_cosyvoice),
}


# ============================================================
# API 路由
# ============================================================

@app.route("/")
def index():
    return send_file("static/index.html")


@app.route("/api/models")
def api_models():
    result = {}
    for key, info in MODELS.items():
        result[key] = {
            "name": info["name"],
            "tag": info["tag"],
            "color": info["color"],
            "loaded": info["loaded"],
            "error": info.get("error"),
        }
    return jsonify(result)


@app.route("/api/load/<model_key>", methods=["POST"])
def api_load(model_key):
    if model_key not in MODELS:
        return jsonify({"error": "未知模型"}), 400

    with model_lock:
        if MODELS[model_key]["loaded"]:
            return jsonify({"ok": True, "msg": "已加载"})

        loader_fn, _ = LOADERS[model_key]
        t0 = time.time()
        instance, err = loader_fn()
        load_time = time.time() - t0

        if err:
            MODELS[model_key]["error"] = err
            return jsonify({"ok": False, "error": err})

        MODELS[model_key]["instance"] = instance
        MODELS[model_key]["loaded"] = True
        MODELS[model_key]["error"] = None
        MODELS[model_key]["load_time_s"] = round(load_time, 2)

    return jsonify({"ok": True, "load_time_s": round(load_time, 2)})


@app.route("/api/synthesize", methods=["POST"])
def api_synthesize():
    data = request.get_json()
    model_key = data.get("model")
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "文本不能为空"}), 400
    if model_key not in MODELS:
        return jsonify({"error": "未知模型"}), 400
    if not MODELS[model_key]["loaded"]:
        return jsonify({"error": "模型未加载，请先点击「加载」"}), 400

    _, synth_fn = LOADERS[model_key]
    instance = MODELS[model_key]["instance"]

    filename = f"{model_key}_{uuid.uuid4().hex[:8]}.wav"
    output_path = str(AUDIO_DIR / filename)

    try:
        latency_ms = synth_fn(instance, text, output_path)
    except Exception as e:
        return jsonify({"error": f"合成失败: {e}"}), 500

    # 获取音频时长
    try:
        with wave.open(output_path, 'r') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration_ms = (frames / rate) * 1000
    except Exception:
        duration_ms = -1

    rtf = latency_ms / duration_ms if duration_ms > 0 else -1

    return jsonify({
        "ok": True,
        "audio_url": f"/audio/{filename}",
        "latency_ms": round(latency_ms, 0),
        "duration_ms": round(duration_ms, 0),
        "rtf": round(rtf, 3),
        "text": text,
        "model": MODELS[model_key]["name"],
    })


@app.route("/audio/<filename>")
def serve_audio(filename):
    return send_from_directory(str(AUDIO_DIR), filename)


# ============================================================
# 启动
# ============================================================

def startup_check():
    """快速检查各包是否可 import（不加载模型权重）"""
    checks = {
        "piper":     ("piper", "piper 包未安装，请运行: pip install piper-tts"),
        "melo":      ("melo.api", "MeloTTS 未安装，请运行 melo_tts/install.sh"),
        "chattts":   ("ChatTTS", "ChatTTS 未安装，请运行: pip install chattts"),
        "cosyvoice": (None, "CosyVoice 需手动安装，请运行 cosyvoice/install.sh"),
    }
    for key, (pkg, msg) in checks.items():
        if pkg is None:
            MODELS[key]["error"] = msg
            continue
        try:
            __import__(pkg)
        except ImportError:
            MODELS[key]["error"] = msg

    # MeloTTS 源码路径补充检测
    melo_src = str(BASE_DIR.parent / "MeloTTS_src")
    if os.path.exists(melo_src):
        if melo_src not in sys.path:
            sys.path.insert(0, melo_src)
        try:
            import melo  # noqa
            MODELS["melo"].pop("error", None)
        except ImportError:
            pass

    # ChatTTS 模型文件检测
    chattts_model = str(BASE_DIR.parent / "chattts_models")
    if "error" not in MODELS["chattts"] or MODELS["chattts"].get("error") is None:
        if not os.path.exists(chattts_model):
            MODELS["chattts"]["error"] = "ChatTTS 模型未下载，运行: python -c \"from huggingface_hub import snapshot_download; snapshot_download('2Noise/ChatTTS', local_dir='D:/TTs/chattts_models')\""

    for key, info in MODELS.items():
        status = "✓ 可加载" if not info.get("error") else f"✗ {info.get('error','')[:50]}"
        print(f"  {info['name']:12} {status}")


if __name__ == "__main__":
    PORT = 7862
    print("=" * 55)
    print("  Jarvis TTS 可视化评测服务")
    print("=" * 55)
    print("  包可用性检查:")
    startup_check()
    print(f"\n  浏览器访问: http://localhost:{PORT}")
    print(f"  音频输出目录: {AUDIO_DIR}")
    print("=" * 55 + "\n")
    app.run(host="0.0.0.0", port=PORT, debug=False, threaded=True)
