import requests
import sounddevice as sd
import numpy as np
import io
import wave
from transformers import pipeline

# Whisper-server API
url = "http://localhost:8080/inference"

# 翻譯模型 (英文 → 中文) - 建議用 NLLB
translator = pipeline(
    "translation",
    model="facebook/nllb-200-distilled-600M",
    src_lang="eng_Latn", #jpn_Jpan  eng_Latn
    tgt_lang="zho_Hans",
    device=0   # MPS/GPU -> 0, CPU -> -1
)
samplerate = 48000   # Whisper 官方建議 16kHz
block_duration = 2  # 每 3 秒處理一次

def transcribe_and_translate(audio: np.ndarray):
    """直接用記憶體資料送到 whisper-server 並翻譯"""
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(samplerate)
        wf.writeframes(audio.tobytes())
    buf.seek(0)

    # 傳送到 whisper-server
    files = {"file": ("audio.wav", buf, "audio/wav")}
    data = {"task": "translate", "language": "auto"}
    resp = requests.post(url, data=data, files=files)

    english_text = resp.json().get("text", "").strip()
    if not english_text:
        return None, None

    # 翻譯成中文
    result = translator(
        english_text,
        max_length=512,   # 限制輸出長度
        num_beams=1       # greedy decoding 提速
    )
    chinese_text = result[0]["translation_text"]
    return english_text, chinese_text

print("🚀 開始即時翻譯 (街頭音訊 → 中文字幕)")
while True:
    print("🎤 錄音中...")
    audio = sd.rec(
        int(block_duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype=np.int16
    )
    sd.wait()

    eng, zh = transcribe_and_translate(audio)
    if eng:
        print(f"\n🎤 原文(英文): {eng}")
        print(f"🌍 翻譯(中文): {zh}\n")
