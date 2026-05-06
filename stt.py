import os
import threading
import queue
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from datetime import datetime

# ── 参数配置 ──────────────────────────────────────────────
SAMPLE_RATE     = 16000
SEGMENT_SECONDS = 8      # 每隔多少秒送一次给 Whisper
OVERLAP_SECONDS = 1      # 首尾重叠，避免截断词语

_audio_queue   = queue.Queue()
_running       = False
_model         = None
_on_transcript = None
_stream        = None

LOCAL_MODEL_PATH = r"F:\MeetMind\models\faster-whisper-medium"


# ── 模型加载 ──────────────────────────────────────────────
def _load_model(model_size: str = "medium"):
    global _model
    model_path = LOCAL_MODEL_PATH if os.path.isdir(LOCAL_MODEL_PATH) else model_size
    print(f"[STT] 正在加载 Whisper 模型：{model_path}", flush=True)
    _model = WhisperModel(model_path, device="cuda", compute_type="float16")
    print("[STT] ✅ 模型加载完成", flush=True)


# ── 音频回调 ──────────────────────────────────────────────
def _audio_callback(indata, frames, time, status):
    if status:
        print(f"[STT] ⚠️ 音频异常：{status}", flush=True)
    if _running:
        _audio_queue.put(indata.copy())


# ── 幻觉过滤 ──────────────────────────────────────────────
_HALLUCINATION_PATTERNS = [
    "点赞", "订阅", "转发", "打赏", "明镜", "请不吝",
    "使用简体中文", "普通话的句子", "感谢观看", "敬请期待",
    "字幕", "翻译", "同传", "MicroStrategy",
]

def _is_hallucination(text: str) -> bool:
    if len(text) < 2:
        return True
    return any(p in text for p in _HALLUCINATION_PATTERNS)


# ── 转写主循环（定时分段策略）────────────────────────────────
def _transcribe_loop():
    segment_samples = SAMPLE_RATE * SEGMENT_SECONDS
    overlap_samples = SAMPLE_RATE * OVERLAP_SECONDS
    buffer          = np.array([], dtype=np.float32)
    last_tail       = np.array([], dtype=np.float32)  # 上一段末尾，用于重叠
    tick            = 0

    print("[STT] 转写循环已启动，每隔 "
          f"{SEGMENT_SECONDS}s 触发一次 Whisper（含 Silero VAD 过滤）", flush=True)

    while _running:
        # 从队列收集音频
        try:
            data = _audio_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        chunk  = data[:, 0]
        buffer = np.append(buffer, chunk)

        # 每 50 帧打印一次实时音量（约 3s）
        tick += 1
        if tick % 50 == 0:
            vol = np.abs(chunk).mean()
            bar = "█" * min(int(vol * 5000), 40)
            print(f"[音量] {vol:.5f}  {bar}  buffer={len(buffer)/SAMPLE_RATE:.1f}s", flush=True)

        # 积累够一个分段时触发转写
        if len(buffer) >= segment_samples:
            # 拼接：上段末尾 + 本段
            audio_to_transcribe = np.append(last_tail, buffer)
            duration = len(audio_to_transcribe) / SAMPLE_RATE
            print(f"[STT] ⏱️ 送入 Whisper，音频长度 {duration:.1f}s ...", flush=True)

            try:
                segments, _ = _model.transcribe(
                    audio_to_transcribe,
                    language="zh",
                    initial_prompt="以下是普通话会议内容，请用简体中文输出。",
                    vad_filter=True,          # Silero VAD：自动跳过静音/噪音
                    vad_parameters={
                        "min_silence_duration_ms": 500,
                        "speech_pad_ms": 200,
                    },
                    beam_size=3,
                )
                raw_text = "".join(seg.text for seg in segments).strip()

                if not raw_text:
                    print("[STT] ⚪ 本段无语音内容", flush=True)
                elif _is_hallucination(raw_text):
                    print(f"[STT] 🚫 幻觉过滤：{raw_text}", flush=True)
                else:
                    timestamp = datetime.now().strftime("%H:%M")
                    print(f"[STT] ✅ 转写成功：{raw_text}", flush=True)
                    if _on_transcript:
                        _on_transcript(timestamp, raw_text)

            except Exception as e:
                print(f"[STT] ❌ 转写异常：{e}", flush=True)

            # 保留本段末尾用于下一段重叠
            last_tail = buffer[-overlap_samples:]
            buffer    = np.array([], dtype=np.float32)


# ── 启动入口 ──────────────────────────────────────────────
def start(on_transcript_callback, model_size: str = "medium"):
    global _running, _on_transcript, _stream

    _on_transcript = on_transcript_callback
    _load_model(model_size)
    _running = True

    threading.Thread(target=_transcribe_loop, daemon=True).start()

    default_device = sd.query_devices(kind="input")
    print(f"[STT] 使用麦克风：{default_device['name']}", flush=True)

    _stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        callback=_audio_callback,
    )
    _stream.start()
    print("[STT] ✅ 麦克风监听中，每隔 8 秒自动转写一次\n", flush=True)


def stop():
    global _running
    _running = False
    if _stream:
        _stream.stop()
    print("[STT] 已停止监听", flush=True)
