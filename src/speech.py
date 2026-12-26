"""Local offline speech recognition for conversation risk screening.

Audio is decoded and transcribed on this machine with faster-whisper and a
small Whisper model. No audio bytes are sent to a remote speech service.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import io
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASR_MODEL_NAME = "faster-whisper-small"
ASR_MODEL_DIR = ROOT / "models" / "asr" / ASR_MODEL_NAME
SUPPORTED_AUDIO_EXTENSIONS = (
    ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm", ".aac", ".opus",
)
SUPPORTED_AUDIO_LABEL = "WAV/MP3/M4A/AAC/OGG/FLAC/WEBM/OPUS"
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 10 * 60
AUDIO_LIMIT_LABEL = "10 分钟、20 MB"
INITIAL_PROMPT = (
    "这是一段中文电话或当面交谈，可能涉及客服、转账、安全账户、验证码、"
    "银行卡、屏幕共享、贷款、征信、退款、刷单等词语。"
)
GENERIC_WARNING = (
    "语音转写可能受口音、噪声和同音字影响；系统按转写文本判断整段对话，"
    "未自动区分说话人，不能确认具体哪一方是受害者。请以原始录音为准。"
)


class SpeechError(ValueError):
    """User-facing speech input/recognition failure."""


@dataclass(frozen=True)
class SpeechSegment:
    start: float
    end: float
    text: str


@dataclass
class SpeechTranscript:
    text: str
    segments: list[SpeechSegment]
    model_name: str
    duration_seconds: float | None
    warnings: list[str] = field(default_factory=list)


def format_timestamp(seconds: float | None) -> str:
    """Format a duration for the transcript view."""
    try:
        value = max(0.0, float(seconds or 0.0))
    except (TypeError, ValueError):
        value = 0.0
    total = int(value)
    minutes, secs = divmod(total, 60)
    return f"{minutes:02d}:{secs:02d}"


def _audio_duration_seconds(data: bytes) -> float | None:
    """Read container duration without converting the audio into project files."""
    try:
        import av
    except ImportError as exc:
        raise SpeechError(
            "语音识别依赖未安装，请在主环境安装 requirements.txt 中的 faster-whisper 与 av。"
        ) from exc
    try:
        with av.open(io.BytesIO(data)) as container:
            if container.duration is not None:
                return float(container.duration) / 1_000_000.0
            durations: list[float] = []
            for stream in container.streams:
                if stream.type != "audio":
                    continue
                if stream.duration is not None and stream.time_base is not None:
                    durations.append(float(stream.duration * stream.time_base))
            return max(durations) if durations else None
    except Exception as exc:
        raise SpeechError(
            "无法读取该音频文件，请确认文件没有损坏，并尝试转换为 WAV 或 MP3 后重试。"
        ) from exc


def validate_audio(filename: str, data: bytes) -> float | None:
    """Validate extension, size and duration; return duration if available."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        raise SpeechError(
            f"不支持的音频格式，请上传 {SUPPORTED_AUDIO_LABEL} 文件。"
        )
    if not data:
        raise SpeechError("音频文件为空，请重新录音或选择文件。")
    if len(data) > MAX_AUDIO_BYTES:
        raise SpeechError(f"音频文件不能超过 {MAX_AUDIO_BYTES // (1024 * 1024)} MB。")
    duration = _audio_duration_seconds(data)
    if duration is not None:
        if duration < 0.3:
            raise SpeechError("音频太短，无法进行有效分析。")
        if duration > MAX_AUDIO_SECONDS:
            raise SpeechError(
                f"音频超过 {MAX_AUDIO_SECONDS // 60} 分钟，请截取需要分析的对话片段后重试。"
            )
    return duration


def _model_dir() -> Path:
    override = os.environ.get("AF_ASR_MODEL_DIR")
    return Path(override).expanduser() if override else ASR_MODEL_DIR


@lru_cache(maxsize=1)
def _load_model():
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SpeechError(
            "语音识别依赖未安装，请在主环境安装 requirements.txt 中的 faster-whisper 与 av。"
        ) from exc
    model_dir = _model_dir()
    if not (model_dir / "model.bin").is_file():
        raise SpeechError(
            "本地语音识别模型尚未准备。请先在本机运行 "
            "python scripts/download_asr_model.py --model small，然后刷新页面。"
        )
    try:
        return WhisperModel(
            str(model_dir),
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
    except Exception as exc:
        raise SpeechError(
            "语音识别模型加载失败。请确认模型目录完整，且当前 CPU 支持 int8 推理。"
        ) from exc


def transcribe_audio(filename: str, data: bytes) -> SpeechTranscript:
    """Transcribe an in-memory audio file with the local Whisper model."""
    duration = validate_audio(filename, data)
    model = _load_model()
    try:
        segment_iter, info = model.transcribe(
            io.BytesIO(data),
            language="zh",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
            initial_prompt=INITIAL_PROMPT,
        )
        raw_segments = list(segment_iter)
    except Exception as exc:
        raise SpeechError(
            "语音转写失败。请检查音频是否清晰，或转换为 16 kHz 单声道 WAV 后重试。"
        ) from exc

    segments = [
        SpeechSegment(
            start=float(segment.start),
            end=float(segment.end),
            text=str(segment.text).strip(),
        )
        for segment in raw_segments
        if str(segment.text).strip()
    ]
    if not segments:
        raise SpeechError("没有识别到清晰的语音内容，请检查音量或重新录音。")

    text = "\n".join(segment.text for segment in segments).strip()
    info_duration = getattr(info, "duration", None)
    if duration is None and info_duration:
        duration = float(info_duration)
    return SpeechTranscript(
        text=text,
        segments=segments,
        model_name=ASR_MODEL_NAME,
        duration_seconds=duration,
        warnings=[GENERIC_WARNING],
    )
