"""Speech feature tests use synthetic audio and a fake ASR engine."""
from pathlib import Path
import io
import wave

import pytest

from src import speech

ROOT = Path(__file__).resolve().parents[1]
DEMO_AUDIO = ROOT / "examples" / "fake_scam_call.wav"


def make_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


def test_timestamp_format():
    assert speech.format_timestamp(0) == "00:00"
    assert speech.format_timestamp(61.9) == "01:01"
    assert speech.format_timestamp(None) == "00:00"


def test_audio_validation():
    duration = speech.validate_audio("message.wav", make_wav())
    assert duration == pytest.approx(1.0, abs=0.05)

    with pytest.raises(speech.SpeechError):
        speech.validate_audio("message.exe", make_wav())
    with pytest.raises(speech.SpeechError):
        speech.validate_audio("message.wav", b"")
    with pytest.raises(speech.SpeechError):
        speech.validate_audio("message.wav", b"not an audio file")


def test_audio_size_and_duration_limits(monkeypatch):
    original_limit = speech.MAX_AUDIO_BYTES
    monkeypatch.setattr(speech, "MAX_AUDIO_BYTES", 100)
    with pytest.raises(speech.SpeechError):
        speech.validate_audio("message.wav", b"x" * 101)
    monkeypatch.setattr(speech, "MAX_AUDIO_BYTES", original_limit)

    monkeypatch.setattr(speech, "_audio_duration_seconds", lambda data: 601.0)
    with pytest.raises(speech.SpeechError):
        speech.validate_audio("message.wav", make_wav())

    monkeypatch.setattr(speech, "_audio_duration_seconds", lambda data: 0.1)
    with pytest.raises(speech.SpeechError):
        speech.validate_audio("message.wav", make_wav())


def test_transcription_contract_without_real_model(monkeypatch):
    captured = {}

    class FakeSegment:
        def __init__(self, start, end, text):
            self.start = start
            self.end = end
            self.text = text

    class FakeInfo:
        duration = 2.5

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            captured["audio"] = audio
            captured["kwargs"] = kwargs
            return (
                [
                    FakeSegment(0.0, 1.2, " 你好 "),
                    FakeSegment(1.2, 2.5, "这里是验证码 "),
                ],
                FakeInfo(),
            )

    monkeypatch.setattr(speech, "_load_model", lambda: FakeModel())
    transcript = speech.transcribe_audio("call.wav", make_wav(2.5))

    assert transcript.text == "你好\n这里是验证码"
    assert [(segment.start, segment.text) for segment in transcript.segments] == [
        (0.0, "你好"),
        (1.2, "这里是验证码"),
    ]
    assert transcript.model_name == speech.ASR_MODEL_NAME
    assert transcript.duration_seconds == pytest.approx(2.5, abs=0.1)
    assert transcript.warnings == [speech.GENERIC_WARNING]
    assert isinstance(captured["audio"], io.BytesIO)
    assert captured["kwargs"]["language"] == "zh"
    assert captured["kwargs"]["vad_filter"] is True


def test_empty_transcription_is_rejected(monkeypatch):
    class EmptyModel:
        def transcribe(self, audio, **kwargs):
            class Info:
                duration = 1.0

            return ([], Info())

    monkeypatch.setattr(speech, "_load_model", lambda: EmptyModel())
    with pytest.raises(speech.SpeechError):
        speech.transcribe_audio("call.wav", make_wav())


@pytest.mark.skipif(
    not (speech.ASR_MODEL_DIR / "model.bin").is_file()
    or not DEMO_AUDIO.is_file(),
    reason="local ASR model or demo audio is not present",
)
def test_demo_scam_call_transcription():
    transcript = speech.transcribe_audio(DEMO_AUDIO.name, DEMO_AUDIO.read_bytes())
    assert "验证码" in transcript.text
    assert "转账" in transcript.text or "安全账户" in transcript.text
    assert len(transcript.segments) >= 3
