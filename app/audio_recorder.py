"""Synchronized Audio Recording, Playback, and Timeline Waveform Envelope for Kinect Mocap Studio."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import List, Optional, Tuple
import wave

import numpy as np


def list_audio_input_devices() -> List[Tuple[int, str]]:
    """Return list of (device_index, display_name) for available Windows audio input devices."""
    try:
        import sounddevice as sd
    except Exception:
        return []
    devices: List[Tuple[int, str]] = []
    seen_names = set()
    try:
        raw = sd.query_devices()
        default_in = sd.default.device[0] if isinstance(sd.default.device, (tuple, list)) else sd.default.device
        # Prefer MME / DirectSound / WASAPI cleanly without duplicates
        for idx, d in enumerate(raw):
            if int(d.get("max_input_channels", 0)) <= 0:
                continue
            name = str(d.get("name", f"Input {idx}")).strip()
            if not name or name.startswith("Microsoft Sound Mapper") or name.startswith("Primary Sound Capture"):
                continue
            key = name.lower()[:28]
            if key in seen_names:
                continue
            seen_names.add(key)
            tag = " [Default]" if idx == default_in else ""
            devices.append((idx, f"{name}{tag}"))
    except Exception:
        return []
    # Put Kinect Xbox NUI mic or Default near top for convenience
    devices.sort(key=lambda item: (0 if "xbox nui" in item[1].lower() else (1 if "[Default]" in item[1] else 2), item[1]))
    return devices


class AudioRecorder:
    """Non-blocking PCM WAV recorder synchronized with TakeRecorder."""

    def __init__(self, sample_rate: int = 44100, channels: int = 1):
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self._stream = None
        self._chunks: List[np.ndarray] = []
        self._lock = threading.Lock()
        self._recording = False
        self._out_path: Optional[Path] = None
        self._peak_level = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def peak_level(self) -> float:
        return self._peak_level

    def start(self, out_wav: Path, device_index: Optional[int] = None) -> bool:
        if self._recording:
            return False
        try:
            import sounddevice as sd
        except Exception:
            return False

        self._out_path = Path(out_wav)
        self._chunks = []
        self._peak_level = 0.0

        def _cb(indata, frames, time_info, status):
            if not self._recording:
                return
            arr = np.asarray(indata, dtype=np.float32)
            mono = arr.mean(axis=1) if arr.ndim == 2 and arr.shape[1] > 1 else arr.reshape(-1)
            self._peak_level = float(np.max(np.abs(mono))) if len(mono) > 0 else 0.0
            with self._lock:
                self._chunks.append(mono.copy())

        try:
            dev_info = sd.query_devices(device_index, "input") if device_index is not None else sd.query_devices(kind="input")
            sr = int(round(float(dev_info.get("default_samplerate", self.sample_rate))))
            if sr < 8000 or sr > 96000:
                sr = self.sample_rate
            self.sample_rate = sr
            in_ch = min(max(1, int(dev_info.get("max_input_channels", 1))), 2)
            self._recording = True
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=in_ch,
                dtype="float32",
                device=device_index,
                callback=_cb,
            )
            self._stream.start()
            return True
        except Exception:
            self._recording = False
            self._stream = None
            return False

    def stop(self) -> Optional[Path]:
        if not self._recording:
            return None
        self._recording = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        with self._lock:
            chunks = self._chunks
            self._chunks = []

        if not chunks or self._out_path is None:
            return None

        audio = np.concatenate(chunks, axis=0)
        pcm16 = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
        self._out_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(self._out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm16.tobytes())
        return self._out_path


class AudioPlayer:
    """Lightweight seekable WAV playback for Review Timeline synchronization."""

    def __init__(self):
        self._samples: Optional[np.ndarray] = None
        self._sr: int = 44100
        self._playing = False

    def load(self, wav_path: Optional[Path]) -> bool:
        self.stop()
        self._samples = None
        if wav_path is None or not Path(wav_path).exists():
            return False
        try:
            with wave.open(str(wav_path), "rb") as wf:
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                self._sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                return False
            if n_ch > 1:
                data = data.reshape(-1, n_ch).mean(axis=1)
            self._samples = data
            return True
        except Exception:
            self._samples = None
            return False

    def play_from(self, start_sec: float = 0.0, speed: float = 1.0) -> None:
        if self._samples is None or len(self._samples) == 0:
            return
        try:
            import sounddevice as sd
            sd.stop()
            idx = int(max(0, round(start_sec * self._sr)))
            if idx >= len(self._samples):
                return
            play_sr = int(np.clip(round(self._sr * speed), 8000, 192000))
            sd.play(self._samples[idx:], samplerate=play_sr, blocking=False)
            self._playing = True
        except Exception:
            self._playing = False

    def stop(self) -> None:
        if self._playing:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
            self._playing = False


def load_waveform_envelope(wav_path: Optional[Path], n_bins: int = 400) -> Optional[np.ndarray]:
    """Compute normalized [0..1] peak amplitude bins for timeline waveform rendering."""
    if wav_path is None or not Path(wav_path).exists():
        return None
    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw != 2 or not raw:
            return None
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_ch > 1:
            data = data.reshape(-1, n_ch).mean(axis=1)
        if len(data) < 4:
            return None
        bins = max(16, int(n_bins))
        edges = np.linspace(0, len(data), bins + 1, dtype=np.int64)
        env = np.zeros(bins, dtype=np.float32)
        for i in range(bins):
            seg = data[edges[i] : edges[i + 1]]
            if len(seg) > 0:
                env[i] = float(np.max(np.abs(seg)))
        mx = float(np.max(env))
        if mx > 1e-4:
            env = np.clip(env / max(mx, 0.08), 0.0, 1.0)
        return env
    except Exception:
        return None
