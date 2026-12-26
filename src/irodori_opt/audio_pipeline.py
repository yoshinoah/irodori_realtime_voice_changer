## 音声入出力・加工・発話検出（VAD）
"""GUI（Tkinter）に依存しない音声処理ロジックをまとめたモジュール。

- デバイス一覧の整理（WASAPI優先・MME 31文字切り詰め統合・WDM-KS除外）
- ピッチ・話速調整（通常設定時のファストパス付き）
- WASAPIコールバック再生用のスレッドセーフなバッファ（AudioPlaybackBuffer）
- マイク入力の20msフレーム分割・発話区間検出（VadSegmenter）
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

import numpy as np
import sounddevice as sd


## オーディオデバイス一覧
def list_audio_devices() -> tuple[list[tuple[int, str, str]], list[tuple[int, str, str]]]:
    """機器名ごとに最適なホストAPIを1つだけ選んだ (inputs, outputs) を返す。"""
    # コールバック＋ステレオ出力でWASAPIを安定動作させる（機器の既定レートで再生・フル名）。
    # WDM-KSは低レベルAPIで仮想ドライバとの不整合・別名重複が多いため除外する。
    rank = {"Windows WASAPI": 0, "Windows DirectSound": 1, "MME": 2}
    devs, apis = sd.query_devices(), sd.query_hostapis()
    best_in, best_out = {}, {}
    for i, d in enumerate(devs):
        api = apis[d["hostapi"]]["name"]
        if api == "Windows WDM-KS":
            continue
        key = f"{d['name']} ({api})"
        item = (rank.get(api, 4), i, d["name"], key)
        # MMEは名前を31文字で切るため、先頭31文字で同じ機器とみなす。
        group = d["name"][:31]
        if d["max_input_channels"] > 0:
            if group not in best_in or item < best_in[group]:
                best_in[group] = item
        if d["max_output_channels"] > 0:
            if group not in best_out or item < best_out[group]:
                best_out[group] = item
    ins = [(i, label, key) for _r, i, label, key in best_in.values()]
    outs = [(i, label, key) for _r, i, label, key in best_out.values()]
    return ins, outs


def reinit_audio_devices() -> None:
    """PortAudioを再初期化して後付け機器（Steam Link等）を認識させる。

    注意: sounddeviceにはデバイス一覧を再取得する公開APIが無いため、
    ストリームが全て閉じている停止中限定で非公開APIを呼び出す。
    """
    try:
        sd._terminate()
        sd._initialize()
    except Exception:
        pass


## 音程を保った伸縮（WSOLA）とピッチ・話速適用
def wsola_stretch(x: np.ndarray, speed: float) -> np.ndarray:
    """WSOLAで長さだけ変える。speed>1で短く、<1で長くする。"""
    target = int(round(len(x) / speed))
    if abs(speed - 1.0) < 1e-6 or target <= 0:
        return np.asarray(x, dtype=np.float32)
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2048:
        # 短すぎる断片は線形補間で長さだけ合わせる
        pos = np.linspace(0, len(x) - 1, target)
        return np.interp(pos, np.arange(len(x)), x).astype(np.float32)
    win, hop, tol = 1024, 256, 160
    window = np.hanning(win)
    out = np.zeros(target + win)
    norm = np.zeros(target + win)
    out[:win] += x[:win] * window
    norm[:win] += window
    out_pos = hop
    ana_pos = hop * speed
    overlap = min(win - hop, 384)
    from numpy.lib.stride_tricks import sliding_window_view

    while out_pos + win < len(out) and ana_pos + win < len(x):
        expected = int(round(ana_pos))
        ref = out[out_pos:out_pos + overlap].copy()
        n = norm[out_pos:out_pos + overlap]
        ref = np.where(n > 1e-3, ref / np.maximum(n, 1e-3), 0.0)
        lo = max(0, expected - tol)
        hi = min(len(x) - win, expected + tol)
        if hi <= lo:
            break
        cand = sliding_window_view(x[lo:hi + overlap], overlap)
        ref_e = np.sqrt(np.sum(ref * ref)) + 1e-9
        cand_e = np.sqrt(np.sum(cand * cand, axis=1)) + 1e-9
        best = lo + int(np.argmax((cand @ ref) / (cand_e * ref_e)))
        out[out_pos:out_pos + win] += x[best:best + win] * window
        norm[out_pos:out_pos + win] += window
        out_pos += hop
        ana_pos += hop * speed
    out, norm = out[:target], norm[:target]
    out = np.where(norm > 1e-3, out / np.maximum(norm, 1e-3), out)
    return out.astype(np.float32)


def apply_pitch_speed(
    a48: np.ndarray,
    pitch_semi: float,
    speed: float,
    out_sr: int,
    gain_db: float = 0.0,
) -> np.ndarray:
    """高さ・話速・出力レート・音量を適用する（無変更時はファストパス）。"""
    no_pitch = abs(pitch_semi) < 1e-6
    no_speed = abs(speed - 1.0) < 1e-6
    if no_pitch and no_speed and out_sr == 48000:
        y = np.asarray(a48, dtype=np.float32)
    else:
        import soxr

        ratio = 2 ** (pitch_semi / 12)
        if not no_pitch:
            y = soxr.resample(
                a48, int(48000 * ratio), 48000, quality="HQ"
            ).astype(np.float32)
        else:
            y = a48
        y = wsola_stretch(y, speed / ratio)
        if out_sr != 48000:
            y = soxr.resample(y, 48000, out_sr, quality="HQ").astype(np.float32)

    if abs(gain_db) > 1e-6:
        y = y * (10 ** (gain_db / 20))
    return np.clip(y, -1.0, 1.0).astype(np.float32)


## 再生用リングバッファ
class AudioPlaybackBuffer:
    """WASAPIコールバックから安全に読み出せる再生バッファ。"""

    def __init__(self, channels: int) -> None:
        self.channels = 2 if channels >= 2 else 1
        self._queue: deque[np.ndarray] = deque()
        self._lock = threading.Lock()
        self._cur = np.zeros(0, dtype=np.float32)

    def push(self, samples: np.ndarray) -> None:
        if len(samples):
            with self._lock:
                self._queue.append(np.asarray(samples, dtype=np.float32))

    def fill(self, outdata: np.ndarray, frames: int) -> None:
        """PortAudioのOutputStreamコールバック本体。"""
        filled = 0
        with self._lock:
            while filled < frames:
                if len(self._cur) == 0:
                    if not self._queue:
                        break
                    self._cur = self._queue.popleft()
                take = min(frames - filled, len(self._cur))
                seg = self._cur[:take]
                self._cur = self._cur[take:]
                outdata[filled:filled + take, 0] = seg
                if self.channels == 2:
                    outdata[filled:filled + take, 1] = seg
                filled += take
        if filled < frames:
            outdata[filled:] = 0.0


## マイク入力の発話区間検出（VAD）
class VadSegmenter:
    """任意長チャンクを20msフレームへ分割し、発話区間を切り出す。"""

    def __init__(
        self,
        sample_rate: int,
        channels: int,
        *,
        on_utterance: Callable[[np.ndarray, float], None],
        on_speech_start: Callable[[], None] | None = None,
        on_speech_discard: Callable[[], None] | None = None,
        frame_ms: int = 20,
        pre_roll_frames: int = 13,
        min_speech_ms: int = 200,
        max_speech_ms: int = 5000,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_ms = frame_ms
        self.frame_len = int(sample_rate * frame_ms / 1000)
        self.pre_roll_frames = pre_roll_frames
        self.min_frames = int(min_speech_ms // frame_ms)
        self.max_frames = int(max_speech_ms // frame_ms)
        self._on_utterance = on_utterance
        self._on_speech_start = on_speech_start
        self._on_speech_discard = on_speech_discard

        self.in_speech = False
        self.current_rms = 0.0
        self._frames: list[np.ndarray] = []
        self._pre: list[np.ndarray] = []
        self._silence = 0
        self._last_voice = 0.0
        self._in_buf = np.zeros(0, dtype=np.float32)

    def reset_muted(self) -> None:
        self.current_rms = 0.0
        self.in_speech = False
        self._in_buf = np.zeros(0, dtype=np.float32)

    def feed(
        self,
        indata: np.ndarray,
        *,
        thresh: float,
        silence_ms: int,
        now: float | None = None,
    ) -> None:
        """録音チャンクを受け取り、20ms単位でVAD判定を進める。"""
        chunk = (
            indata.mean(axis=1).astype(np.float32)
            if self.channels > 1 and indata.ndim > 1
            else (indata[:, 0].copy() if indata.ndim > 1 else np.asarray(indata, dtype=np.float32))
        )
        buf = np.concatenate([self._in_buf, chunk]) if len(self._in_buf) else chunk
        pos = 0
        while pos + self.frame_len <= len(buf):
            self._process_frame(
                buf[pos:pos + self.frame_len].copy(),
                thresh=thresh,
                silence_ms=silence_ms,
                now=now,
            )
            pos += self.frame_len
        self._in_buf = buf[pos:].copy() if pos < len(buf) else np.zeros(0, dtype=np.float32)

    def _process_frame(
        self,
        mono: np.ndarray,
        *,
        thresh: float,
        silence_ms: int,
        now: float | None = None,
    ) -> None:
        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        self.current_rms = rms
        max_sil = max(1, silence_ms // self.frame_ms)
        if rms >= thresh:
            self._last_voice = time.perf_counter() if now is None else now
            if not self.in_speech:
                self.in_speech = True
                self._frames = list(self._pre)
                if self._on_speech_start is not None:
                    self._on_speech_start()
            self._frames.append(mono)
            self._silence = 0
            if len(self._frames) >= self.max_frames:
                self._emit()
        elif self.in_speech:
            self._frames.append(mono)
            self._silence += 1
            if self._silence >= max_sil:
                if len(self._frames) - self._silence >= self.min_frames:
                    self._emit()
                elif self._on_speech_discard is not None:
                    self._on_speech_discard()
                self.in_speech = False
                self._frames = []
                self._silence = 0
        else:
            self._pre.append(mono)
            if len(self._pre) > self.pre_roll_frames:
                self._pre.pop(0)

    def _emit(self) -> None:
        arr = np.concatenate(self._frames, axis=0)
        self._frames = []
        self._on_utterance(arr, self._last_voice)
