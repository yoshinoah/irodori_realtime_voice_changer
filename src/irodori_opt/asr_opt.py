## 音声認識
"""DeNA Parakeet-ja dialogue（INT8 ONNX / sherpa-onnx）を使う。CPU専用・VRAM 0。

- PyTorch・NeMo に依存せず、sherpa-onnx の C++ コアのみで高速推論する。
- スレッド数（4 / 6 / 8）は呼び出し側で指定する。
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import soxr
from huggingface_hub import snapshot_download

DEFAULT_ASR_REPO = "ktat/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-dialogue-int8"
ASR_MODEL_FILES = [
    "encoder.int8.onnx",
    "decoder.int8.onnx",
    "joiner.int8.onnx",
    "tokens.txt",
]


## 入力音声の整形
def _ensure_16k(audio: np.ndarray, sample_rate: int, normalize: bool = False) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sample_rate != 16000 and len(arr) > 0:
        arr = soxr.resample(arr, sample_rate, 16000, quality="HQ").astype(np.float32)
    if normalize and len(arr) > 0:
        peak = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
        # 小さいマイク音量を上げる。無音まで大きくしないよう最大8倍。
        if rms > 0.0015 and peak < 0.5:
            gain = min(8.0, 0.5 / max(peak, 1e-6))
            arr = np.clip(arr * gain, -0.99, 0.99).astype(np.float32)
        # 発話の端が切れないよう、前後に150msの無音を足す。
        pad = np.zeros(2400, dtype=np.float32)
        arr = np.concatenate([pad, arr, pad], axis=0)
    return arr


def resolve_asr_model_dir(
    repo_id: str = DEFAULT_ASR_REPO,
    model_dir: str | Path | None = None,
) -> Path:
    """ONNX モデル格納ディレクトリを返す（未取得なら Hugging Face から取得）。"""
    env_dir = os.environ.get("IRODORI_VC_ASR_MODEL_DIR", "").strip()
    local = Path(model_dir) if model_dir else (Path(env_dir) if env_dir else None)
    if local and local.is_dir():
        return local
    return Path(snapshot_download(repo_id=repo_id, allow_patterns=ASR_MODEL_FILES))


## 認識本体
class OptimizedParakeetASR:
    """sherpa-onnx（CPU・INT8）版 Parakeet-ja dialogue 音声認識。"""

    def __init__(
        self,
        num_threads: int = 6,
        *,
        repo_id: str = DEFAULT_ASR_REPO,
        model_dir: str | Path | None = None,
    ) -> None:
        import sherpa_onnx

        self.num_threads = max(1, int(num_threads))
        self.model_dir = resolve_asr_model_dir(repo_id=repo_id, model_dir=model_dir)
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(self.model_dir / "encoder.int8.onnx"),
            decoder=str(self.model_dir / "decoder.int8.onnx"),
            joiner=str(self.model_dir / "joiner.int8.onnx"),
            tokens=str(self.model_dir / "tokens.txt"),
            model_type="nemo_transducer",
            num_threads=self.num_threads,
            provider="cpu",
        )
        # 初回推論のオーバーヘッドを吸収するため無音でウォームアップ
        self.transcribe_ja(np.zeros(16000, dtype=np.float32), normalize=False)

    ## 認識実行
    def transcribe_ja(self, audio: np.ndarray, sample_rate: int = 16000, normalize: bool = True) -> str:
        audio_16k = _ensure_16k(audio, sample_rate, normalize=normalize)
        if len(audio_16k) == 0:
            return ""
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, audio_16k)
        self.recognizer.decode_stream(stream)
        return str(stream.result.text).strip()
