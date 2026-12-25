## 音声認識
"""DeNA Parakeet-ja dialogueを使う。CPU/GPU切り替え可。

- bf16: GPU、VRAM約1.2GB
- int8: GPU、VRAM約0.8GB
- cpu: VRAM不使用。スレッド数は呼び出し側で設定する。
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path

import numpy as np
import soxr
import torch
from huggingface_hub import hf_hub_download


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


## GPU実行時の型変換
def _wrap_encoder_bf16(asr_model) -> None:
    orig_fwd = asr_model.encoder.forward

    def _bf16_fwd(*args, **kwargs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            res = orig_fwd(*args, **kwargs)
        if isinstance(res, tuple):
            return (res[0].float(),) + res[1:]
        return res.float()

    asr_model.encoder.forward = _bf16_fwd


## ホットワード
def _load_hotwords(hotwords_file: str | Path | None) -> list[str]:
    if not hotwords_file:
        return []
    p = Path(hotwords_file)
    if not p.is_file():
        return []
    words: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.append(w)
    return words


def _configure_decoding(
    model,
    hotwords: list[str] | None = None,
    hotwords_score: float = 1.5,
    hotwords_alpha: float = 1.0,
) -> int:
    """CUDA Graphデコーダーを止め、必要ならホットワードを設定する。"""
    applied = 0
    try:
        from omegaconf import OmegaConf, open_dict

        with open_dict(model.cfg.decoding):
            model.cfg.decoding.greedy.use_cuda_graph_decoder = False
            if hotwords:
                from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import (
                    BoostingTreeModelConfig,
                )

                model.cfg.decoding.greedy.boosting_tree = OmegaConf.structured(
                    BoostingTreeModelConfig(
                        key_phrases_list=list(hotwords),
                        context_score=float(hotwords_score),
                        depth_scaling=2.0,
                        source_lang="ja",
                        use_triton=False,  # WindowsではTritonを使わない
                    )
                )
                model.cfg.decoding.greedy.boosting_tree_alpha = float(hotwords_alpha)
                applied = len(hotwords)
        model.change_decoding_strategy(model.cfg.decoding)
    except Exception as exc:
        logging.getLogger(__name__).warning("Failed to configure decoding / boosting_tree: %s", exc)
        applied = 0
    return applied


## モデル読み込み
def _load_nemo_asr(
    repo_id: str,
    filename: str,
    mode: str,
    hotwords_file: str | Path | None = None,
    hotwords_score: float = 1.5,
    hotwords_alpha: float = 1.0,
):
    """モードとホットワードを指定してモデルを読む。"""
    if mode not in ("fp32", "bf16", "int8", "cpu"):
        raise ValueError(f"Unsupported mode: {mode}")
    device = "cpu" if mode == "cpu" else "cuda"
    logging.getLogger("nemo_logger").setLevel(logging.ERROR)
    import nemo.collections.asr as nemo_asr

    nemo_path = hf_hub_download(repo_id, filename)
    model = nemo_asr.models.ASRModel.restore_from(nemo_path, map_location=device)
    model.eval()
    phrases = _load_hotwords(hotwords_file)
    num_hw = _configure_decoding(model, phrases, hotwords_score=hotwords_score, hotwords_alpha=hotwords_alpha)

    if device == "cuda":
        if mode == "bf16":
            model.encoder.to(torch.bfloat16)
            _wrap_encoder_bf16(model)
        elif mode == "int8":
            from torchao.quantization import Int8WeightOnlyConfig, quantize_

            model.encoder.to(torch.bfloat16)
            quantize_(model.encoder, Int8WeightOnlyConfig())
            _wrap_encoder_bf16(model)
        gc.collect()
        torch.cuda.empty_cache()
    return model, device, num_hw


## 認識本体
class OptimizedParakeetASR:
    """fp32 / bf16 / int8 / cpu対応。ホットワードは任意。"""

    def __init__(
        self,
        mode: str = "bf16",
        *,
        hotwords_file: str | Path | None = None,
        hotwords_score: float = 1.5,
        hotwords_alpha: float = 1.0,
    ) -> None:
        self.mode = mode
        self.model, self.device, self.num_hotwords = _load_nemo_asr(
            "dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue",
            "parakeet-tdt_ctc-0.6b-ja-dialogue.nemo",
            mode,
            hotwords_file=hotwords_file,
            hotwords_score=hotwords_score,
            hotwords_alpha=hotwords_alpha,
        )
        with torch.inference_mode():
            self.model.transcribe([np.zeros(16000, dtype=np.float32)], verbose=False)

    ## 認識実行
    def transcribe_ja(self, audio: np.ndarray, sample_rate: int = 16000, normalize: bool = True) -> str:
        audio_16k = _ensure_16k(audio, sample_rate, normalize=normalize)
        with torch.inference_mode():
            out = self.model.transcribe([audio_16k], verbose=False)
        if not out:
            return ""
        item = out[0]
        return (item.text if hasattr(item, "text") else str(item)).strip()


