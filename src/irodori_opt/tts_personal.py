## GPU音声合成（固定話者）
"""登録した話者で合成する。tts_genericを土台にしている。

- WAVを話者プロファイル（.pt）に変換して保存する。
- 合成時は不要なEncoderを外し、VRAMを空ける。
- 話者まわりの計算結果を発話間で使い回す。
"""

from __future__ import annotations

import gc
import re
from pathlib import Path

import soundfile as sf
import torch
from irodori_tts.codec import DACVAECodec
from irodori_tts.inference_runtime import SamplingResult
from irodori_tts.model import CONDITION_NAMES, half_rotary
from torch import nn

from irodori_opt.tts_generic import GenericOptimizedIrodoriTTS


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip())
    return cleaned or "speaker"


## 話者KVキャッシュ
class CrossUtteranceSpeakerKVCache:
    """同じ話者の計算結果を発話間で使い回す。"""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._orig_encode_speaker = model._encode_speaker
        self._orig_project_context = model.project_context
        self._cached_ref_sig: tuple | None = None
        self._cached_speaker_state: torch.Tensor | None = None
        self._cached_speaker_mask: torch.Tensor | None = None
        self._cached_block_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self.hits = 0
        self.misses = 0
        self._installed = False

    @staticmethod
    def _ref_signature(ref_latent: torch.Tensor, ref_mask: torch.Tensor, batch_size: int) -> tuple:
        return (
            batch_size,
            tuple(ref_latent.shape),
            int(ref_mask.shape[-1]),
            float(ref_latent[0, 0, 0].item()),
            float(ref_latent[0, -1, -1].item()),
        )

    def clear(self) -> None:
        self._cached_ref_sig = None
        self._cached_speaker_state = None
        self._cached_speaker_mask = None
        self._cached_block_kv = None

    def install(self) -> None:
        if self._installed:
            return
        cache = self
        model = self.model

        def _cached_encode_speaker(batch, text):
            if batch.get("speaker_state_override") is not None or batch.get("ref_latent") is None:
                return cache._orig_encode_speaker(batch, text)
            sig = cache._ref_signature(batch["ref_latent"], batch["ref_mask"], int(text.shape[0]))
            if cache._cached_ref_sig == sig and cache._cached_speaker_state is not None:
                cache.hits += 1
                return cache._cached_speaker_state, cache._cached_speaker_mask
            cache.misses += 1
            spk, spk_mask = cache._orig_encode_speaker(batch, text)
            cache._cached_ref_sig = sig
            cache._cached_speaker_state = spk.detach()
            cache._cached_speaker_mask = spk_mask.detach()
            block_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            for block in model.blocks:
                attn = block.attention
                head_shape = (attn.heads, attn.head_dim)
                k_spk = attn.k_norm(attn.wk_speaker(cache._cached_speaker_state).unflatten(-1, head_shape))
                v_spk = attn.wv_speaker(cache._cached_speaker_state).unflatten(-1, head_shape)
                block_kv.append((k_spk.detach(), v_spk.detach()))
            cache._cached_block_kv = block_kv
            return cache._cached_speaker_state, cache._cached_speaker_mask

        def _cached_project_context(conditions):
            if (
                cache._cached_block_kv is None
                or cache._cached_speaker_state is None
                or conditions.speaker.data_ptr() != cache._cached_speaker_state.data_ptr()
            ):
                return cache._orig_project_context(conditions)
            out_kv = []
            for block, (k_spk, v_spk) in zip(model.blocks, cache._cached_block_kv, strict=True):
                attn = block.attention
                head_shape = (attn.heads, attn.head_dim)
                projected = []
                for name in CONDITION_NAMES:
                    if name == "speaker":
                        projected.append(k_spk)
                        projected.append(v_spk)
                    else:
                        state = getattr(conditions, name)
                        wk, wv = getattr(attn, "wk_" + name), getattr(attn, "wv_" + name)
                        projected.append(attn.k_norm(wk(state).unflatten(-1, head_shape)))
                        projected.append(wv(state).unflatten(-1, head_shape))
                k_pre = attn.k_norm(attn.wk_latent(conditions.prefix).unflatten(-1, head_shape))
                v_pre = attn.wv_latent(conditions.prefix).unflatten(-1, head_shape)
                out_kv.append((*projected, half_rotary(k_pre, conditions.prefix_positions), v_pre))
            return out_kv

        model._encode_speaker = _cached_encode_speaker
        model.project_context = _cached_project_context
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        self.model._encode_speaker = self._orig_encode_speaker
        self.model.project_context = self._orig_project_context
        self.clear()
        self._installed = False


## 話者登録
class SpeakerProfileStore:
    """speakers/*.pt の話者プロファイルを管理する。"""

    def __init__(self, speakers_dir: str | Path = "speakers") -> None:
        self.dir = Path(speakers_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def list_speakers(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.pt"))

    def get_latent_path(self, name: str) -> Path:
        p = self.dir / f"{name}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Speaker profile not found: {p}")
        return p

    def register_wav(
        self,
        wav_path: str | Path,
        name: str | None = None,
        *,
        max_ref_seconds: float = 30.0,
        device: str = "cuda",
    ) -> tuple[str, Path, float]:
        """WAVを話者プロファイルに変換する。終わったらEncoderを解放する。"""
        src = Path(wav_path)
        if not src.is_file():
            raise FileNotFoundError(f"Reference WAV not found: {src}")
        spk_name = _sanitize_name(name if name else src.stem)
        dst = self.dir / f"{spk_name}.pt"

        arr, sr = sf.read(str(src), dtype="float32")
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        max_samples = int(max_ref_seconds * sr)
        if len(arr) > max_samples:
            arr = arr[:max_samples]
        dur_s = len(arr) / float(sr)

        codec = DACVAECodec.load(
            repo_id="Aratako/Semantic-DACVAE-Japanese-32dim",
            device=device,
            dtype=torch.float32,
            deterministic_encode=True,
            deterministic_decode=True,
        )
        try:
            wav_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
            with torch.inference_mode():
                lat = codec.encode_waveform(
                    wav_t,
                    sample_rate=int(sr),
                    normalize_db=-16.0,
                    ensure_max=True,
                ).cpu()
            torch.save(lat.squeeze(0), dst)
        finally:
            del codec
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        return spk_name, dst, dur_s


## 合成本体
class PersonalOptimizedIrodoriTTS(GenericOptimizedIrodoriTTS):
    """登録話者で合成する。Encoder削除と話者KVキャッシュ付き。"""

    def __init__(
        self,
        *,
        steps: int = 2,
        decoder_variant: str = "w384-48k",
        precision: str = "int8",
        model_version: str = "v5",
        device: str = "cuda",
        speakers_dir: str | Path = "speakers",
        prune_encoder: bool = True,
        enable_speaker_kv_cache: bool = True,
    ) -> None:
        super().__init__(
            steps=steps,
            decoder_variant=decoder_variant,
            precision=precision,
            model_version=model_version,
            device=device,
        )
        self.store = SpeakerProfileStore(speakers_dir)
        self.encoder_pruned = False
        if prune_encoder:
            self.prune_encoder()
        self.speaker_kv_cache = CrossUtteranceSpeakerKVCache(self.rt.model)
        if enable_speaker_kv_cache:
            self.speaker_kv_cache.install()

    ## 不要部分の削除
    def prune_encoder(self) -> None:
        if self.encoder_pruned:
            return
        if hasattr(self.rt.codec.model, "encoder"):
            self.rt.codec.model.encoder = nn.Identity()
        if hasattr(self.rt.codec.model, "quantizer") and hasattr(self.rt.codec.model.quantizer, "in_proj"):
            self.rt.codec.model.quantizer.in_proj = nn.Identity()
        self.encoder_pruned = True
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    ## 合成実行
    def synthesize_speaker(
        self,
        text: str,
        speaker_name: str,
        *,
        max_ref_seconds: float = 30.0,
        max_seconds: float | None = None,
        seed: int = 1234,
        style_caption: str | None = None,
    ) -> SamplingResult:
        latent_path = self.store.get_latent_path(speaker_name)
        return self.synthesize(
            text=text,
            ref_latent=latent_path,
            max_ref_seconds=max_ref_seconds,
            max_seconds=max_seconds,
            seed=seed,
            style_caption=style_caption,
        )
