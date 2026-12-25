## GPU音声合成（汎用）
"""参照WAVごとに話者を変えられるGPU音声合成。

PDDのスケジュール、モデル差し替え、蒸留デコーダーは、
DeNAのMITライセンス公開コードを基にしている。
- https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step
- https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder
"""

from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_IRODORI_REPO = _REPO_ROOT / "third_party" / "Irodori-TTS"
if _IRODORI_REPO.exists() and str(_IRODORI_REPO) not in sys.path:
    sys.path.insert(0, str(_IRODORI_REPO))

import irodori_tts.checkpoint
import irodori_tts.generation
import torch
from huggingface_hub import snapshot_download
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    SamplingResult,
    download_hf_checkpoint,
)
from safetensors.torch import load_file
from torch import nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_

_ORIG_DIT_CLS = irodori_tts.checkpoint.TextToLatentRFDiT
_STRIDES = {48000: (12, 10, 8, 2), 24000: (12, 10, 4, 2)}


## 蒸留デコーダー
class _Snake(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).square()


class _Residual(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            _Snake(channels),
            nn.Conv1d(channels, channels, 7, padding=3 * dilation, dilation=dilation),
            _Snake(channels),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class DistilledDecoder(nn.Module):
    """48kHz用の蒸留デコーダー。"""

    def __init__(self, width: int, sample_rate: int) -> None:
        super().__init__()
        self.projection = nn.Conv1d(32, 1024, 1)
        self.intro = nn.Conv1d(1024, width, 7, padding=3)
        self.blocks = nn.ModuleList()
        for i, stride in enumerate(_STRIDES[sample_rate]):
            before, after = width // 2**i, width // 2 ** (i + 1)
            self.blocks.append(
                nn.Sequential(
                    _Snake(before),
                    nn.ConvTranspose1d(before, after, 2 * stride, stride=stride, padding=stride // 2),
                    *(_Residual(after, d) for d in (1, 3, 9)),
                )
            )
        last = width // 16
        self.post = nn.Sequential(_Snake(last), nn.Conv1d(last, 1, 7, padding=3), nn.Tanh())

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        x = self.intro(self.projection(latent))
        for block in self.blocks:
            x = block(x)
        return self.post(x)

    @classmethod
    def from_pretrained(cls, directory: Path) -> tuple["DistilledDecoder", dict]:
        config = json.loads((directory / "config.json").read_text())
        decoder = cls(**config)
        decoder.load_state_dict(load_file(str(directory / "model.safetensors")))
        return decoder.eval().requires_grad_(False), config


## PDDスケジュール
def _pdd_schedule(steps: int) -> torch.Tensor:
    grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
    grid[0], grid[-1] = 1.0, 0.0
    return grid.float()[:: 128 // steps]


## PDD用に実行時処理を差し替える
def _patch_pdd_runtime(steps: int) -> None:
    class PDDModel(_ORIG_DIT_CLS):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            out = self.out_proj
            self.out_proj = nn.Linear(out.in_features, steps * out.out_features)

    @torch.inference_mode()
    def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
        x = initial_noise.float()
        context = model.project_context(conditions) if use_context_kv_cache else None
        times = _pdd_schedule(steps).to(x.device)
        for i in range(steps):
            t = times[i].expand(x.shape[0]).to(model.dtype)
            out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
            velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
            x = x + (times[i + 1] - times[i]) * velocity
        return x.to(model.dtype)

    irodori_tts.checkpoint.TextToLatentRFDiT = PDDModel
    irodori_tts.generation.sample_euler_rf_cfg = sample_pdd


## 合成本体
class GenericOptimizedIrodoriTTS:
    """参照WAVまたは参照latentを毎回指定して合成する。"""

    def __init__(
        self,
        *,
        steps: int = 2,
        decoder_variant: str = "w384-48k",
        precision: str = "int8",
        model_version: str = "v5",
        device: str = "cuda",
    ) -> None:
        if steps not in (2, 4):
            raise ValueError(f"steps must be 2 or 4, got {steps}")
        if precision not in ("bf16", "int8"):
            raise ValueError(f"precision must be 'bf16' or 'int8', got {precision}")
        if model_version not in ("v5", "v4.1"):
            raise ValueError(f"model_version must be 'v5' or 'v4.1', got {model_version}")

        self.steps = steps
        self.decoder_variant = decoder_variant
        self.precision = precision
        self.device = device

        _patch_pdd_runtime(steps)
        repo_id = f"dena-ai/Irodori-TTS-{model_version}-Small-PDD-{steps}step"
        ckpt = download_hf_checkpoint(repo_id)

        self.rt = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=ckpt,
                model_device=device,
                codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
                model_precision="bf16",
                codec_device=device,
                codec_precision="fp32",
                codec_deterministic_encode=True,
                codec_deterministic_decode=True,
            )
        )

        dec_root = Path(
            snapshot_download(
                "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder",
                allow_patterns=[f"{decoder_variant}/*"],
            )
        )
        dec_mod, _cfg = DistilledDecoder.from_pretrained(dec_root / decoder_variant)
        self.rt.codec.model.quantizer.out_proj = nn.Identity()
        self.rt.codec.model.decoder = dec_mod.to(device=self.rt.codec.device, dtype=self.rt.codec.dtype)

        if precision == "int8":
            quantize_(self.rt.model, Int8WeightOnlyConfig())

        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    @property
    def sample_rate(self) -> int:
        return int(self.rt.codec.sample_rate)

    ## 合成実行
    def synthesize(
        self,
        text: str,
        *,
        ref_wav: str | Path | None = None,
        ref_latent: str | Path | None = None,
        max_ref_seconds: float = 30.0,
        max_seconds: float | None = None,
        seed: int = 1234,
        style_caption: str | None = None,
    ) -> SamplingResult:
        if max_seconds is None:
            max_seconds = min(10.0, max(2.2, len(text) * 0.32 + 1.2))
        req = SamplingRequest(
            text=text,
            ref_wav=str(ref_wav) if ref_wav is not None else None,
            ref_latent=str(ref_latent) if ref_latent is not None else None,
            max_ref_seconds=max_ref_seconds,
            max_seconds=max_seconds,
            context_kv_cache=True,
            seed=seed,
            style_caption=style_caption,
        )
        return self.rt.synthesize(req)
