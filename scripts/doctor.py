## 起動前チェック
"""起動前チェック: Python・主要パッケージの版と必要ファイルを表示する。

使い方:
    .venv-gui\\Scripts\\python.exe scripts\\doctor.py

問題があれば終了コード1。
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


## 版の取得
def version_of(module: str) -> str | None:
    try:
        m = importlib.import_module(module)
    except Exception:
        return None
    return getattr(m, "__version__", "unknown")


## 確認本体
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voicevox-only", action="store_true",
                    help="VOICEVOX専用環境としてチェックする（Irodori-TTS本体・GGUFを確認しない）")
    args = ap.parse_args()
    problems: list[str] = []

    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    if args.voicevox_only:
        if sys.version_info[:2] < (3, 10):
            problems.append("VOICEVOX専用環境はPython 3.10以上が必要です")
    elif not (3, 12) <= sys.version_info[:2] < (3, 13):
        problems.append("フル構成（Irodori-TTS）はPython 3.12が必要です")

    pkgs = ["sherpa_onnx", "huggingface_hub", "numpy", "sounddevice", "soundfile", "soxr"]
    if not args.voicevox_only:
        pkgs = ["torch", "transformers", "tokenizers"] + pkgs
    versions = {}
    for p in pkgs:
        v = version_of(p)
        versions[p] = v
        print(f"  {p}: {v or '未導入'}")
        if v is None:
            problems.append(f"{p} が未導入です")

    tf = versions.get("transformers") or ""
    if not args.voicevox_only and tf and not tf.startswith("5."):
        problems.append(
            f"transformers {tf} はGUI/GPU音声合成の要求（5系）と合いません。"
            "scripts/setup.py を実行し直してください")

    try:
        import torch
        print(f"  torch CUDA: {torch.cuda.is_available()}"
              f" (cuda={getattr(torch.version, 'cuda', None)})")
    except Exception:
        pass

    ## 必要ファイルの確認（VOICEVOX専用環境ではIrodori-TTS側をスキップ）
    if not args.voicevox_only:
        for rel, label, required in [
                ("bin/irodori-cpu-worker.exe", "CPU音声合成プログラム", True),
                ("third_party/Irodori-TTS", "Irodori-TTS本体 (third_party)", True)]:
            p = ROOT / rel
            print(f"  {label}: {'あり' if p.exists() else 'なし'} ({rel})")
            if required and not p.exists():
                problems.append(f"{label} がありません: {rel}"
                                "（scripts/setup.py / download_cpu_tts.py を実行）")
        ggufs = [g for g in (ROOT / "models").rglob("*.gguf")
                 if "voice" not in g.name.lower()] if (ROOT / "models").is_dir() else []
        print(f"  CPU用モデルGGUF: {ggufs[0].name if ggufs else 'なし'}")
        if not ggufs:
            problems.append("CPU用モデルGGUFがありません"
                            "（scripts/download_cpu_tts.py を実行）")

    if problems:
        print("\n問題:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
