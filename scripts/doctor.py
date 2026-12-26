## 起動前チェック
"""起動前チェック: Python・主要パッケージの版・必要ファイル・ONNXキャッシュを表示する。

使い方:
    .venv-gui\\Scripts\\python.exe scripts\\doctor.py

setup.py が記録した .venv-gui/setup_mode.txt（full / cpu / voicevox）を自動判定します。
問題があれば終了コード1。
"""
from __future__ import annotations

import argparse
import importlib
import os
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


def detect_setup_mode(args: argparse.Namespace) -> str:
    if args.voicevox_only:
        return "voicevox"
    if args.cpu_only:
        return "cpu"
    if args.mode:
        return args.mode
    marker = ROOT / ".venv-gui" / "setup_mode.txt"
    if marker.is_file():
        saved = marker.read_text(encoding="utf-8").strip().lower()
        if saved in ("full", "cpu", "voicevox"):
            return saved
    return "full"


def check_asr_cache() -> Path | None:
    """ONNX 音声認識モデルがローカルにキャッシュ済みか確認する（通信なし）。"""
    env_dir = os.environ.get("IRODORI_VC_ASR_MODEL_DIR", "").strip()
    if env_dir and (Path(env_dir) / "encoder.int8.onnx").is_file():
        return Path(env_dir)
    try:
        from huggingface_hub import snapshot_download
        sys.path.insert(0, str(ROOT / "src"))
        from irodori_opt.asr_opt import ASR_MODEL_FILES, DEFAULT_ASR_REPO

        cached = snapshot_download(
            repo_id=DEFAULT_ASR_REPO,
            allow_patterns=ASR_MODEL_FILES,
            local_files_only=True,
        )
        return Path(cached)
    except Exception:
        return None


## 確認本体
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("full", "cpu", "voicevox"),
                    help="チェック対象の構成を明示指定（未指定時は setup_mode.txt から自動判定）")
    ap.add_argument("--cpu-only", action="store_true",
                    help="CPU軽量構成としてチェックする（PyTorch・Irodori-TTS本体を確認しない）")
    ap.add_argument("--voicevox-only", action="store_true",
                    help="VOICEVOX専用構成としてチェックする（PyTorch・Irodori-TTS本体・GGUFを確認しない）")
    args = ap.parse_args()
    mode = detect_setup_mode(args)
    problems: list[str] = []

    print(f"構成モード: {mode}")
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    if mode in ("voicevox", "cpu"):
        if sys.version_info[:2] < (3, 10):
            problems.append("CPU軽量構成 / VOICEVOX専用環境はPython 3.10以上が必要です")
    elif not (3, 12) <= sys.version_info[:2] < (3, 13):
        problems.append("フル構成（Irodori-TTS GPU）はPython 3.12が必要です")

    pkgs = ["sherpa_onnx", "huggingface_hub", "numpy", "sounddevice", "soundfile", "soxr"]
    if mode == "full":
        pkgs = ["torch", "transformers", "tokenizers", "dacvae"] + pkgs
    versions = {}
    for p in pkgs:
        v = version_of(p)
        versions[p] = v
        print(f"  {p}: {v or '未導入'}")
        if v is None:
            problems.append(f"{p} が未導入です")

    tf = versions.get("transformers") or ""
    if mode == "full" and tf and not tf.startswith("5."):
        problems.append(
            f"transformers {tf} はGUI/GPU音声合成の要求（5系）と合いません。"
            "scripts/setup.py を実行し直してください")

    if mode == "full":
        try:
            import torch
            print(f"  torch CUDA: {torch.cuda.is_available()}"
                  f" (cuda={getattr(torch.version, 'cuda', None)})")
        except Exception:
            pass

    ## ONNX 音声認識モデルキャッシュの確認（未取得でも初回起動時に自動DLされるため参考表示）
    asr_dir = check_asr_cache()
    print(f"  音声認識ONNXモデル: {'取得済み' if asr_dir else '未取得（初回起動時に自動取得）'}")

    ## CPU音声合成ファイルの確認（full / cpu モード）
    if mode in ("full", "cpu"):
        exe = ROOT / "bin" / "irodori-cpu-worker.exe"
        print(f"  CPU音声合成プログラム: {'あり' if exe.exists() else 'なし'} (bin/irodori-cpu-worker.exe)")
        if not exe.exists():
            problems.append("CPU音声合成プログラムがありません: bin/irodori-cpu-worker.exe"
                            "（scripts/setup.py / download_cpu_tts.py を実行）")
        ggufs = [g for g in (ROOT / "models").rglob("*.gguf")
                 if "voice" not in g.name.lower()] if (ROOT / "models").is_dir() else []
        print(f"  CPU用モデルGGUF: {ggufs[0].name if ggufs else 'なし'}")
        if not ggufs:
            problems.append("CPU用モデルGGUFがありません"
                            "（scripts/download_cpu_tts.py を実行）")

    ## Irodori-TTS本体（full モードのみ）
    if mode == "full":
        tp = ROOT / "third_party" / "Irodori-TTS"
        print(f"  Irodori-TTS本体 (third_party): {'あり' if tp.exists() else 'なし'} (third_party/Irodori-TTS)")
        if not tp.exists():
            problems.append("Irodori-TTS本体がありません: third_party/Irodori-TTS"
                            "（scripts/setup.py を実行）")

    if problems:
        print("\n問題:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
