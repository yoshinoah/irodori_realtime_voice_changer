## セットアップ
"""セットアップ一式: venv作成・依存導入・third_party取得・CPU TTS取得。

使い方（リポジトリルートで）:
    py -3.12 scripts\\setup.py              # 全部
    py -3.12 scripts\\setup.py --build-cpu-tts   # CPUプログラムをソースからビルド

構成:
    .venv-gui  GUI + 音声認識（sherpa-onnx）+ 音声合成（単一venv）

音声認識は sherpa-onnx（C++ / INT8 ONNX）を使うため NeMo 不要です。
--voicevox-only の場合は PyTorch も導入せず約30秒で完了します。
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "scripts" / "download_config.json").read_text("utf-8"))
IS_WIN = sys.platform.startswith("win")


## venvのPython
def venv_python(name: str) -> Path:
    return ROOT / name / ("Scripts/python.exe" if IS_WIN else "bin/python")


## コマンド実行
## 失敗時はtracebackではなく、工程名と理由と対処を出す
## 具体的な原因は工程の途中で出るpipやgit自身のエラー表示になる
def run(cmd: list[str], label: str = "セットアップ") -> None:
    print("+", " ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True, cwd=ROOT)
    except subprocess.CalledProcessError as e:
        raise SystemExit(
            f"\n[エラー] {label}に失敗しました。\n"
            f"理由: コマンドが終了コード{e.returncode}で終わりました。"
            "具体的な原因は、この工程の途中で表示されたpipやgitの"
            "エラーです。\n"
            f"コマンド: {' '.join(cmd)}\n"
            "対処: この工程の表示で、接続できない・容量が足りない・"
            "版が合わない等の理由を確認して直してから、"
            "SETUP.batをもう一度実行してください。") from None
    except OSError as e:
        raise SystemExit(
            f"\n[エラー] {label}を開始できませんでした。\n"
            f"理由: {e}\n"
            "対処: 必要なプログラムが入っているか、ファイルが"
            "他のプログラムに使われていないか確認してから、"
            "SETUP.batをもう一度実行してください。") from None


## セットアップ本体
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-cpu-tts", action="store_true")
    ap.add_argument("--voicevox-only", action="store_true",
                    help="VOICEVOX専用（Irodori-TTS本体・コーデック・CPU合成モデルを導入しない軽量構成）")
    ap.add_argument("--build-cpu-tts", action="store_true",
                    help="CPUプログラムをソースからビルドする")
    ap.add_argument("--torch-index-url",
                    help="torch取得先（例: https://download.pytorch.org/whl/cu126）。"
                         "未指定はPyPI既定")
    args = ap.parse_args()

    ## VOICEVOX専用は Python 3.10〜3.13 対応。フル構成は上流 Irodori-TTS の要求により 3.12 固定。
    if args.voicevox_only:
        if sys.version_info[:2] < (3, 10):
            raise SystemExit(
                "\n[エラー] Pythonの版が合いません。\n"
                f"理由: 現在のPythonは{sys.version.split()[0]}ですが、"
                "VOICEVOX専用構成にはPython 3.10以上が必要です。\n"
                "対処: Python 3.12等を入れてから、もう一度実行してください。")
    elif not (3, 12) <= sys.version_info[:2] < (3, 13):
        raise SystemExit(
            "\n[エラー] Pythonの版が合いません。\n"
            f"理由: 現在のPythonは{sys.version.split()[0]}ですが、"
            "フル構成（Irodori-TTS）はPython 3.12が必要です"
            "（上流Irodori-TTSの要求）。\n"
            "対処: Python 3.12を入れてから、SETUP.batをもう一度"
            "実行してください。")

    py = venv_python(".venv-gui")
    if not py.exists():
        run([sys.executable, "-m", "venv", str(ROOT / ".venv-gui")],
            "環境（.venv-gui）の作成")
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"],
        "pipの更新")

    ## 共通の軽量依存（GUI + sherpa-onnx 音声認識）— PyTorch・NeMo 不要
    core_pkgs = [
        "huggingface-hub>=0.34.0",
        "numpy>=1.26.0",
        "sounddevice>=0.5.0",
        "soundfile>=0.13.0",
        "soxr>=0.5.0",
        "Pillow>=10.0.0",
        "sherpa-onnx>=1.10.0",
    ]

    if args.voicevox_only:
        run([str(py), "-m", "pip", "install", *core_pkgs],
            "GUI・音声認識（sherpa-onnx）の導入")
        print("\nVOICEVOX専用（軽量構成・PyTorch不要）のセットアップが完了しました。")
        print("VOICEVOX を起動した状態で START.bat をダブルクリックし、")
        print("オーディオタブの「音声合成」で「VOICEVOX (起動中)」を選んでください。")
        return 0

    ## フル構成: torchは最初に1回だけ入れる（通常版→CUDA版の入れ直しをしない）
    torch_cmd = [str(py), "-m", "pip", "install"]
    if args.torch_index_url:
        torch_cmd += ["--index-url", args.torch_index_url]
    run(torch_cmd + ["torch<2.15", "torchaudio<2.15"], "torchの導入")

    ## GUI + 音声認識（sherpa-onnx）+ Irodori-TTS 依存を一括導入
    full_pkgs = core_pkgs + [
        "safetensors>=0.7.0",
        "torchao>=0.16.0",
        "peft",
        "sentencepiece",
        "transformers==5.27.1",
    ]
    run([str(py), "-m", "pip", "install", *full_pkgs],
        "音声認識（sherpa-onnx）・音声合成依存の導入")

    ## dacvae / descript-audiotools（protobuf競合回避のため --no-deps で本体のみ導入）
    run([str(py), "-m", "pip", "install", "--no-deps",
         "dacvae @ git+https://github.com/facebookresearch/dacvae"
         "@414c20785fc3a28373073ea8ef7a1316eeeaca6e",
         "descript-audiotools==0.7.2"], "音声コーデック（dacvae）の導入")
    ## audiotools/dacvae のランタイム依存パッケージ
    run([str(py), "-m", "pip", "install",
         "argbind>=0.3.7", "einops", "pyloudnorm", "julius", "ffmpy",
         "pystoi", "flatten-dict", "markdown2", "randomname",
         "importlib-resources"], "音声コーデックの依存パッケージの導入")
    ## silentcipher（torch>=2.4対応版をGitから強制再導入）
    run([str(py), "-m", "pip", "install", "--no-deps", "--force-reinstall",
         "silentcipher @ git+https://github.com/SesameAILabs/silentcipher.git"
         "@d46d7d0893a583d8968ab3a6626e2289faec9152"],
        "透かし（silentcipher）の導入")


    ## Irodori-TTS本体の取得
    tp = ROOT / "third_party" / "Irodori-TTS"
    if not (tp / ".git").exists():
        if not shutil.which("git"):
            raise SystemExit(
                "\n[エラー] Irodori-TTS本体を取得できませんでした。\n"
                "理由: Gitが入っていません。\n"
                "対処: Gitを入れてから、SETUP.batをもう一度実行して"
                "ください。")
        run(["git", "clone", CONFIG["third_party"]["irodori_tts_repo"],
             str(tp)], "Irodori-TTS本体の取得")
    rev = CONFIG["third_party"].get("irodori_tts_revision")
    if rev:
        run(["git", "-C", str(tp), "checkout", rev],
            "Irodori-TTS本体の版の切り替え")
    else:
        print("注意: Irodori-TTS のrevision未固定（要設定）。"
              "scripts/download_config.json で固定してください")

    if not args.skip_cpu_tts:
        ## 失敗理由の要約を受け取る（締めの案内にも理由を出すため）
        summary_file = (Path(tempfile.gettempdir())
                        / "irodori-vc-setup-error.txt")
        summary_file.unlink(missing_ok=True)
        cmd = [sys.executable, str(ROOT / "scripts" / "download_cpu_tts.py"),
               "--error-summary-file", str(summary_file)]
        if args.build_cpu_tts:
            cmd.append("--build-from-source")
        p = subprocess.run(cmd, cwd=ROOT)
        if p.returncode != 0:
            # 失敗時は要約を表示して終了
            try:
                summary = summary_file.read_text("utf-8").strip()
            except OSError:
                summary = ""
            print("\nセットアップは完了していません。")
            print("失敗した工程: CPU音声合成に必要なファイルの取得")
            if summary:
                print(summary)
            else:
                print("理由: 上の方に表示された[エラー]を確認して"
                      "ください。")
                print("対処: その対処をしてから、SETUP.batをもう一度"
                      "実行してください。")
            print("GPU合成だけ使う場合は、CPU音声合成の取得を省いて"
                  "セットアップできます。このフォルダでコマンド"
                  "プロンプトを開き、次を実行してください:")
            print("  SETUP.bat --skip-cpu-tts")
            return p.returncode

    ## 完了案内
    print("\nセットアップが完了しました。")
    print("START.batをダブルクリックして起動してください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
