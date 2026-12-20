## セットアップ
"""セットアップ一式: venv作成・依存導入・third_party取得・CPU TTS取得。

使い方（リポジトリルートで）:
    py -3.12 scripts\\setup.py              # 全部
    py -3.12 scripts\\setup.py --build-cpu-tts   # CPUプログラムをソースからビルド

構成:
    .venv-gui  GUI + 音声認識 + 音声合成（単一venv）

開発PCで動作確認済みの組み合わせ（NeMo 2.7.3 + transformers 5.27.1）を
そのまま再現します。環境は分けません。NeMoはtransformers 4.57系を
要求するため同時には入れられず、先にNeMo一式、次にtransformersを
上書きする2段階で入れます（開発PCの導入順と同じ）。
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


## venv作成と依存導入
def make_venv(name: str, packages: list[str]) -> None:
    py = venv_python(name)
    if not py.exists():
        run([sys.executable, "-m", "venv", str(ROOT / name)], "環境の作成")
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"],
        "pipの更新")
    run([str(py), "-m", "pip", "install", *packages], "依存パッケージの導入")


## セットアップ本体
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-cpu-tts", action="store_true")
    ap.add_argument("--build-cpu-tts", action="store_true",
                    help="CPUプログラムをソースからビルドする")
    ap.add_argument("--torch-index-url",
                    help="torch取得先（例: https://download.pytorch.org/whl/cu126）。"
                         "未指定はPyPI既定")
    args = ap.parse_args()

    ## Pythonは3.12のみ（上流Irodori-TTSが3.12以上を要求するため）
    if not (3, 12) <= sys.version_info[:2] < (3, 13):
        raise SystemExit(
            "\n[エラー] Pythonの版が合いません。\n"
            f"理由: 現在のPythonは{sys.version.split()[0]}ですが、"
            "このツールはPython 3.12が必要です"
            "（上流Irodori-TTSの要求）。\n"
            "対処: Python 3.12を入れてから、SETUP.batをもう一度"
            "実行してください。")

    ## torchは最初に1回だけ入れる（通常版→CUDA版の入れ直しをしない）
    py = venv_python(".venv-gui")
    if not py.exists():
        run([sys.executable, "-m", "venv", str(ROOT / ".venv-gui")],
            "環境（.venv-gui）の作成")
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"],
        "pipの更新")
    torch_cmd = [str(py), "-m", "pip", "install"]
    if args.torch_index_url:
        torch_cmd += ["--index-url", args.torch_index_url]
    run(torch_cmd + ["torch", "torchaudio"], "torchの導入")

    ## 1段階目: NeMo一式（transformersは4.57系が入る）
    gui_pkgs = ["huggingface-hub>=0.34.0",
                "numpy>=1.26.0", "safetensors>=0.7.0", "sounddevice>=0.5.0",
                "soundfile>=0.13.0", "soxr>=0.5.0", "torchao>=0.16.0",
                "Pillow>=10.0.0", "nemo_toolkit[asr]==2.7.3",
                "sentencepiece", "peft"]
    run([str(py), "-m", "pip", "install", *gui_pkgs],
        "音声認識（NeMo）等の導入")
    ## dacvaeとdescript-audiotoolsは別に入れる
    ## dacvaeはPyPIに無いためGitから入れる（開発PCで動作確認済みの
    ## コミットに固定）。ただし依存のdescript-audiotools 0.7.2が
    ## protobuf<3.20を要求し、NeMoのprotobuf~=5.29.5と競合して
    ## 同時導入できない。開発PCではprotobuf 5.29.6と同居して動作
    ## しているため、依存解決を外す--no-depsで本体だけ入れる
    ## （dacvaeはimport時にaudiotoolsを必須とする）
    run([str(py), "-m", "pip", "install", "--no-deps",
         "dacvae @ git+https://github.com/facebookresearch/dacvae"
         "@414c20785fc3a28373073ea8ef7a1316eeeaca6e",
         "descript-audiotools==0.7.2"], "音声コーデック（dacvae）の導入")
    ## audiotools/dacvaeの実行時依存のうち、NeMo一式では入らないもの
    ## （開発PCに入っているものを再現。protobufとtorch-stoiは開発PCの
    ## 動作環境に無い／版が合わないため入れない）
    run([str(py), "-m", "pip", "install",
         "argbind>=0.3.7", "einops", "pyloudnorm", "julius", "ffmpy",
         "pystoi", "flatten-dict", "markdown2", "randomname",
         "importlib-resources"], "音声コーデックの依存パッケージの導入")
    ## silentcipherは別に入れる
    ## PyPI版1.0.5はtorch<=2.0.0を要求し、Tensor入力にも未対応で
    ## encode_wavが落ちる。開発PCで動作確認済みのSesameAILabs版
    ## （torch>=2.4.0、Tensor対応）をコミット固定でGitから入れる。
    ## 依存はNeMo一式等で入るため--no-depsで本体だけ入れる。
    ## 版番号がPyPI版と同じ1.0.5のため、既に入っているとpipが
    ## 入れ替えを省いてしまう。--force-reinstallで確実に入れ替える
    run([str(py), "-m", "pip", "install", "--no-deps", "--force-reinstall",
         "silentcipher @ git+https://github.com/SesameAILabs/silentcipher.git"
         "@d46d7d0893a583d8968ab3a6626e2289faec9152"],
        "透かし（silentcipher）の導入")
    ## 2段階目: transformersを動作確認済みの版へ上書き
    run([str(venv_python(".venv-gui")), "-m", "pip", "install",
         "transformers==5.27.1"], "transformersの導入")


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
            ## 失敗を成功扱いにしない
            ## GPU合成だけ使う場合は--skip-cpu-ttsで明示的に外せるため、
            ## ここまで来た失敗は非ゼロで終わらせて気付けるようにする
            ## エラー表示が画面の上の方へ流れていても分かるよう、
            ## 締めの案内自体に理由と対処の要約を入れる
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

    ## 完了時の案内は利用者向けに（doctorは問題調査用なので出さない）
    print("\nセットアップが完了しました。")
    print("START.batをダブルクリックして起動してください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
