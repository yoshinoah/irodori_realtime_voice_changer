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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "scripts" / "download_config.json").read_text("utf-8"))
IS_WIN = sys.platform.startswith("win")


## venvのPython
def venv_python(name: str) -> Path:
    return ROOT / name / ("Scripts/python.exe" if IS_WIN else "bin/python")


## コマンド実行
def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


## venv作成と依存導入
def make_venv(name: str, packages: list[str]) -> None:
    py = venv_python(name)
    if not py.exists():
        run([sys.executable, "-m", "venv", str(ROOT / name)])
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    run([str(py), "-m", "pip", "install", *packages])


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

    ## torchは最初に1回だけ入れる（通常版→CUDA版の入れ直しをしない）
    py = venv_python(".venv-gui")
    if not py.exists():
        run([sys.executable, "-m", "venv", str(ROOT / ".venv-gui")])
    run([str(py), "-m", "pip", "install", "--upgrade", "pip"])
    torch_cmd = [str(py), "-m", "pip", "install"]
    if args.torch_index_url:
        torch_cmd += ["--index-url", args.torch_index_url]
    run(torch_cmd + ["torch", "torchaudio"])

    ## 1段階目: NeMo一式（transformersは4.57系が入る）
    gui_pkgs = ["huggingface-hub>=0.34.0",
                "numpy>=1.26.0", "safetensors>=0.7.0", "sounddevice>=0.5.0",
                "soundfile>=0.13.0", "soxr>=0.5.0", "torchao>=0.16.0",
                "Pillow>=10.0.0", "nemo_toolkit[asr]==2.7.3",
                "sentencepiece", "peft"]
    run([str(py), "-m", "pip", "install", *gui_pkgs])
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
         "descript-audiotools==0.7.2"])
    ## audiotools/dacvaeの実行時依存のうち、NeMo一式では入らないもの
    ## （開発PCに入っているものを再現。protobufとtorch-stoiは開発PCの
    ## 動作環境に無い／版が合わないため入れない）
    run([str(py), "-m", "pip", "install",
         "argbind>=0.3.7", "einops", "pyloudnorm", "julius", "ffmpy",
         "pystoi", "flatten-dict", "markdown2", "randomname",
         "importlib-resources"])
    ## silentcipherは別に入れる
    ## PyPI版1.0.5はtorch<=2.0.0を要求し、Tensor入力にも未対応で
    ## encode_wavが落ちる。開発PCで動作確認済みのSesameAILabs版
    ## （torch>=2.4.0、Tensor対応）をコミット固定でGitから入れる。
    ## 依存はNeMo一式等で入るため--no-depsで本体だけ入れる。
    ## 版番号がPyPI版と同じ1.0.5のため、既に入っているとpipが
    ## 入れ替えを省いてしまう。--force-reinstallで確実に入れ替える
    run([str(py), "-m", "pip", "install", "--no-deps", "--force-reinstall",
         "silentcipher @ git+https://github.com/SesameAILabs/silentcipher.git"
         "@d46d7d0893a583d8968ab3a6626e2289faec9152"])
    ## 2段階目: transformersを動作確認済みの版へ上書き
    run([str(venv_python(".venv-gui")), "-m", "pip", "install",
         "transformers==5.27.1"])


    ## Irodori-TTS本体の取得
    tp = ROOT / "third_party" / "Irodori-TTS"
    if not (tp / ".git").exists():
        if not shutil.which("git"):
            raise SystemExit("git が必要です（third_party/Irodori-TTS の取得）")
        run(["git", "clone", CONFIG["third_party"]["irodori_tts_repo"], str(tp)])
    rev = CONFIG["third_party"].get("irodori_tts_revision")
    if rev:
        run(["git", "-C", str(tp), "checkout", rev])
    else:
        print("注意: Irodori-TTS のrevision未固定（要設定）。"
              "scripts/download_config.json で固定してください")

    if not args.skip_cpu_tts:
        cmd = [sys.executable, str(ROOT / "scripts" / "download_cpu_tts.py")]
        if args.build_cpu_tts:
            cmd.append("--build-from-source")
        p = subprocess.run(cmd, cwd=ROOT)
        if p.returncode != 0:
            print("CPU TTS取得が未完了です（上の案内を参照）")

    print("\n次に doctor で確認してください:")
    print(r"  .venv-gui\Scripts\python.exe scripts\doctor.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
