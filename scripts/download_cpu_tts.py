## CPU音声合成の導入
"""CPU音声合成に必要なプログラムとモデルを取得する。

- モデルGGUF: download_config.json のURLから models/ へ取得し、
  サイズとSHA-256を検証する。
- プログラム (irodori-cpu-worker.exe):
  設定にURLがあれば bin/ へ取得してSHA-256検証する。
  URL未設定（要設定）の場合は次のどちらかを使う。
    --build-from-source : zapabob/irodori-CPU-windows を固定コミットで
                          cloneしてビルドする（要: Git, CMake, Ninja,
                          Clang, Visual Studio 2022 Build Tools）
    --from-dir DIR      : 既にビルド済みのexeがあるフォルダからコピーする

使い方:
    python scripts/download_cpu_tts.py [--skip-model] [--skip-binary]
    python scripts/download_cpu_tts.py --build-from-source
    python scripts/download_cpu_tts.py --from-dir path\\to\\build-win
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "scripts" / "download_config.json").read_text("utf-8"))


## ハッシュ計算
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


## ダウンロード
def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "irodori-realtime-vc/0.1"})
    done = 0
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done/1e6:.1f}/{total/1e6:.1f} MB",
                      end="", flush=True)
    print()
    tmp.replace(dest)


## 検証付き取得
def fetch_verified(url: str, dest: Path, sha256: str | None,
                   size: int | None = None) -> None:
    if dest.is_file() and sha256 and sha256_file(dest) == sha256:
        print(f"取得済み・検証OK: {dest}")
        return
    print(f"ダウンロード: {url}")
    download(url, dest)
    if size is not None and dest.stat().st_size != size:
        raise SystemExit(f"サイズ不一致: {dest} "
                         f"({dest.stat().st_size} != {size})。削除して再実行してください")
    if sha256:
        actual = sha256_file(dest)
        if actual != sha256:
            raise SystemExit(f"SHA-256不一致: {dest}\n  期待: {sha256}\n  実際: {actual}")
        print(f"SHA-256検証OK: {dest.name}")
    else:
        print(f"警告: SHA-256未設定のため検証なし: {dest.name} "
              f"(sha256={sha256_file(dest)})")


## モデル取得
def fetch_model() -> None:
    m = CONFIG["model"]
    fetch_verified(m["url"], ROOT / "models" / m["filename"],
                   m.get("sha256"), m.get("size_bytes"))


## プログラム取得
## say.exeは現行GUIで未使用のため取得しない
def fetch_binary_from_config() -> bool:
    ok = True
    for key in ("worker",):
        b = CONFIG["binary"][key]
        if not b.get("url"):
            print(f"要設定: {b['filename']} の配布URLが未設定です"
                  "（scripts/download_config.json）")
            ok = False
            continue
        fetch_verified(b["url"], ROOT / "bin" / b["filename"], b.get("sha256"))
    return ok


## 既存ビルドのコピー
def copy_binary_from_dir(src_dir: Path) -> None:
    for key in ("worker",):
        name = CONFIG["binary"][key]["filename"]
        src = src_dir / name
        if not src.is_file():
            raise SystemExit(f"見つかりません: {src}")
        dest = ROOT / "bin" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        print(f"コピー: {src} -> {dest} (sha256={sha256_file(dest)})")


## ソースからビルド
def build_from_source() -> None:
    b = CONFIG["binary"]
    src = ROOT / "third_party" / "irodori-CPU-windows"
    exe = src / "build-win" / "irodori-cpu-worker.exe"
    missing = [t for t in ("git", "cmake", "ninja", "clang++")
               if not shutil.which(t)]
    if missing:
        raise SystemExit(
            "ビルドに必要なツールがありません: " + ", ".join(missing) +
            "\nGit / CMake / Ninja / LLVM(Clang) / Visual Studio 2022 "
            "Build Tools（C++ x64ツール + Windows SDK）を入れて、"
            "x64 Native Tools Command Prompt から再実行してください。")
    if not (src / ".git").exists():
        subprocess.run(["git", "clone", b["source_repo"], str(src)], check=True)
    subprocess.run(["git", "-C", str(src), "checkout", b["source_commit"]],
                   check=True)
    subprocess.run(
        ["cmake", "-S", str(src), "-B", str(src / "build-win"), "-G", "Ninja",
         "-DCMAKE_CXX_COMPILER=clang++", "-DCMAKE_BUILD_TYPE=Release",
         "-DIRODORI_SAY_ONLY=ON",
         "-DCMAKE_CXX_FLAGS=-D_USE_MATH_DEFINES -DNOMINMAX",
         "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded"], check=True)
    ## say.exeは作らない（workerだけビルドする）
    subprocess.run(["cmake", "--build", str(src / "build-win"),
                    "--target", "irodori-cpu-worker", "-j", "2"],
                   check=True)
    if not exe.is_file():
        raise SystemExit(f"ビルド後に見つかりません: {exe}")
    copy_binary_from_dir(src / "build-win")


## 実行入口
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-binary", action="store_true")
    ap.add_argument("--build-from-source", action="store_true")
    ap.add_argument("--from-dir", type=Path)
    args = ap.parse_args()

    if not args.skip_model:
        fetch_model()
    if not args.skip_binary:
        if args.from_dir:
            copy_binary_from_dir(args.from_dir)
        elif args.build_from_source:
            build_from_source()
        elif not fetch_binary_from_config():
            print("\nバイナリ未取得。次のどちらかで取得してください:")
            print("  python scripts/download_cpu_tts.py --build-from-source")
            print("  python scripts/download_cpu_tts.py --from-dir <ビルド済みフォルダ>")
            return 2
    print("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
