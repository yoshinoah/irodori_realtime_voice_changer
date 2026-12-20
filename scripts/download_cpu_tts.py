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
import http.client
import json
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "scripts" / "download_config.json").read_text("utf-8"))
SUMMARY_FILE: Path | None = None


## 失敗理由の要約を残す
## setup.pyの締めの案内でも理由が分かるよう、理由と対処だけを
## ファイルへ書く（エラー表示が画面の上の方へ流れても読める）
def record_error_summary(message: str) -> None:
    if SUMMARY_FILE is None:
        return
    lines = [line for line in message.splitlines()
             if line.startswith(("理由:", "対処:"))]
    if not lines:
        lines = [line for line in message.splitlines() if line.strip()][:1]
    try:
        SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")
    except OSError:
        pass


## ハッシュ計算
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


## ダウンロード失敗の案内
## tracebackではなく、理由と次にやることを出す
def download_failed(dest: Path, url: str, reason: str, action: str) -> SystemExit:
    return SystemExit(
        f"\n[エラー] {dest.name} を取得できませんでした。\n"
        f"理由: {reason}\n"
        f"配布先: {url}\n"
        f"対処: {action}")


## ダウンロード
def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "irodori-realtime-vc/0.1"})
    done = 0
    try:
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
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        if e.code == 404:
            raise download_failed(
                dest, url,
                "配布先にファイルが見つかりません（HTTP 404）。"
                "配布が始まっていないか、配布先が変わった可能性があります。",
                "最新版を入手してSETUP.batをもう一度実行してください。"
                "それでも直らない場合は、配布元へ表示された配布先を"
                "添えて問い合わせてください。") from None
        raise download_failed(
            dest, url,
            f"配布先がエラーを返しました（HTTP {e.code}）。",
            "時間を置いてSETUP.batをもう一度実行してください。"
            "繰り返す場合は、配布元へ表示された配布先とHTTPの番号を"
            "添えて問い合わせてください。") from None
    except (urllib.error.URLError, TimeoutError,
            http.client.IncompleteRead, ConnectionError) as e:
        tmp.unlink(missing_ok=True)
        raise download_failed(
            dest, url,
            f"配布先へ接続できないか、途中で接続が切れました（{e}）。",
            "ネットワーク接続を確認し、VPN・プロキシ・セキュリティソフトが"
            "通信を止めていないか見直してから、SETUP.batをもう一度"
            "実行してください。") from None
    except OSError as e:
        tmp.unlink(missing_ok=True)
        raise download_failed(
            dest, url,
            f"取得したファイルを保存できませんでした（{e}）。",
            f"{dest.parent} の空き容量と書き込み権限を確認し、"
            "このフォルダ内のファイルを使っているプログラムを閉じてから、"
            "SETUP.batをもう一度実行してください。") from None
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
        actual_size = dest.stat().st_size
        dest.unlink(missing_ok=True)
        raise SystemExit(
            f"\n[エラー] {dest.name} の大きさが想定と違います。\n"
            "理由: 取得したファイルが途中で切れているか、想定と違う"
            "ファイルです。問題のファイルは削除しました。\n"
            f"詳細: 想定 {size} バイト、実際 {actual_size} バイト\n"
            "対処: SETUP.batをもう一度実行してください。繰り返す場合は、"
            "配布元へこの表示を添えて問い合わせてください。")
    if sha256:
        actual = sha256_file(dest)
        if actual != sha256:
            dest.unlink(missing_ok=True)
            raise SystemExit(
                f"\n[エラー] {dest.name} の中身が想定と違います。\n"
                "理由: ファイルが壊れているか、想定と違うファイルです"
                "（SHA-256不一致）。問題のファイルは削除しました。\n"
                f"詳細: 期待 {sha256}、実際 {actual}\n"
                "対処: SETUP.batをもう一度実行してください。繰り返す場合は、"
                "配布元へこの表示を添えて問い合わせてください。")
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
            print(f"\n[エラー] {b['filename']} を取得できませんでした。")
            print("理由: この版には配布先が設定されていません。")
            print("対処: 配布先が設定された最新版を入手してください。")
            record_error_summary(
                "理由: この版には配布先が設定されていません。\n"
                "対処: 配布先が設定された最新版を入手してください。")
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
            raise SystemExit(
                f"\n[エラー] {name} が見つかりませんでした。\n"
                f"理由: 指定したフォルダにファイルがありません: {src}\n"
                "対処: ビルド済みファイルがあるフォルダを指定し直して、"
                "もう一度実行してください。")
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
            "\n[エラー] CPU音声合成プログラムをビルドできませんでした。\n"
            "理由: ビルドに必要なツールがありません: "
            + ", ".join(missing) +
            "\n対処: Git / CMake / Ninja / LLVM(Clang) / Visual Studio 2022 "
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
        raise SystemExit(
            "\n[エラー] ビルドしたはずのファイルが見つかりませんでした。\n"
            f"理由: 次の場所にありません: {exe}\n"
            "対処: ビルド中の表示でエラーを確認して、もう一度実行して"
            "ください。")
    copy_binary_from_dir(src / "build-win")


## 実行入口
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-binary", action="store_true")
    ap.add_argument("--build-from-source", action="store_true")
    ap.add_argument("--from-dir", type=Path)
    ap.add_argument("--error-summary-file", type=Path,
                    help="失敗理由の要約を書くファイル（setup.py用）")
    args = ap.parse_args()
    global SUMMARY_FILE
    SUMMARY_FILE = args.error_summary_file

    try:
        if not args.skip_model:
            fetch_model()
        if not args.skip_binary:
            if args.from_dir:
                copy_binary_from_dir(args.from_dir)
            elif args.build_from_source:
                build_from_source()
            elif not fetch_binary_from_config():
                print("開発者向けの代替手段:")
                print("  python scripts/download_cpu_tts.py --build-from-source")
                print("  python scripts/download_cpu_tts.py "
                      "--from-dir <ビルド済みフォルダ>")
                return 2
    except SystemExit as e:
        ## 案内文つきの失敗は、要約を残してからそのまま表示する
        if isinstance(e.code, str):
            record_error_summary(e.code)
            print(e.code, file=sys.stderr)
            return 1
        raise
    except subprocess.CalledProcessError as e:
        ## 外部コマンドの失敗もtracebackにしない
        cmd = " ".join(str(x) for x in e.cmd)
        print("\n[エラー] CPU音声合成プログラムの準備に失敗しました。")
        print(f"理由: 次のコマンドが終了コード{e.returncode}で"
              "終わりました。")
        print(f"コマンド: {cmd}")
        print("対処: コマンド実行中の表示で不足しているツールや接続の"
              "問題を確認して直してから、もう一度実行してください。")
        record_error_summary(
            f"理由: コマンドが終了コード{e.returncode}で終わりました"
            f"（{cmd}）。\n"
            "対処: コマンド実行中の表示で不足しているツールや接続の"
            "問題を確認して直してから、もう一度実行してください。")
        return e.returncode or 1
    except OSError as e:
        print("\n[エラー] ファイルの読み書きに失敗しました。")
        print(f"理由: {e}")
        print("対処: 空き容量と書き込み権限を確認し、対象ファイルを"
              "使っているプログラムを閉じてから、もう一度実行してください。")
        record_error_summary(
            f"理由: ファイルの読み書きに失敗しました（{e}）。\n"
            "対処: 空き容量と書き込み権限を確認し、対象ファイルを"
            "使っているプログラムを閉じてから、もう一度実行してください。")
        return 1
    print("完了")
    return 0


if __name__ == "__main__":
    sys.exit(main())
