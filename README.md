# Irodori Realtime Voice Changer (CPU Offload) | 配信用・VRChat用

DeNA Parakeet-ja dialogue（音声認識）+ Irodori-TTS（音声合成）の
リアルタイムボイスチェンジャーです。音声認識・音声合成ともCPU/GPUを
切り替えられ、全CPU構成ではVRAMを使わないため、ゲームやPCVRと
一緒に使えます。

作者: よしのあ (@yoshinoah_vrc)

## できること

- 音声認識: DeNA版Parakeet-ja dialogue。CPU（4/6/8スレッド）/ GPU
- 音声合成: CPU（4/6/8スレッド）/ GPU（2・4ステップ切替）
- プリセット: 軽量4（PCVR向け、VRAM 0）/ 標準6 / 高速8 / GPU
- 話者はWAVファイル（5〜30秒）から登録
- 認識文は文単位で順に合成・再生（40文字超の長文だけ読点で分割）。
  遅延をログに表示
- 話し方プリセット（複数選択・自由指定・自作モード追加）
- 声質コントロール（声の高さ・話す速さ・音量）
- 話者タイル（画像選択・名前変更・削除・並び替え）、マイクテスト、ミュート
- 「固有名詞を登録」で、認識させたい固有名詞や造語を登録できる
- 設定は次回起動時に復元される

## 使い方

前提: Windows、Python 3.11〜3.12、Git。
GPU構成を使う場合はCUDA対応GPUが必要です。

1. Releasesから配布版をダウンロードして展開する
2. `SETUP.bat` をダブルクリックする（初回のみ）
3. `START.bat` をダブルクリックしてGUIを起動する
4. 「+ WAVを登録」で参照音声（5〜30秒）を登録する
5. プリセットとマイク/出力デバイスを選んで「開始」を押す

初回セットアップと初回起動では、モデルをダウンロードします
（合計数GB、ネットワークが必要です）。

### 固有名詞の登録

GUIの「固有名詞を登録」ボタンで `config/hotwords.txt` が開きます。
認識させたい固有名詞や造語を1行に1単語ずつ書いて保存し、
GUIで停止→開始すると反映されます。書き方の目安はファイルの先頭に
書いてあります。

## フォルダ構成

```
src/irodori_opt/
  gui_app.py      GUI本体
  asr_opt.py      音声認識（Parakeetのみ）
  tts_generic.py  音声合成（汎用・GPU）
  tts_personal.py 音声合成（固定話者・軽量化）
  tts_cpu.py      音声合成（CPU・外部プログラム+GGUF、VRAM 0）
scripts/          セットアップ・取得・起動前チェック
speakers/         話者プロファイル
speaker_images/   話者タイル画像
voices/           CPU用声ファイル
models/           モデル（\初回取得）
bin/              CPU用プログラム（配布バイナリ）
config/           設定・固有名詞・追加した話し方
```

## セットアップの詳細（開発者向け）

`SETUP.bat` が実行する `scripts/setup.py` は、次のことを行います。

1. `.venv-gui`（単一の仮想環境）を作成し、GUI・音声認識・音声合成の
   依存を導入する。版は開発PCで動作確認済みの組み合わせ
   （NeMo 2.7.3 + transformers 5.27.1）に固定
2. `third_party/Irodori-TTS` を取得する
3. CPU用モデルGGUF（約1.76GB）を `models/` へ取得し、
   サイズとSHA-256を検証する
4. CPU用プログラムを `bin/` へ取得する

手動で実行する場合:

```bat
git clone <このリポジトリ> irodori-realtime-voice-changer
cd irodori-realtime-voice-changer
py -3.12 scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126
.venv-gui\Scripts\python.exe scripts\doctor.py
```

CPU用プログラムをソースからビルドする場合は、
Git / CMake / Ninja / LLVM(Clang) / Visual Studio 2022 Build Tools
（C++ x64ツール + Windows SDK）が必要です。

```bat
py -3.12 scripts\download_cpu_tts.py --build-from-source
py -3.12 scripts\download_cpu_tts.py --from-dir <ビルド済みフォルダ>
```

### 配置場所の変更（環境変数）

既定はリポジトリ内の `bin/` `models/` `speakers/` `speaker_images/`
`voices/` です。別の場所を使う場合は `IRODORI_VC_ROOT` /
`IRODORI_VC_WORKER_EXE` / `IRODORI_VC_MODEL_DIR` /
`IRODORI_VC_SPEAKERS_DIR` / `IRODORI_VC_SPEAKER_IMAGES_DIR` /
`IRODORI_VC_VOICES_DIR` / `IRODORI_VC_OUTPUTS_DIR` で指定できます。

## ライセンス・注意

コードはMIT License（LICENSE参照）。モデル重み・話者プロファイルは
同梱しません。利用モデル・ランタイムの出典とライセンスは
NOTICE.md を参照してください（CC BY 4.0の出典表記を含む）。
本人の同意なく特定人物の声を複製・なりすましに使わないでください。

## 既知の問題（公開前）

- CPU用プログラム（worker / say）の配布URLとSHA-256が未設定。
  GitHub Releasesにビルド済みプログラムを置くまでは、セットアップで
  CPU合成部品を取得できない
- 話者登録のGPU用プロファイル作成がCUDA固定のため、GPUがない環境では
  WAV登録で失敗する。CPU用声ファイルの作成はworkerプログラム必須
- CPU合成部品の取得に失敗しても、セットアップは警告だけで
  成功扱いで終わる
- 起動前チェック（doctor）が、未使用のsayプログラムを必須扱いしている
- Irodori-TTS本体とモデルのrevisionが固定されていない
- Python 3.11対応と、上流Irodori-TTSのPython 3.12以上要求が
  食い違う可能性がある
- CUDAがない環境でもGPUプリセットを選べてしまう
- クリーン環境でセットアップから起動まで通るかの確認が未完了
