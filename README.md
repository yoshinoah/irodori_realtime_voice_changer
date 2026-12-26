# Irodori Realtime Voice Changer (CPU Offload) | 配信用・VRChat用

DeNA Parakeet-ja dialogue（音声認識）＋ Irodori-TTS / VOICEVOX（音声合成）を使った、**TTS 型のリアルタイムボイスチェンジャー**です。

複雑な外部コネクタや複数ウィンドウの連携を省き、**「1 つのシンプルな画面で迷わず使えること」** と **「ゲームや PCVR（VRChat）と同時に動かせる軽さ」** を重視して設計しました。

マイクで喋って声を変えるだけでなく、声を出せない場面や無言勢向けにテキスト打ち込みからの読み上げにも対応しています。

音声認識は C++ 製ランタイム（`sherpa-onnx`）＋ INT8 ONNX モデルを完全オフライン・CPU のみで実行し、認識処理自体を **60〜90 ms** まで短縮しています。

さらに音声合成側も、GPU の INT8 量子化・Speaker KV-Cache 固定化や CPU の C++ 常駐ワーカー＋ストリーミング再生で初音を **300〜500 ms** まで高速化しており、**無音判定を除いた純粋な変換処理は約 0.4〜0.6 秒** で完了します。

既定の無音判定（220 ms・スライダーで調整可）を含めても **話し終わりから声が出力されるまで約 0.6〜0.8 秒** と、一般的なブラウザ連携・クラウド音声認識型（約 1.0〜1.8 秒）と比べても低遅延で応答します。

音声合成は CPU / GPU / VOICEVOX を自由に切り替えられ、全 CPU 構成や VOICEVOX 連携では **VRAM 0 MB**、GPU 合成時でも **VRAM 約 1.4 GB** で動作するため、重いゲームや PCVR の邪魔をしません。

- 作者: のん (@nozomi_nonbiri)
- 詳しい解説・導入ガイド（note）: *準備中（公開後にリンクを追記します）*

## 画面イメージ

<table>
  <tr>
    <th width="33%">メイン</th>
    <th width="33%">オーディオ</th>
    <th width="33%">辞書・連携</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/main.png" width="260" alt="メイン画面"></td>
    <td align="center"><img src="docs/images/audio.png" width="260" alt="オーディオ画面"></td>
    <td align="center"><img src="docs/images/dict_osc.png" width="260" alt="辞書・連携画面"></td>
  </tr>
</table>

## できること

- 音声認識: DeNA版Parakeet-ja dialogue（`sherpa-onnx` INT8 ONNX / CPU 4・6・8スレッド / VRAM 0 MB）
- 音声合成: Irodori-TTS（CPU 4/6/8スレッド: C++製ランタイム `irodori-cpu` ＋ GGUF量子化モデルを常駐させて高速化 / GPU 2・4ステップ切替）、または VOICEVOX（起動中）連携
- プリセット: 軽量4（省CPU）/ 標準6（おすすめ）/ 高速8（CPUに余裕があるとき）/ GPU（VRAM 約 1.4 GB。CPU系はすべて VRAM 0 MB）
- 話者はWAVファイル（5〜30秒）から登録（画像選択・名前変更・削除・`←` / `→` ボタンで並び替え対応）
- 認識文は文単位で順に合成・再生（40文字超の長文だけ読点で分割し、遅延をログに表示）
- 話し方プリセット（Irodori-TTS専用・1つ選択・長文追加・削除）
- 声質コントロール（声の高さ・話す速さ・音量）
- チャット読み上げ（マイクミュート中でもEnterでテキストから発声）
- 辞書・連携タブ: 置き換え辞書（`replace.txt`）、読み（フリガナ）辞書（`reading.txt`）、VRChatチャットボックス＆入力中（`...`）OSC表示
- テスト発声（合成音声で動作確認）、ミュート、設定の自動保存・復元

## 使い方

### 1. 事前に必要なもの

| 項目 | 必要度 | 補足 |
|---|---|---|
| **Windows 10 / 11** | 必須 | 64bit環境 |
| **Python 3.12** | 必須 | [python.org](https://www.python.org/) から 3.12 系を導入（CPU軽量構成・VOICEVOX専用は Python 3.10 以上対応） |
| **Git** | フル構成のみ必須 | フル構成で Irodori-TTS 本体の取得に使用（CPU軽量構成・VOICEVOX専用では不要） |
| **NVIDIA GPU（CUDA対応）** | GPU構成のみ必須 | CPU構成・VOICEVOX連携のみなら GPU 不要（VRAM 0 MB） |
| **VB-Cable** | VRChat / Discord に流す場合 | 変換後の声をマイク入力として渡す仮想オーディオケーブル（[VB-Audio Virtual Cable](https://vb-audio.com/Cable/)） |
| **VOICEVOX** | VOICEVOX連携を使う場合 | 音声合成に VOICEVOX を使う場合は、あらかじめ起動しておく（利用時は各キャラ規約のクレジット表記必須） |

### 2. インストール手順

1. GitHubページ（https://github.com/yoshinoah/irodori_realtime_voice_changer）で **「Code」→「Download ZIP」** を選んでダウンロードし、好きな場所に展開（解凍）する（`git clone https://github.com/yoshinoah/irodori_realtime_voice_changer.git` でも可）
2. 初回のみ **`SETUP.bat`** をダブルクリックし、画面の案内に従って構成を 1 つ選ぶ（番号入力＋Enter）：
   - **`[1] フル構成`**（NVIDIA GPU ＋ CPU ＋ VOICEVOX）
   - **`[2] CPU軽量構成`**（Irodori CPU ＋ VOICEVOX / **PyTorch・Git 不要・VRAM 0**）
   - **`[3] VOICEVOX専用`**（超軽量 / **PyTorch・Git 不要**）

※ セットアップ中に必要なモデル（ONNX 音声認識モデル等）もまとめて取得し、最後に自動で導入チェックを行います（ネットワーク接続が必要です）。

### 3. 起動したあとの声の出し方

1. **`START.bat`** をダブルクリックして GUI を起動する
2. **声を用意する**
   - **Irodori-TTS を使う場合**：メインタブの **「+ WAVを登録」** から参照音声（5〜30秒のきれいな WAV）を登録し、表示された話者タイルをクリックして選択する
   - **VOICEVOX を使う場合**：あらかじめ VOICEVOX を起動しておき、オーディオタブの **「音声合成」** を **`VOICEVOX (起動中)`** に変更し、**「VOICEVOX話者」** から声を選ぶ
3. **マイクと出力先を選ぶ（オーディオタブ）**
   - **「マイク入力」**：使用するマイク（VRChat / Steam Link の場合は `マイク (Steam Streaming Microphone)`）
   - **「出力」**：
     - まず自分の耳で試す場合 → 普段のイヤホン／スピーカー
     - VRChat や Discord に流す場合 → **`CABLE Input (VB-Audio Virtual Cable)`** を選び、VRChat / Discord 側のマイク設定を **`CABLE Output (VB-Audio Virtual Cable)`** にする
   - ※ アプリ起動後に Steam Link やイヤホンを繋いだ場合は **「デバイス更新」** を押す
4. **メインタブで「開始」を押す**
   - 状態表示が **`● 動作中`** になったら、まず **「テスト発声」** を押して合成音声が鳴るか確認する
   - マイクに向かって話す（または一番下の **「チャット読み上げ」** に文字を打って Enter）と、変換された声が流れます

---

### 4. 各タブ・ボタンの意味

#### メインタブ

| 項目・ボタン | 意味・役割 |
|---|---|
| **話者タイル（`←` / `→`）** | Irodori-TTS で使う声を選択（上の `←` / `→` ボタンで並び替え可能） |
| **`+ WAVを登録`** | 参照音声（5〜30秒 WAV）から話者プロファイル（GPU用 `.pt` ＋ CPU用 `.voice.gguf`）を作成 |
| **`画像を選択`** | 選択中の話者タイルに表示する画像（PNG / JPG 等）を設定 |
| **`名前を変更`** | 選択中の話者の表示名を変更 |
| **`削除`** | 選択中の話者プロファイルを削除 |
| **`しきい値`** | 声として拾い始める音量の基準（雑音を拾うなら上げ、小さい声が切れるなら下げる） |
| **`無音判定`** | 話し終わりを確定するまでの無音時間（ms）。短いほど応答が速く、長いほど間を取っても途切れにくい |
| **音量メーター** | 現在のマイク入力レベルを表示（しきい値を超えると緑に反応） |
| **`開始`** | 音声認識・音声合成を読み込み、リアルタイム変換を開始 |
| **`停止`** | 変換と音声入出力を停止 |
| **`テスト発声`** | 現在の音声合成設定（Irodori / VOICEVOX）でテスト文を 1 回再生（生声は流れません） |
| **`ミュート`** | マイク入力を一時停止（ミュート中でも下の「チャット読み上げ」は使用可能） |
| **状態表示ボックス** | 現在の状態（`● 未開始` / `● モデル読み込み中...` / `● 動作中` / `● ミュート中` / `● 停止中`） |
| **`リアルタイムログ`** | 認識結果・置き換え結果・遅延内訳・エラーなどをリアルタイム表示 |
| **`チャット読み上げ`＋`送信`** | テキスト入力から直接読み上げ（Enter キーでも送信。無言勢モードや動作確認に便利） |

#### オーディオタブ

| 項目・ボタン | 意味・役割 |
|---|---|
| **`プリセット`** | 音声認識と音声合成の組み合わせを一括設定（`軽量 4` / `標準 6` / `高速 8` / `GPU`） |
| **`音声認識`** | 認識エンジン（DeNA Parakeet / `sherpa-onnx`）のスレッド数を選択（`CPU 4/6/8スレッド`・VRAM 0 MB） |
| **`音声合成`** | 合成エンジンを選択（`CPU 4/6/8スレッド` / `GPU` / `VOICEVOX (起動中)`） |
| **`ステップ`（2 / 4）** | GPU 合成時の推論ステップ数（2 は速さ優先、4 は音質・読み精度寄り。CPU 時は 4 固定） |
| **`マイク入力`** | 音声を取り込むマイクデバイスを選択 |
| **`出力`** | 合成音声を流す出力先を選択（イヤホン、または VRChat 向け `CABLE Input`） |
| **`デバイス更新`** | 停止中に押すとオーディオ機器を再スキャン（起動後に繋いだ Steam Link 等を反映。動作中に押した場合は案内ダイアログを表示） |
| **`VOICEVOX話者`＋`話者更新`** | VOICEVOX 選択時のみ有効。起動中の VOICEVOX から話者・スタイル一覧を再取得して選択 |
| **`話し方`（Irodori-TTS専用）** | 声の雰囲気を 1 つ選択（VOICEVOX では無効）。下の `長文を追加` → `モード追加` / `削除` で自作プリセットも保存可能 |
| **`声質コントロール`** | `声の高さ`（±6半音）・`話す速さ`（0.70x〜1.40x）・`音量`（±12dB）を調整（※音量以外を変えると、特にCPU合成時にプツプツ音や声の破綻が起きる場合があります） |

#### 辞書・連携タブ

| 項目・ボタン | 意味・役割 |
|---|---|
| **`置き換え辞書を開く`**（`config/replace.txt`） | 固定の誤変換を修正（書式: `変換前=変換後`、例: `金巻紙=黄巻紙`）。ログ・VRCチャット・音声すべてに保存後すぐ反映 |
| **`読み辞書を開く`**（`config/reading.txt`） | 音声の読み方（フリガナ）だけ変更（書式: `表記=よみがな`、例: `黄巻紙=きまきがみ`）。VRCチャット表示は元の表記のまま、保存後すぐ反映 |
| **`VRChatチャットボックスに表示`** | 認識テキスト（およびチャット読み上げ文）を VRChat の頭上チャットボックスへ OSC 送信（`UDP 127.0.0.1:9000`） |
| **`話し始めに「入力中（...）」も表示`** | マイクで話し始めた瞬間に VRChat 頭上へ `...` を表示（`/chatbox/typing`）。送信・停止時に自動消去 |

※ 各辞書ファイル（`replace.txt` / `reading.txt`）では、**先頭に `#` が付いている行はメモ扱いで無効**になります。有効にしたい行は先頭の `#` を外して書いてください。
※ VRChat 連携を使う場合は、VRChat 側のラジアルメニュー（デスクトップ版は `R` キー）→ **Options → OSC → Enabled** をオンにしてください。

## 動作目安（実測）

| 構成 | VRAM 目安 | 実測遅延（話し終わり → 発声） |
|---|---|---|
| **GPU 構成**（認識 ONNX CPU ＋ 合成 GPU INT8） | **約 1.4 GB** | **約 570〜790 ms** |
| **全 CPU 構成**（認識 ONNX CPU ＋ 合成 CPU） | **0 MB** | **約 610〜830 ms**（4スレッド時は ~900 ms 前後） |
| **全 CPU 構成（PCVR / VRChat 同時起動時）** | **0 MB** | **約 760〜1,000 ms**（中央値 約 820 ms / Steam Link ＋ VB-Cable） |
| **VOICEVOX 連携**（認識 ONNX CPU ＋ VOICEVOX） | **0 MB**（VOICEVOX CPU時） | **約 800〜1,000 ms**（話者・VOICEVOX側の環境により変動） |
| **チャット読み上げ**（手打ち送信 → 発声） | 構成に準拠 | **約 150〜300 ms** 程度（無音判定・音声認識なし） |

※ 測定環境: Windows 11 / Intel Core i7-13700K / NVIDIA RTX 4070 Ti。上記は既定の無音判定（200〜220 ms・画面スライダーで調整可能）を含めた値で、音声認識処理単体は約 60〜100 ms（無音判定を除く純粋な変換処理は約 0.4〜0.6 秒）です。文の長さや PC の性能によって前後します。
※ CPU 版 VOICEVOX を 16 スレッド以上の CPU で使う場合、VOICEVOX 側の設定で CPU スレッド数を 4〜6 に絞ると遅延が大きく改善することがあります。

## 軽量化・高速化の仕組み

ゲームや PCVR と同時に動かせるよう、音声認識・音声合成のそれぞれで推論最適化と省 VRAM 化を行っています。

### 音声認識（`sherpa-onnx` INT8 / VRAM 0 MB）

- **C++ 製ランタイム（`sherpa-onnx`）＋ INT8 ONNX モデル**: DeNA Parakeet-ja dialogue を PyTorch なしで実行できるよう ONNX 化・INT8 量子化（約 660 MB）し、モデル読込を約 1.5 秒、推論を **約 60〜90 ms** まで高速化
- **VRAM 0 MB での常駐による大幅な省 VRAM 化**: 音声認識が GPU を一切消費しないため、GPU 音声合成を使う構成でも合計 VRAM を **約 2.6 GB → 約 1.4 GB** まで削減
- **CPU軽量・VOICEVOX専用構成の脱 PyTorch**: 音声認識に PyTorch が不要になったことで、`SETUP.bat` の CPU軽量構成（Irodori CPU ＋ VOICEVOX）および VOICEVOX専用構成は PyTorch・Git なしで導入可能

### GPU 音声合成（PyTorch / VRAM 約 1.4 GB）

- **INT8 量子化（W8A16 / `torchao`）**: Irodori-TTS 本体の重みを INT8 化し、音質を保ったまま VRAM 使用量を大幅削減
- **2フェーズ話者キャッシュ ＋ Encoder 枝刈り**: 参照 WAV を登録時に 1 回だけ約 48 KB の潜在テンソル（`.pt`）へ変換して保存し、推論時に不要な DACVAE Encoder を VRAM から解放（約 -210 MB）
- **発話間 Speaker KV-Cache の事前固定化**: 固定話者では参照音声側の Cross-Attention（Key / Value）が毎回同じため、起動時に 1 回だけ計算して GPU に常駐させ、出力差ゼロのまま毎発話の再計算を省略
- **PDD 2/4 ステップ推論 ＋ 蒸留デコーダー（`w384-48k`）**: DeNA 公開の蒸留モデル・デコーダーで推論ステップを短縮

### CPU 音声合成（C++ ワーカー / VRAM 0 MB）

- **C++ 製ランタイム（`irodori-cpu`）の常駐ワーカー化**: Q8_0 量子化 GGUF モデルと話者ファイル（`.voice.gguf`）を起動時に 1 回だけメモリへ読み込み、発話ごとのモデル再読み込みを排除（`patch/windows-worker-main.cpp`）
- **JSON Lines によるストリーミング通信**: 合成できた音声チャンクから順次 Python 側へ返して再生することで、CPU 推論でも初音 250〜400 ms 台を実現（`tts_cpu.py`）
- **スレッド数制御**: ゲームや PCVR と CPU を奪い合わないよう、音声認識・音声合成それぞれ 4 / 6 / 8 スレッドを選択可能

### 音声入出力の安定化

- **WASAPI ネイティブ周期のコールバック入出力**: 出力をコールバック＋ステレオ 2ch 化し、Tkinter のメインスレッドでストリームを管理することで、Windows 環境特有の音割れ・COM 競合を回避

## フォルダ構成

```
src/irodori_opt/
  gui_app.py        GUI本体
  audio_pipeline.py デバイス管理・ピッチ/話速加工・再生バッファ・VAD
  speaker_store.py  話者プロファイル・画像・並び順管理
  asr_opt.py        音声認識（Parakeet / sherpa-onnx CPU INT8）
  tts_generic.py    音声合成（汎用・GPU）
  tts_personal.py   音声合成（固定話者・軽量化）
  tts_cpu.py        音声合成（CPU・外部プログラム+GGUF、VRAM 0）
  integrations.py   外部連携・補助（VRChat OSC / 置き換え・読み辞書 / VOICEVOX）
tests/              コアロジック単体テスト
scripts/            セットアップ・取得・起動前チェック
speakers/          話者プロファイル
speaker_images/    話者タイル画像
voices/            CPU用声ファイル
models/            モデル（初回取得）
bin/               CPU用プログラム（配布バイナリ）
config/            設定・置き換え辞書・読み辞書・追加した話し方
```

## セットアップの詳細（開発者向け）

`SETUP.bat` が実行する `scripts/setup.py` は、次のことを行います。

1. `.venv-gui`（単一の仮想環境）を作成し、GUI・音声認識（`sherpa-onnx`）・
   音声合成の依存を導入する（フル構成は PyTorch <2.15 + transformers 5.27.1、
   `--cpu-only` / `--voicevox-only` は PyTorch・Git 不要の軽量導入）
2. フル構成時は `third_party/Irodori-TTS` を取得する
3. フル構成・CPU軽量構成時は CPU用モデルGGUF（約1.76GB）を `models/` へ取得し、
   サイズとSHA-256を検証する
4. フル構成・CPU軽量構成時は CPU用プログラムを `bin/` へ取得する
5. 音声認識用 ONNX INT8 モデル（約660MB）を事前取得し、導入モードを記録して
   `scripts/doctor.py` で自己診断を実行する

手動で実行する場合:

```bat
git clone <このリポジトリ> irodori-realtime-voice-changer
cd irodori-realtime-voice-changer
py -3.12 scripts\setup.py --torch-index-url https://download.pytorch.org/whl/cu126
# CPU軽量構成（PyTorch・Git不要）の場合:
# py -3 scripts\setup.py --cpu-only
# VOICEVOX専用（PyTorch・Git不要）の場合:
# py -3 scripts\setup.py --voicevox-only
.venv-gui\Scripts\python.exe scripts\doctor.py
# コアロジックの単体テスト実行（開発者向け）
.venv-gui\Scripts\python.exe -m unittest discover -s tests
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
`IRODORI_VC_VOICES_DIR` / `IRODORI_VC_OUTPUTS_DIR` / `IRODORI_VC_ASR_MODEL_DIR` で指定できます。

## ライセンス・注意

コードはMIT License（LICENSE参照）。モデル重み・話者プロファイルは
同梱しません。利用モデル・ランタイムの出典とライセンスは
NOTICE.md を参照してください（CC BY 4.0の出典表記を含む）。
本人の同意なく特定人物の声を複製・なりすましに使わないでください。

## 動作確認

- Windows 11 / Python 3.12 クリーン環境（デスクトップ・ノートPC）にて、セットアップからGUI起動・GPU合成・CPU合成・VOICEVOX連携、および PCVR（VRChat / Steam Link / VB-Cable）同時起動まで動作確認済み。
