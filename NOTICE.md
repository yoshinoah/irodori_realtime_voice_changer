# NOTICE / 出典・ライセンス表記

本リポジトリのコードは MIT License（LICENSE参照）です。
モデル重み・話者プロファイル・配布バイナリは同梱せず、
セットアップ時に各配布元から取得します。各成果物のライセンスは
配布元の表記に従ってください。以下は2026-12-19確認時点の情報です。

## 音声合成

- Irodori-TTS（Aratako）: MIT License。
  https://github.com/Aratako/Irodori-TTS /
  https://huggingface.co/Aratako/Irodori-TTS-v5-Small
  本リポジトリは `third_party/Irodori-TTS` として取得して利用します
  （同梱しません）。
- DeNA Irodori-TTS-v5-Small-PDD-2step / PDD-4step（蒸留モデル）: MIT License。
  https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step
  `tts_generic.py` のPDDスケジュール・蒸留デコーダー定義は
  DeNAのMITライセンス参照コードを基にしています。
- Semantic-DACVAE-Japanese-32dim（Aratako）および
  Distilled-Decoder（DeNA）: 配布元の表記に従ってください。
  https://huggingface.co/dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder
- CPU用モデルGGUF（sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF）:
  モデルカードに LICENSE-MIT（モデル・コーデック・蒸留デコーダー）と
  LICENSE-APACHE（Apache-2.0部分）の同梱が記載されています。
  https://huggingface.co/sakasegawa/Irodori-TTS-v5-Small-PDD-4step-GGUF

## 音声認識

- dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue: CC BY 4.0
  （NVIDIA nvidia/parakeet-tdt_ctc-0.6b-ja の追加学習版）。
  利用・再配布時は出典表記が必要です。
  https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue
- ktat/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-dialogue-int8: CC BY 4.0
  （上記 DeNA モデルの sherpa-onnx 向け ONNX/INT8 変換版）。
  https://huggingface.co/ktat/sherpa-onnx-nemo-parakeet-tdt_ctc-0.6b-ja-dialogue-int8
- k2-fsa/sherpa-onnx: Apache License 2.0。
  https://github.com/k2-fsa/sherpa-onnx

## CPUランタイム

- nyosegawa/irodori-cpu: Apache License 2.0。
  https://github.com/nyosegawa/irodori-cpu
- zapabob/irodori-CPU-windows（Windows移植）: Apache License 2.0
  （2026-12-20確認）。バイナリ再配布可。再配布時はライセンス文と
  著作権表示・NOTICEを保持してください。
  https://github.com/zapabob/irodori-CPU-windows
- nyosegawa/speech.cpp（モデルGGUF形式の互換元）: MIT License
  （2026-12-20確認）。再配布可。再配布時は著作権表示と
  ライセンス文を保持してください。
  https://github.com/nyosegawa/speech.cpp

## 注意

- 本人の同意なく特定人物の声を複製・なりすましに使わないでください。
