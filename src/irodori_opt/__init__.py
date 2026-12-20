## パッケージ構成
"""Irodori Realtime Voice Changer (CPU Offload) | 配信用・VRChat用。

- gui_app: ボイスチェンジャーの画面。音声認識と音声合成をCPU/GPUで切り替える。
- asr_opt: 音声認識。CPU/GPU対応。
- tts_generic: GPU音声合成。参照WAVごとに話者を変えられる。
- tts_personal: GPU音声合成。登録した話者を使う。
- tts_cpu: CPU音声合成。外部プログラムとGGUFモデルを使う。
"""

__all__ = ["gui_app", "asr_opt", "tts_generic", "tts_personal", "tts_cpu"]
