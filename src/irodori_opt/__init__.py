## パッケージ構成
"""Irodori Realtime Voice Changer (CPU Offload) | 配信用・VRChat用。

- gui_app: ボイスチェンジャーの画面。音声認識と音声合成をCPU/GPU/VOICEVOXで切り替える。
- audio_pipeline: デバイス管理・ピッチ/話速加工・再生バッファ・VAD発話検出。
- speaker_store: 話者プロファイル（.pt / .voice.gguf / 画像 / order.txt）のファイル管理。
- asr_opt: 音声認識（DeNA Parakeet-ja dialogue、sherpa-onnx CPU INT8）。
- tts_generic: GPU音声合成（参照WAVごとに話者変更可）。
- tts_personal: GPU音声合成（登録済み固定話者向け軽量化）。
- tts_cpu: CPU音声合成（外部プログラムとGGUFモデル、VRAM 0）。
- integrations: VRChat OSC送信・置き換え/読み辞書・VOICEVOX HTTP連携。
"""

__all__ = [
    "gui_app",
    "audio_pipeline",
    "speaker_store",
    "asr_opt",
    "tts_generic",
    "tts_personal",
    "tts_cpu",
    "integrations",
]
