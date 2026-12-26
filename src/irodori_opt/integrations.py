## 外部連携・補助機能（OSC / 置き換え辞書 / VOICEVOX）
"""追加ライブラリ不要（Python標準ライブラリのみ）の軽量連携モジュール。

1. VRChat OSC Chatbox 送信 (UDP 127.0.0.1:9000 /chatbox/input)
2. 置き換え辞書 (config/replace.txt: 誤認識=正しい語)
3. VOICEVOX HTTP API 連携 (http://127.0.0.1:50021)
"""

from __future__ import annotations

import io
import json
import socket
import urllib.parse
import urllib.request
import wave
from pathlib import Path

import numpy as np


## 1. VRChat OSC Chatbox
_OSC_SOCK: socket.socket | None = None


def _get_osc_socket() -> socket.socket:
    """送信専用のUDPソケットを再利用する（音声コールバックでの毎回生成を避ける）。"""
    global _OSC_SOCK
    if _OSC_SOCK is None or _OSC_SOCK.fileno() == -1:
        _OSC_SOCK = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return _OSC_SOCK


def _osc_str(s: str) -> bytes:
    raw = s.encode("utf-8") + b"\x00"
    pad = (4 - (len(raw) % 4)) % 4
    return raw + (b"\x00" * pad)


def build_vrc_chatbox_packet(
    text: str,
    *,
    send_immediately: bool = True,
    play_sfx: bool = False,
) -> bytes:
    """VRChat /chatbox/input 用の OSC 1.0 パケットを組み立てる。"""
    clipped = (text or "").strip()[:144]
    tags = ",s" + ("T" if send_immediately else "F") + ("T" if play_sfx else "F")
    return _osc_str("/chatbox/input") + _osc_str(tags) + _osc_str(clipped)


def send_vrc_chatbox(
    text: str,
    *,
    host: str = "127.0.0.1",
    port: int = 9000,
    send_immediately: bool = True,
    play_sfx: bool = False,
) -> bool:
    """VRChat のチャットボックスへテキストを OSC (UDP) 送信する。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    pkt = build_vrc_chatbox_packet(
        cleaned, send_immediately=send_immediately, play_sfx=play_sfx
    )
    _get_osc_socket().sendto(pkt, (host, port))
    return True


def build_vrc_typing_packet(typing: bool) -> bytes:
    """VRChat /chatbox/typing 用の OSC 1.0 パケットを組み立てる。"""
    return _osc_str("/chatbox/typing") + _osc_str(",T" if typing else ",F")


def send_vrc_typing(
    typing: bool,
    *,
    host: str = "127.0.0.1",
    port: int = 9000,
) -> None:
    """VRChat の頭上「入力中（...）」表示を切り替える。"""
    pkt = build_vrc_typing_packet(typing)
    _get_osc_socket().sendto(pkt, (host, port))


## 2. 置き換え辞書・読み（フリガナ）辞書
DEFAULT_REPLACE_TEMPLATE = (
    "# ★注意: 先頭に「#」が付いている行はメモ扱いで無効になります。\n"
    "#        実際に有効にしたい行は、先頭の「#」を消して書いてください。\n"
    "# 役割: 音声認識の誤変換を修正します（ログ・VRChatチャット表示・読み上げすべてに反映）\n"
    "# 書式: 変換前=変換後  （=> や → や タブ区切りでも可）\n"
    "# 例（使うときは先頭の # を消す）:\n"
    "# 金巻紙=黄巻紙\n"
)

DEFAULT_READING_TEMPLATE = (
    "# ★注意: 先頭に「#」が付いている行はメモ扱いで無効になります。\n"
    "#        実際に有効にしたい行は、先頭の「#」を消して書いてください。\n"
    "# 役割: 読み上げ音声の「フリガナ（読み方）」だけを変えます（VRChatチャット表示は元の表記のまま）\n"
    "# 書式: 表記=よみがな  （=> や → や タブ区切りでも可）\n"
    "# 例（使うときは先頭の # を消す）:\n"
    "# 黄巻紙=きまきがみ\n"
    "# VRChat=ぶいあーるちゃっと\n"
)


def parse_replace_rules(text: str) -> list[tuple[str, str]]:
    """テキストから (変換前, 変換後) の一覧を作る（長い語を優先）。"""
    rules: list[tuple[str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for sep in ("=>", "→", "=", "\t"):
            if sep in line:
                src, dst = line.split(sep, 1)
                src, dst = src.strip(), dst.strip()
                if src:
                    rules.append((src, dst))
                break
    # 長い語から順に置換する（部分一致の衝突を防ぐ）
    rules.sort(key=lambda pair: len(pair[0]), reverse=True)
    return rules


class ReplaceDictionary:
    """ファイルの更新時刻を見て自動再読み込みする置き換え辞書。"""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._mtime: float = -1.0
        self._rules: list[tuple[str, str]] = []

    def reload(self) -> int:
        if not self.path.is_file():
            self._mtime = -1.0
            self._rules = []
            return 0
        mtime = self.path.stat().st_mtime
        if mtime != self._mtime:
            self._rules = parse_replace_rules(self.path.read_text(encoding="utf-8"))
            self._mtime = mtime
        return len(self._rules)

    def apply(self, text: str) -> str:
        self.reload()
        out = text
        for src, dst in self._rules:
            if src in out:
                out = out.replace(src, dst)
        return out


## 3. VOICEVOX HTTP API 連携
class VoicevoxClient:
    """ローカルで起動している VOICEVOX Engine (localhost:50021) と通信する。"""

    def __init__(self, base_url: str = "http://127.0.0.1:50021", timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def list_speakers(self) -> list[tuple[str, int]]:
        """話者・スタイル一覧を [(表示名, speaker_id), ...] で返す。"""
        url = f"{self.base_url}/speakers"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            raise RuntimeError(
                f"VOICEVOX に接続できません ({self.base_url})。"
                f"VOICEVOX を起動してから再試行してください: {e}"
            ) from e
        items: list[tuple[str, int]] = []
        for spk in data:
            name = spk.get("name", "不明")
            for st in spk.get("styles", []):
                st_name = st.get("name", "")
                st_id = int(st.get("id", 0))
                label = f"{name}（{st_name}）" if st_name else name
                items.append((label, st_id))
        return items

    def synthesize_48k(self, text: str, speaker_id: int) -> np.ndarray:
        """VOICEVOX で音声合成し、48kHz float32 モノラル配列を返す。"""
        synth_timeout = max(self.timeout, 30.0)
        q_params = urllib.parse.urlencode({"text": text, "speaker": int(speaker_id)})
        q_req = urllib.request.Request(
            f"{self.base_url}/audio_query?{q_params}", data=b"", method="POST"
        )
        try:
            with urllib.request.urlopen(q_req, timeout=synth_timeout) as resp:
                query_bytes = resp.read()
        except Exception as e:
            raise RuntimeError(f"VOICEVOX audio_query 失敗: {e}") from e

        s_params = urllib.parse.urlencode({"speaker": int(speaker_id)})
        s_req = urllib.request.Request(
            f"{self.base_url}/synthesis?{s_params}",
            data=query_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(s_req, timeout=synth_timeout) as resp:
                wav_bytes = resp.read()
        except Exception as e:
            raise RuntimeError(f"VOICEVOX synthesis 失敗: {e}") from e

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())

        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if sr != 48000 and len(arr):
            import soxr

            arr = soxr.resample(arr, sr, 48000, quality="HQ").astype(np.float32)
        return np.clip(arr, -1.0, 1.0).astype(np.float32)
