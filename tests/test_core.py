## コアロジック単体テスト（GUI不要・標準unittestのみ）
from __future__ import annotations

import socket
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from irodori_opt.asr_opt import _ensure_16k
from irodori_opt.audio_pipeline import (
    AudioPlaybackBuffer,
    VadSegmenter,
    apply_pitch_speed,
)
from irodori_opt.integrations import (
    ReplaceDictionary,
    build_vrc_chatbox_packet,
    build_vrc_typing_packet,
    send_vrc_chatbox,
    send_vrc_typing,
)
from irodori_opt.speaker_store import SpeakerStore


class TestAudioPipeline(unittest.TestCase):
    def test_apply_pitch_speed_fast_path_and_gain(self):
        x = np.linspace(-0.5, 0.5, 4800, dtype=np.float32)
        y = apply_pitch_speed(x, 0.0, 1.0, 48000, gain_db=0.0)
        np.testing.assert_allclose(y, x, atol=1e-6)
        y_loud = apply_pitch_speed(x, 0.0, 1.0, 48000, gain_db=6.0)
        self.assertGreater(float(np.max(np.abs(y_loud))), float(np.max(np.abs(x))))
        self.assertLessEqual(float(np.max(np.abs(y_loud))), 1.0)

    def test_apply_pitch_speed_stretch(self):
        x = (0.2 * np.sin(np.linspace(0, 80, 9600))).astype(np.float32)
        y = apply_pitch_speed(x, 0.0, 1.2, 48000)
        self.assertEqual(y.dtype, np.float32)
        self.assertAlmostEqual(len(y), int(round(9600 / 1.2)), delta=4)

    def test_playback_buffer_stereo_and_zero_pad(self):
        buf = AudioPlaybackBuffer(channels=2)
        buf.push(np.array([0.25, 0.5], dtype=np.float32))
        buf.push(np.array([0.75], dtype=np.float32))
        out = np.empty((5, 2), dtype=np.float32)
        buf.fill(out, 5)
        expected = np.array([0.25, 0.5, 0.75, 0.0, 0.0], dtype=np.float32)
        np.testing.assert_allclose(out[:, 0], expected)
        np.testing.assert_allclose(out[:, 1], expected)

    def test_vad_segmenter_emits_utterance_and_discards_short_noise(self):
        emitted: list[tuple[np.ndarray, float]] = []
        starts = [0]
        discards = [0]
        vad = VadSegmenter(
            16000, 2,
            on_utterance=lambda arr, t: emitted.append((arr, t)),
            on_speech_start=lambda: starts.__setitem__(0, starts[0] + 1),
            on_speech_discard=lambda: discards.__setitem__(0, discards[0] + 1),
            frame_ms=20, pre_roll_frames=2, min_speech_ms=60, max_speech_ms=1000,
        )
        frame = 320
        silence = np.zeros((frame, 2), dtype=np.float32)
        voice = np.full((frame, 2), 0.1, dtype=np.float32)

        # Short noise (1 frame < 3 min_frames) should be discarded
        vad.feed(voice, thresh=0.01, silence_ms=40, now=1.0)
        vad.feed(silence, thresh=0.01, silence_ms=40, now=1.02)
        vad.feed(silence, thresh=0.01, silence_ms=40, now=1.04)
        self.assertEqual(len(emitted), 0)
        self.assertEqual(discards[0], 1)

        # Real speech (4 frames >= 3 min_frames) should emit with pre-roll
        for i in range(4):
            vad.feed(voice, thresh=0.01, silence_ms=40, now=2.0 + i * 0.02)
        vad.feed(silence, thresh=0.01, silence_ms=40, now=2.10)
        vad.feed(silence, thresh=0.01, silence_ms=40, now=2.12)
        self.assertEqual(len(emitted), 1)
        self.assertEqual(starts[0], 2)
        self.assertGreaterEqual(len(emitted[0][0]), frame * 6)


class TestSpeakerStore(unittest.TestCase):
    def test_list_rename_move_delete_and_tmp_exclusion(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            spk_dir, v_dir, img_dir = base / "speakers", base / "voices", base / "images"
            spk_dir.mkdir()
            v_dir.mkdir()
            (spk_dir / "alice.pt").write_bytes(b"a")
            (v_dir / "bob.voice.gguf").write_bytes(b"b")
            (v_dir / "tmp-voice-1234.voice.gguf").write_bytes(b"tmp")

            store = SpeakerStore(spk_dir, v_dir, img_dir)
            self.assertEqual(store.list_names(), ["alice", "bob"])

            moved = store.move("bob", -1)
            self.assertEqual(moved, ["bob", "alice"])
            self.assertEqual(store.list_names(), ["bob", "alice"])

            renamed = store.rename("alice", "carol")
            self.assertEqual(renamed, "carol")
            self.assertEqual(store.list_names(), ["bob", "carol"])
            with self.assertRaises(ValueError):
                store.rename("carol", "bob")

            store.delete("bob")
            self.assertEqual(store.list_names(), ["carol"])


class TestAsrPreprocess(unittest.TestCase):
    def test_ensure_16k_stereo_resample_and_normalize_padding(self):
        # 48kHz stereo 0.5s sine wave -> 16kHz mono (8000 samples) + 2*2400 pad = 12800
        t = np.arange(24000, dtype=np.float32) / 48000.0
        mono = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        stereo = np.stack([mono, mono], axis=1)
        out = _ensure_16k(stereo, 48000, normalize=True)
        self.assertEqual(out.ndim, 1)
        self.assertEqual(out.dtype, np.float32)
        self.assertAlmostEqual(len(out), 8000 + 4800, delta=16)
        self.assertGreater(float(np.max(np.abs(out))), 0.2)
        np.testing.assert_allclose(out[:2400], 0.0)
        np.testing.assert_allclose(out[-2400:], 0.0)
        self.assertEqual(len(_ensure_16k(np.zeros(0, dtype=np.float32), 16000, normalize=True)), 0)


class TestIntegrations(unittest.TestCase):
    def test_osc_packets_and_udp_send(self):
        pkt = build_vrc_chatbox_packet("テスト")
        self.assertEqual(len(pkt) % 4, 0)
        self.assertEqual(build_vrc_typing_packet(True), b"/chatbox/typing\x00,T\x00\x00")
        self.assertEqual(build_vrc_typing_packet(False), b"/chatbox/typing\x00,F\x00\x00")

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as srv:
            srv.bind(("127.0.0.1", 0))
            port = srv.getsockname()[1]
            srv.settimeout(1.0)
            self.assertTrue(send_vrc_chatbox("こんにちは", port=port))
            got, _ = srv.recvfrom(4096)
            self.assertEqual(got, build_vrc_chatbox_packet("こんにちは"))
            send_vrc_typing(True, port=port)
            got2, _ = srv.recvfrom(4096)
            self.assertEqual(got2, build_vrc_typing_packet(True))

    def test_replace_dictionary_priority_and_comments(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "replace.txt"
            p.write_text("# テスト=無視\n金巻紙=黄巻紙\n金巻紙さん=>きまきがみさん\n", encoding="utf-8")
            rd = ReplaceDictionary(p)
            self.assertEqual(rd.reload(), 2)
            self.assertEqual(rd.apply("金巻紙さんと金巻紙とテスト"), "きまきがみさんと黄巻紙とテスト")


if __name__ == "__main__":
    unittest.main()
