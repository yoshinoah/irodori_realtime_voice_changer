## ボイスチェンジャー画面
"""リアルタイムボイスチェンジャー。

音声認識と音声合成は別々のプルダウンで選択する（CPU 4/6/8スレッド / GPU）。
プリセットは一括設定の近道。
"""

from __future__ import annotations

import gc
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, simpledialog, ttk

import numpy as np
import sounddevice as sd

from irodori_opt.tts_cpu import VOICES_DIR, CpuTtsWorker, create_voice_file

## 配置場所
APP_DIR = Path(__file__).resolve().parents[2]      # リポジトリルート
ROOT = Path(os.environ.get("IRODORI_VC_ROOT", APP_DIR))


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


# CPU音声合成の配置場所は irodori_opt.tts_cpu 側で解決する。
SPEAKERS_DIR = _env_path("IRODORI_VC_SPEAKERS_DIR", ROOT / "speakers")
SPEAKER_IMAGES_DIR = _env_path("IRODORI_VC_SPEAKER_IMAGES_DIR",
                               ROOT / "speaker_images")

## 選択肢
ASR_OPTIONS = [
    ("CPU 4スレッド", ("cpu", 4)),
    ("CPU 6スレッド", ("cpu", 6)),
    ("CPU 8スレッド", ("cpu", 8)),
    ("GPU", ("gpu", 0)),
]
TTS_OPTIONS = [
    ("CPU 4スレッド", ("cpu", 4)),
    ("CPU 6スレッド", ("cpu", 6)),
    ("CPU 8スレッド", ("cpu", 8)),
    ("GPU", ("gpu", 0)),
]

PRESETS = {
    "light4":   {"label": "軽量 4", "note": "PCVR向け / VRAM 0", "asr": ("cpu", 4), "tts": ("cpu", 4)},
    "standard6": {"label": "標準 6", "note": "通常の会話",       "asr": ("cpu", 6), "tts": ("cpu", 6)},
    "fast8":    {"label": "高速 8", "note": "CPUに余裕があるとき", "asr": ("cpu", 8), "tts": ("cpu", 8)},
    "gpu":      {"label": "GPU",    "note": "最速 / VRAM約2.6GB", "asr": ("gpu", 0), "tts": ("gpu", 0)},
}

STYLE_PRESETS = [
    ("標準", ""),
    ("明るく元気", "明るく親しみやすい、快活な話し方。弾むようなリズムで抑揚を豊かに使う。"),
    ("落ち着いた", "落ち着いた、淡々とした話し方。中程度の速度と音量を保ち、明瞭に、一定のリズムで語る。"),
    ("やさしく", "やわらかく穏やかな話し方。ゆっくりめの速度で、温かみのある抑揚をつける。"),
    ("元気いっぱい", "元気いっぱいで勢いのある話し方。速めの速度で、抑揚を大きく、声を張る。"),
    ("ささやき", "静かなささやき声。ゆっくりと、息づかいを感じさせる小さな声で語る。"),
    ("早口", "早口でテンポよく話す。明瞭さを保ちながら速い速度で語る。"),
    ("ゆっくり", "ゆっくりと丁寧に話す。間を取りながら、落ち着いた速度で語る。"),
]

## 配色
# 元のGUIの配色・形をそのまま使う。
BG = "#181a20"
SURFACE = "#0f1116"
INK = "#e6e8ef"
MUTED = "#90a4ae"
ACCENT = "#8ab4f8"
LINE = "#333947"
TROUGH = "#2b2f3a"
DARK_TEXT = "#d8dee9"
OK = "#00e676"
WARN = "#ffd54f"
ERR = "#ef5350"
FONT = "Meiryo UI"
MONO = "Consolas"


def _clean(text: str) -> str:
    return re.sub(r"[。、.,!?！？\s・…ー\-]+", "", text or "")


## 文節分割
def split_clauses(text: str, by_sentence: bool = False) -> list[str]:
    """文節単位に分割して、合成できた分から順に再生する。"""
    if not by_sentence:
        parts = re.split(r"(?<=[。、！？!?])", text)
        return [p for p in (s.strip() for s in parts) if _clean(p)]
    parts = re.split(r"(?<=[。！？!?])", text)
    out = []
    for part in (s.strip() for s in parts):
        if not _clean(part):
            continue
        if len(part) > 40:
            out.extend(q for q in (s.strip() for s in re.split(r"(?<=、)", part)) if _clean(q))
        else:
            out.append(part)
    return out


## 音程を保った伸縮
def _wsola_stretch(x: np.ndarray, speed: float) -> np.ndarray:
    """WSOLAで長さだけ変える。speed>1で短く、<1で長くする。"""
    x = np.asarray(x, dtype=np.float64)
    target = int(round(len(x) / speed))
    if abs(speed - 1.0) < 1e-6 or target <= 0:
        return x.astype(np.float32)
    if len(x) < 2048:
        # 短すぎる断片は線形補間で長さだけ合わせる
        pos = np.linspace(0, len(x) - 1, target)
        return np.interp(pos, np.arange(len(x)), x).astype(np.float32)
    win, hop, tol = 1024, 256, 160
    window = np.hanning(win)
    out = np.zeros(target + win)
    norm = np.zeros(target + win)
    out[:win] += x[:win] * window
    norm[:win] += window
    out_pos = hop
    ana_pos = hop * speed
    overlap = min(win - hop, 384)
    from numpy.lib.stride_tricks import sliding_window_view
    while out_pos + win < len(out) and ana_pos + win < len(x):
        expected = int(round(ana_pos))
        ref = out[out_pos:out_pos + overlap].copy()
        n = norm[out_pos:out_pos + overlap]
        ref = np.where(n > 1e-3, ref / np.maximum(n, 1e-3), 0.0)
        lo = max(0, expected - tol)
        hi = min(len(x) - win, expected + tol)
        if hi <= lo:
            break
        cand = sliding_window_view(x[lo:hi + overlap], overlap)
        ref_e = np.sqrt(np.sum(ref * ref)) + 1e-9
        cand_e = np.sqrt(np.sum(cand * cand, axis=1)) + 1e-9
        best = lo + int(np.argmax((cand @ ref) / (cand_e * ref_e)))
        out[out_pos:out_pos + win] += x[best:best + win] * window
        norm[out_pos:out_pos + win] += window
        out_pos += hop
        ana_pos += hop * speed
    out, norm = out[:target], norm[:target]
    out = np.where(norm > 1e-3, out / np.maximum(norm, 1e-3), out)
    return out.astype(np.float32)


## 声の高さと話す速さ
def _apply_pitch_speed(a48: np.ndarray, pitch_semi: float,
                       speed: float, out_sr: int) -> np.ndarray:
    """高さはリサンプル+伸縮で長さを戻し、速さは伸縮だけで変える。

    以前は高さと速さを1つの倍率に掛けてリサンプルしていたため、
    速くすると声まで高くなっていた。
    """
    import soxr
    ratio = 2 ** (pitch_semi / 12)
    if abs(ratio - 1.0) > 1e-6:
        y = soxr.resample(a48, int(48000 * ratio), 48000,
                          quality="HQ").astype(np.float32)
    else:
        y = a48
    y = _wsola_stretch(y, speed / ratio)
    if out_sr != 48000:
        y = soxr.resample(y, 48000, out_sr, quality="HQ").astype(np.float32)
    return y


## 画面本体
class VoiceChangerV2:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Irodori Realtime Voice Changer (CPU Offload) | 配信用・VRChat用")
        root.geometry("675x680")
        root.resizable(False, False)
        root.configure(bg=BG)

        self.asr = None
        self.asr_key: tuple | None = None
        self.tts_cpu: CpuTtsWorker | None = None
        self.tts_gpu = None
        self.tts_key: tuple | None = None
        self.running = False
        self.loading = False
        self.stop_event = threading.Event()
        self.utt_queue: queue.Queue = queue.Queue()
        self.play_queue: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()
        self.in_stream = None
        self.current_rms = 0.0
        self.is_speaking = False
        self._thresh = 0.010
        self._silence_ms = 220

        self.inputs, self.outputs = self._devices()
        self._build_ui()
        self._load_settings()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._torch = None
        threading.Thread(target=self._import_torch, daemon=True).start()
        self._poll_ui()
        self._poll_gpu()

    ## デバイス一覧
    @staticmethod
    def _devices():
        devs, apis = sd.query_devices(), sd.query_hostapis()
        ins, outs = [], []
        for i, d in enumerate(devs):
            label = f"[{i}] {d['name']} ({apis[d['hostapi']]['name']})"
            if d["max_input_channels"] > 0:
                ins.append((i, label))
            if d["max_output_channels"] > 0:
                outs.append((i, label))
        return ins, outs

    ## 画面組み立て
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background=BG)
        style.configure("TLabelframe", background=BG, foreground=INK)
        style.configure("TLabelframe.Label", background=BG, foreground=ACCENT,
                        font=(FONT, 9, "bold"))
        style.configure("TLabel", background=BG, foreground=INK, font=(FONT, 9))
        style.configure("TRadiobutton", background=BG, foreground=INK, font=(FONT, 9))
        style.map("TRadiobutton", background=[("active", BG)])
        # プルダウンは元のGUIと同じく色を指定せず、テーマ既定の白っぽい見た目にする。

        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=SURFACE, foreground=INK,
                        font=(FONT, 9, "bold"), padding=(14, 5))
        style.map("TNotebook.Tab", background=[("selected", BG)],
                  foreground=[("selected", ACCENT)],
                  expand=[("selected", [0, 0, 0, 0])])
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True)
        main = ttk.Frame(notebook, padding=10)
        settings = ttk.Frame(notebook, padding=10)
        notebook.add(main, text="メイン")
        notebook.add(settings, text="オーディオ")

        ## GPU/VRAM表示
        self.gpu_frame = ttk.LabelFrame(main, text="GPU / VRAMモニター", padding=6)
        gpu_frame = self.gpu_frame
        gpu_frame.pack(fill=tk.X, pady=(0, 6))
        self.gpu_lbl = ttk.Label(gpu_frame, text="GPU VRAM: 測定中...",
                                 font=(MONO, 10, "bold"), foreground="#4fc3f7")
        self.gpu_lbl.pack(anchor=tk.W)

        ## 話者プロフィール
        spk_title = ttk.Frame(main)
        ttk.Label(spk_title,
                  text="1. 話者プロフィール（5〜30秒のWAVを登録）").pack(side=tk.LEFT)
        tk.Button(spk_title, text="←", relief=tk.FLAT, width=6, font=(FONT, 7), pady=0,
                  command=lambda: self._move_speaker(-1)).pack(side=tk.LEFT, padx=(8, 2))
        tk.Button(spk_title, text="→", relief=tk.FLAT, width=6, font=(FONT, 7), pady=0,
                  command=lambda: self._move_speaker(1)).pack(side=tk.LEFT)
        spk_frame = ttk.LabelFrame(main, labelwidget=spk_title, padding=6)
        spk_frame.pack(fill=tk.X, pady=(0, 6))
        self.spk_var = tk.StringVar()
        self._spk_tile_imgs = []
        tile_wrap = ttk.Frame(spk_frame)
        tile_wrap.pack(fill=tk.X, pady=(0, 6))
        self.spk_canvas = tk.Canvas(tile_wrap, height=176, bg=BG,
                                    highlightthickness=0)
        self.spk_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tile_scroll = ttk.Scrollbar(tile_wrap, orient=tk.VERTICAL,
                                    command=self.spk_canvas.yview)
        tile_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.spk_canvas.config(yscrollcommand=tile_scroll.set)
        self.spk_tiles = ttk.Frame(self.spk_canvas)
        self.spk_canvas.create_window((0, 0), window=self.spk_tiles, anchor=tk.NW)
        self.spk_tiles.bind("<Configure>", lambda _e: self.spk_canvas.config(
            scrollregion=self.spk_canvas.bbox("all")))
        btn_row = ttk.Frame(spk_frame)
        btn_row.pack(fill=tk.X)
        self.reg_btn = tk.Button(
            btn_row, text="+ WAVを登録", bg="#00695c", fg="white",
            font=(FONT, 9, "bold"), relief=tk.FLAT, padx=12, pady=4,
            command=self._on_register_wav)
        self.reg_btn.pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="画像を選択", relief=tk.FLAT, padx=10, pady=4,
                  command=self._on_select_speaker_image).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="名前を変更", relief=tk.FLAT, padx=10, pady=4,
                  command=self._on_rename_speaker).pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_row, text="削除", relief=tk.FLAT, padx=10, pady=4,
                  command=self._on_delete_speaker).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(btn_row, text="きれいな5〜30秒のモノラル/ステレオWAV推奨",
                  foreground=MUTED).pack(side=tk.LEFT)
        self._refresh_speakers()

        ## プリセットとデバイス
        dev_frame = ttk.LabelFrame(settings, text="プリセットとオーディオデバイス", padding=6)
        dev_frame.pack(fill=tk.X, pady=(0, 6))
        # プルダウン列だけ伸縮させる。
        dev_frame.columnconfigure(1, weight=1)
        dev_frame.columnconfigure(2, weight=0)

        ttk.Label(dev_frame, text="プリセット:").grid(row=0, column=0, sticky=tk.W,
                                                  padx=(0, 6), pady=2)
        self.preset_combo = ttk.Combobox(
            dev_frame,
            values=[p["label"] + "（" + p["note"] + "）" for p in PRESETS.values()],
            state="readonly", width=20)
        self.preset_combo.grid(row=0, column=1, sticky=tk.EW, pady=2)
        self.preset_combo.current(1)
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_combo)
        self.summary_lbl = ttk.Label(dev_frame, text="", foreground=MUTED)
        self.summary_lbl.grid(row=0, column=2, sticky=tk.W, padx=(40, 0))

        ttk.Label(dev_frame, text="音声認識:").grid(row=1, column=0, sticky=tk.W,
                                               padx=(0, 6), pady=2)
        self.asr_combo = ttk.Combobox(dev_frame, values=[l for l, _ in ASR_OPTIONS],
                                      state="readonly", width=11)
        self.asr_combo.grid(row=1, column=1, sticky=tk.EW, pady=2)
        self.asr_combo.current(1)
        self.asr_combo.bind("<<ComboboxSelected>>",
                            lambda e: self._on_engine_combo(self.asr_combo, ASR_OPTIONS))

        # 音声認識プルダウンとの間隔を他の行と同じにする。
        ttk.Label(dev_frame, text="音声合成:").grid(row=2, column=0, sticky=tk.NW,
                                               padx=(0, 6), pady=2)
        self.tts_combo = ttk.Combobox(dev_frame, values=[l for l, _ in TTS_OPTIONS],
                                      state="readonly", width=11)
        self.tts_combo.grid(row=2, column=1, sticky="new", pady=2)
        self.tts_combo.current(1)
        self.tts_combo.bind("<<ComboboxSelected>>",
                            lambda e: self._on_engine_combo(self.tts_combo, TTS_OPTIONS))
        steps_row = ttk.Frame(dev_frame)
        steps_row.grid(row=1, column=2, rowspan=2, sticky=tk.SW,
                       padx=(40, 0), pady=2)
        steps_top = ttk.Frame(steps_row)
        steps_top.pack(anchor=tk.W)
        self.steps_lbl = ttk.Label(steps_top, text="ステップ:", foreground=MUTED)
        self.steps_lbl.pack(side=tk.LEFT)
        self.steps_var = tk.IntVar(value=2)
        self.steps_radios = []
        for v in (2, 4):
            rb = ttk.Radiobutton(steps_top, text=str(v), variable=self.steps_var,
                                 value=v)
            rb.pack(side=tk.LEFT, padx=2)
            self.steps_radios.append(rb)
        ttk.Label(steps_row,
                  text="2は速さ優先、4は音質と読みの正確さ寄り（GPU時のみ・CPUは4固定）",
                  foreground=MUTED).pack(anchor=tk.W)

        def_in, def_out = sd.default.device
        ttk.Label(dev_frame, text="マイク入力:").grid(row=3, column=0, sticky=tk.W,
                                                     padx=(0, 6), pady=2)
        self.in_combo = ttk.Combobox(dev_frame, values=[l for _, l in self.inputs],
                                     state="readonly", width=36)
        self.in_combo.grid(row=3, column=1, columnspan=2, sticky=tk.EW, pady=2)
        self._select_default(self.inputs, self.in_combo, def_in)

        ttk.Label(dev_frame, text="出力:").grid(row=4, column=0, sticky=tk.W,
                                                  padx=(0, 6), pady=2)
        self.out_combo = ttk.Combobox(dev_frame, values=[l for _, l in self.outputs],
                                      state="readonly", width=36)
        self.out_combo.grid(row=4, column=1, columnspan=2, sticky=tk.EW, pady=2)
        self._select_default(self.outputs, self.out_combo, def_out)

        self._update_summary()
        style_frame = ttk.LabelFrame(settings, text="話し方", padding=8)
        style_frame.pack(fill=tk.X, pady=(6, 0))
        self.style_sel = {0}
        self.style_btns = []
        style_wrap = ttk.Frame(style_frame)
        style_wrap.pack(fill=tk.X)
        style_canvas = tk.Canvas(style_wrap, height=200, bg=BG,
                                 highlightthickness=0)
        style_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        style_scroll = ttk.Scrollbar(style_wrap, orient=tk.VERTICAL,
                                     command=style_canvas.yview)
        style_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        style_canvas.config(yscrollcommand=style_scroll.set)
        style_row = ttk.Frame(style_canvas)
        style_canvas.create_window((0, 0), window=style_row, anchor=tk.NW,
                                   width=620)
        style_row.bind("<Configure>", lambda _e: style_canvas.config(
            scrollregion=style_canvas.bbox("all")))
        for c in range(3):
            style_row.columnconfigure(c, weight=1, uniform="style")
        def _select_style(idx):
            if idx == 0:
                self.style_sel = {0}
            else:
                self.style_sel.discard(0)
                if idx in self.style_sel:
                    self.style_sel.discard(idx)
                else:
                    self.style_sel.add(idx)
                if not self.style_sel:
                    self.style_sel = {0}
            for i, btn in enumerate(self.style_btns):
                on = i in self.style_sel
                btn.config(bg="#ffd54f" if on else "#555555",
                           fg="#3d2e00" if on else "white")
        _style_file = ROOT / "config" / "style_presets.json"
        try:
            for item in json.loads(_style_file.read_text(encoding="utf-8")):
                STYLE_PRESETS.append((item["label"], item["text"]))
        except Exception:
            pass
        for idx, (label, _cap) in enumerate(STYLE_PRESETS):
            btn = tk.Button(style_row, text=label, relief=tk.FLAT,
                            font=(FONT, 10, "bold"), padx=6, pady=8,
                            command=lambda i=idx: _select_style(i))
            btn.grid(row=idx // 3, column=idx % 3, sticky=tk.EW, padx=2, pady=2)
            self.style_btns.append(btn)
        _select_style(0)
        ttk.Label(style_frame, text="複数選べます。標準は指定なしの話し方です。",
                  foreground=MUTED).pack(anchor=tk.W, pady=(4, 0))
        custom_row = ttk.Frame(style_frame)
        custom_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(custom_row, text="自由指定:").pack(side=tk.LEFT, padx=(0, 6))
        self.style_custom = tk.Entry(custom_row, font=(FONT, 9))
        self.style_custom.pack(side=tk.LEFT, fill=tk.X, expand=True)
        def _add_style_preset():
            text = self.style_custom.get().strip()
            if not text:
                return
            label = text[:8]
            STYLE_PRESETS.append((label, text))
            try:
                saved = [{"label": l, "text": t} for l, t in STYLE_PRESETS[8:]]
                _style_file.write_text(json.dumps(saved, ensure_ascii=False),
                                       encoding="utf-8")
            except Exception:
                pass
            idx = len(STYLE_PRESETS) - 1
            btn = tk.Button(style_row, text=label, relief=tk.FLAT,
                            font=(FONT, 10, "bold"), padx=6, pady=8,
                            command=lambda i=idx: _select_style(i))
            btn.grid(row=idx // 3, column=idx % 3, sticky=tk.EW, padx=2, pady=2)
            self.style_btns.append(btn)
            _select_style(idx)
        tk.Button(custom_row, text="モード追加", relief=tk.FLAT, padx=10, pady=4,
                  command=_add_style_preset).pack(side=tk.LEFT, padx=(6, 0))

        ## 声質コントロール
        self._pitch_semi = 0.0
        self._speed = 1.0
        self._out_gain_db = 0.0
        voice_frame = ttk.LabelFrame(settings, text="声質コントロール", padding=8)
        voice_frame.pack(fill=tk.X, pady=(6, 0))
        self._voice_sliders = {}
        def _vslider(key, label, lo, hi, res, init, fmt, setter):
            row = ttk.Frame(voice_frame)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=label, width=18).pack(side=tk.LEFT)
            val = ttk.Label(row, text=fmt(init), width=9)
            val.pack(side=tk.RIGHT)
            def _cmd(v):
                val.config(text=fmt(float(v)))
                setter(float(v))
            sc = tk.Scale(row, from_=lo, to=hi, resolution=res,
                          orient=tk.HORIZONTAL, showvalue=False, bg=BG,
                          troughcolor=TROUGH, highlightthickness=0, command=_cmd)
            sc.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
            sc.set(init)
            self._voice_sliders[key] = sc
        _vslider("pitch", "声の高さ:", -6, 6, 0.5, 0.0, lambda v: f"{v:+.1f}半音",
                 lambda v: setattr(self, "_pitch_semi", v))
        _vslider("speed", "話す速さ:", 0.7, 1.4, 0.05, 1.0, lambda v: f"{v:.2f}x",
                 lambda v: setattr(self, "_speed", v))
        _vslider("gain", "音量:", -12, 12, 1, 0.0, lambda v: f"{v:+.0f} dB",
                 lambda v: setattr(self, "_out_gain_db", v))

        ttk.Label(settings,
                  text="DeNA Irodori-TTS / DeNA Parakeet / irodori-cpu 使用（MIT / CC BY 4.0 / Apache-2.0）作者: よしのあ (@yoshinoah_vrc)",
                  foreground=MUTED, font=(FONT, 8)).pack(side=tk.BOTTOM, anchor=tk.W, pady=(10, 0))

        ## マイクレベルと発話検出
        vad_frame = ttk.LabelFrame(main, text="3. マイクレベルと発話検出", padding=6)
        vad_frame.pack(fill=tk.X, pady=(0, 6))
        r_v1 = ttk.Frame(vad_frame)
        r_v1.pack(fill=tk.X)

        self._vad_sliders = {}
        def _slider(key, row, label, lo, hi, res, init, fmt, setter, width=10):
            ttk.Label(row, text=label, width=width).pack(side=tk.LEFT)
            val = ttk.Label(row, text=fmt(init), width=7)
            val.pack(side=tk.LEFT)

            def _cmd(v):
                val.config(text=fmt(float(v)))
                setter(float(v))

            sc = tk.Scale(row, from_=lo, to=hi, resolution=res,
                          orient=tk.HORIZONTAL, showvalue=False, bg=BG,
                          troughcolor=TROUGH, highlightthickness=0, command=_cmd)
            sc.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
            sc.set(init)
            self._vad_sliders[key] = sc

        _slider("thresh", r_v1, "しきい値:", 0.001, 0.050, 0.001, self._thresh,
                lambda v: f"{v:.3f}", self._set_thresh)
        _slider("silence", r_v1, "無音判定:", 140, 500, 20, self._silence_ms,
                lambda v: f"{int(v)}ms", self._set_silence, width=8)
        self.meter = tk.Canvas(vad_frame, height=22, bg=SURFACE,
                               highlightthickness=1, highlightbackground=LINE)
        self.meter.pack(fill=tk.X, expand=True, pady=(4, 2))
        self.vad_lbl = ttk.Label(vad_frame, text="待機中")
        self.vad_lbl.pack(anchor=tk.W)

        ## 開始・停止
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=(0, 6))
        self.start_btn = tk.Button(
            btn_frame, text="開始", bg="#2e7d32", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, padx=16, pady=5,
            command=self._on_start)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = tk.Button(
            btn_frame, text="停止", bg="#c62828", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, padx=14, pady=5,
            state=tk.DISABLED, command=self._on_stop)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.test_btn = tk.Button(
            btn_frame, text="マイクテスト", bg="#1565c0", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, padx=12, pady=5,
            state=tk.DISABLED, command=self._on_test)
        self.test_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.muted = False
        self.mute_btn = tk.Button(
            btn_frame, text="ミュート", bg="#555555", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, padx=12, pady=5,
            command=self._on_mute)
        self.mute_btn.pack(side=tk.LEFT, padx=(0, 8))
        tk.Button(btn_frame, text="固有名詞を登録", bg="#6a4c93", fg="white",
                  font=(FONT, 10, "bold"), relief=tk.FLAT, padx=12, pady=5,
                  command=self._open_hotwords).pack(side=tk.LEFT)
        self.status_box = tk.Frame(btn_frame, bg="#2b2e36", width=190, height=38,
                                   highlightthickness=1,
                                   highlightbackground="#8a8f98")
        self.status_box.pack(side=tk.LEFT, padx=(8, 0))
        self.status_box.pack_propagate(False)
        self.status_lbl = tk.Label(self.status_box, text="● 未開始",
                                   bg="#2b2e36", fg="#9e9e9e",
                                   font=(FONT, 11, "bold"))
        self.status_lbl.pack(expand=True)

        ## ログ
        log_frame = ttk.LabelFrame(main, text="4. リアルタイムログ", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_box = scrolledtext.ScrolledText(
            log_frame, bg=SURFACE, fg=DARK_TEXT, font=(MONO, 9),
            insertbackground="white", height=12, wrap=tk.WORD)
        self.log_box.pack(fill=tk.BOTH, expand=True)

    @staticmethod
    def _select_default(items, combo, default_id):
        if not items:
            return
        for i, (dev_id, _) in enumerate(items):
            if dev_id == default_id:
                combo.current(i)
                return
        combo.current(0)

    ## CUDAが使えるか
    def _cuda_available(self):
        # True=使える / False=使えない / None=まだ判定中（torch読み込み中）
        torch = getattr(self, "_torch", None)
        if torch is None:
            return None
        if torch is False:
            return False
        try:
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    ## GPUが使えないときの案内
    def _warn_no_cuda(self):
        messagebox.showwarning(
            "GPUが使えません",
            "このPCではGPU（CUDA）が使えないため、GPUは選べません。"
            "CPU 6スレッドに戻しました。")

    ## 音声認識・音声合成プルダウンの選択
    def _on_engine_combo(self, combo, options):
        if options[combo.current()][1][0] == "gpu" \
                and self._cuda_available() is False:
            combo.current(1)  # CPU 6スレッドへ戻す
            self._warn_no_cuda()
        self._update_summary()

    ## プリセット反映
    def _on_preset_combo(self, _event=None):
        key = list(PRESETS)[self.preset_combo.current()]
        if key == "gpu" and self._cuda_available() is False:
            self.preset_combo.current(1)  # 標準 6へ戻す
            key = list(PRESETS)[1]
            self._warn_no_cuda()
        preset = PRESETS[key]
        for combo, options, val in ((self.asr_combo, ASR_OPTIONS, preset["asr"]),
                                    (self.tts_combo, TTS_OPTIONS, preset["tts"])):
            for i, (_, v) in enumerate(options):
                if v == val:
                    combo.current(i)
                    break
        self._update_summary()

    def _engine_config(self) -> dict:
        return {"asr": ASR_OPTIONS[self.asr_combo.current()][1],
                "tts": TTS_OPTIONS[self.tts_combo.current()][1]}

    @staticmethod
    def _fmt_engine(val) -> str:
        mode, threads = val
        return "GPU" if mode == "gpu" else f"CPU {threads}スレッド"

    def _update_summary(self):
        cfg = self._engine_config()
        vram = "VRAM 0" if cfg["asr"][0] == cfg["tts"][0] == "cpu" else "VRAM使用"
        summary = (f"音声認識 {self._fmt_engine(cfg['asr'])} / "
                   f"音声合成 {self._fmt_engine(cfg['tts'])}（{vram}）")
        self.summary_lbl.config(text=summary)
        if hasattr(self, "gpu_frame"):
            self.gpu_frame.config(text=f"GPU / VRAMモニター（{summary}）")
        steps_state = "normal" if cfg["tts"][0] == "gpu" else "disabled"
        for rb in getattr(self, "steps_radios", []):
            rb.config(state=steps_state)

    ## 話者登録
    def _speaker_names(self) -> list[str]:
        found = {p.stem for p in SPEAKERS_DIR.glob("*.pt")} | {
            p.name.replace(".voice.gguf", "")
            for p in VOICES_DIR.glob("*.voice.gguf")}
        order_file = SPEAKERS_DIR / "order.txt"
        order = []
        if order_file.is_file():
            order = [ln.strip() for ln in
                     order_file.read_text(encoding="utf-8").splitlines()
                     if ln.strip() in found]
        names = order + sorted(found - set(order))
        try:
            SPEAKERS_DIR.mkdir(parents=True, exist_ok=True)
            order_file.write_text("\n".join(names) + "\n", encoding="utf-8")
        except OSError:
            pass
        return names

    def _move_speaker(self, delta: int):
        names = self._speaker_names()
        name = self.spk_var.get()
        if name not in names:
            return
        i = names.index(name)
        j = i + delta
        if not 0 <= j < len(names):
            return
        names[i], names[j] = names[j], names[i]
        (SPEAKERS_DIR / "order.txt").write_text(
            "\n".join(names) + "\n", encoding="utf-8")
        self._refresh_speaker_tiles(names)

    def _refresh_speakers(self, select_name: str | None = None):
        names = self._speaker_names()
        if select_name and select_name in names:
            self.spk_var.set(select_name)
        elif self.spk_var.get() not in names:
            self.spk_var.set(names[0] if names else "")
        self._refresh_speaker_tiles(names)

    ## 話者画像
    def _on_speaker_selected(self, name: str):
        self.spk_var.set(name)
        self._log(f"[話者] 切り替え -> {name}")
        self._refresh_speaker_tiles()
        if self.running and self.tts_cpu is not None and self.tts_key:
            threads = self.tts_key[1]
            self._tts_reloading = True
            def reload_cpu():
                old = self.tts_cpu
                self.tts_cpu = CpuTtsWorker(threads, self._log, speaker=name)
                self._tts_reloading = False
                self.tts_key = (self.tts_key[0], threads,
                                self.tts_key[2], name)
                if old is not None:
                    old.close()
                self._log(f"[話者] CPU音声合成を {name} に切り替えました")
            threading.Thread(target=reload_cpu, daemon=True).start()

    def _speaker_image_path(self, name: str) -> Path | None:
        ## 新しい置き場所を優先し、旧 speakers/ 内の画像も読めるようにする
        for folder in (SPEAKER_IMAGES_DIR, SPEAKERS_DIR):
            for ext in (".png", ".gif"):
                p = folder / f"{name}{ext}"
                if p.is_file():
                    return p
        return None

    def _refresh_speaker_tiles(self, names: list[str] | None = None):
        if names is None:
            names = self._speaker_names()
        for w in self.spk_tiles.winfo_children():
            w.destroy()
        self._spk_tile_imgs = []
        if not names:
            ttk.Label(self.spk_tiles, text="話者が未登録です",
                      foreground=MUTED).pack(side=tk.LEFT)
            return
        for i, name in enumerate(names):
            selected = name == self.spk_var.get()
            tile = tk.Frame(self.spk_tiles, bg=SURFACE, highlightthickness=2,
                            highlightbackground="#b3402a" if selected else LINE)
            tile.grid(row=i // 4, column=i % 4, padx=(0, 8), pady=(0, 8), sticky=tk.NW)
            path = self._speaker_image_path(name)
            img = None
            if path is not None:
                try:
                    from PIL import Image, ImageTk
                    im = Image.open(path).convert("RGB")
                    side = min(im.size)
                    left = (im.width - side) // 2
                    top = (im.height - side) // 2
                    im = im.crop((left, top, left + side, top + side))
                    im = im.resize((144, 144), Image.LANCZOS)
                    img = ImageTk.PhotoImage(im)
                except Exception:
                    img = None
            box = tk.Frame(tile, width=144, height=144, bg=SURFACE)
            box.pack()
            box.pack_propagate(False)
            if img is not None:
                self._spk_tile_imgs.append(img)
                lbl = tk.Label(box, image=img, bg=SURFACE, bd=0, padx=0, pady=0)
            else:
                lbl = tk.Label(box, text=name[:1], bg=SURFACE, bd=0, padx=0, pady=0,
                               fg=MUTED, font=(FONT, 20, "bold"))
            lbl.pack(expand=True)
            disp = name if len(name) <= 14 else name[:13] + "…"
            tk.Label(tile, text=disp, bg=SURFACE, fg=DARK_TEXT,
                     font=(FONT, 9)).pack(fill=tk.X)
            for w in (tile, box, lbl):
                w.bind("<Button-1>", lambda _e, n=name: self._on_speaker_selected(n))

    def _on_select_speaker_image(self):
        name = self.spk_var.get()
        if not name:
            messagebox.showwarning("話者が未登録", "先に話者を登録してください。")
            return
        img_file = filedialog.askopenfilename(
            title="話者画像を選択（正方形推奨）",
            filetypes=[("画像ファイル", "*.png *.gif"), ("すべてのファイル", "*.*")])
        if not img_file:
            return
        SPEAKER_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        dest = SPEAKER_IMAGES_DIR / f"{name}{Path(img_file).suffix.lower()}"
        shutil.copyfile(img_file, dest)
        ## 旧置き場所（speakers/）に残った同じ話者の画像は片付ける
        for ext in (".png", ".gif"):
            old = SPEAKERS_DIR / f"{name}{ext}"
            if old.is_file():
                old.unlink()
        self._refresh_speaker_tiles()
        self._log(f"[話者] 画像を保存 -> {dest.name}")

    def _on_rename_speaker(self):
        old = self.spk_var.get()
        if not old:
            messagebox.showwarning("話者が未登録", "先に話者を登録してください。")
            return
        new = simpledialog.askstring("名前を変更", "新しい名前:",
                                     initialvalue=old, parent=self.root)
        if not new or new == old:
            return
        new = re.sub(r'[\\/:*?"<>|\s]+', "_", new.strip())
        targets = [
            (SPEAKERS_DIR / f"{old}.pt", SPEAKERS_DIR / f"{new}.pt"),
            (VOICES_DIR / f"{old}.voice.gguf", VOICES_DIR / f"{new}.voice.gguf"),
            (SPEAKER_IMAGES_DIR / f"{old}.png", SPEAKER_IMAGES_DIR / f"{new}.png"),
            (SPEAKER_IMAGES_DIR / f"{old}.gif", SPEAKER_IMAGES_DIR / f"{new}.gif"),
            (SPEAKERS_DIR / f"{old}.png", SPEAKERS_DIR / f"{new}.png"),
            (SPEAKERS_DIR / f"{old}.gif", SPEAKERS_DIR / f"{new}.gif"),
        ]
        if any(dst.exists() for _src, dst in targets):
            messagebox.showwarning("名前を変更", "その名前は既に使われています。")
            return
        for src, dst in targets:
            if src.is_file():
                src.rename(dst)
        order_file = SPEAKERS_DIR / "order.txt"
        if order_file.is_file():
            lines = [new if ln.strip() == old else ln.strip()
                     for ln in order_file.read_text(encoding="utf-8").splitlines()
                     if ln.strip()]
            order_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._refresh_speakers(select_name=new)
        self._log(f"[話者] 名前を変更 -> {new}")

    def _move_speaker(self, delta: int):
        names = self._speaker_names()
        name = self.spk_var.get()
        if name not in names:
            return
        i = names.index(name)
        j = i + delta
        if j < 0 or j >= len(names):
            return
        names[i], names[j] = names[j], names[i]
        (SPEAKERS_DIR / "order.txt").write_text(
            "\n".join(names) + "\n", encoding="utf-8")
        self._refresh_speaker_tiles(names)

    def _on_delete_speaker(self):
        name = self.spk_var.get()
        if not name:
            return
        if not messagebox.askyesno("削除", f"話者「{name}」を削除しますか？"):
            return
        for path in (SPEAKERS_DIR / f"{name}.pt",
                     VOICES_DIR / f"{name}.voice.gguf",
                     SPEAKER_IMAGES_DIR / f"{name}.png",
                     SPEAKER_IMAGES_DIR / f"{name}.gif",
                     SPEAKERS_DIR / f"{name}.png",
                     SPEAKERS_DIR / f"{name}.gif"):
            if path.is_file():
                path.unlink()
        order_file = SPEAKERS_DIR / "order.txt"
        if order_file.is_file():
            lines = [ln.strip() for ln in
                     order_file.read_text(encoding="utf-8").splitlines()
                     if ln.strip() and ln.strip() != name]
            order_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.spk_var.set("")
        self._refresh_speakers()
        self._log(f"[話者] 削除 -> {name}")

    def _on_register_wav(self):
        wav_file = filedialog.askopenfilename(
            title="参照音声WAVを選択（5〜30秒のきれいな発話）",
            filetypes=[("音声ファイル", "*.wav *.flac *.ogg"), ("すべてのファイル", "*.*")])
        if not wav_file:
            return
        name = simpledialog.askstring("話者名", "プロファイル名:",
                                      initialvalue=Path(wav_file).stem[:24],
                                      parent=self.root)
        if not name:
            return
        self.reg_btn.config(state=tk.DISABLED)
        ## 状態表示は幅固定のため話者名を入れない（長い名前で見切れる）
        self._status("登録中...", WARN)
        threading.Thread(target=self._register_wav_worker,
                         args=(wav_file, name), daemon=True).start()

    def _register_wav_worker(self, wav_file: str, name: str):
        ## 話者登録
        # CUDAがある環境ではGPU用プロフィール（.pt）とCPU用声ファイル
        # （.voice.gguf）の両方を作る。CUDAが無い環境ではGPU用を省き、
        # CPU用声ファイルだけ作る。
        name = re.sub(r'[\\/:*?"<>|\s]+', "_", name.strip()) or "speaker"
        created = []
        cuda = self._cuda_available()
        if cuda is None:
            try:
                import torch
                cuda = bool(torch.cuda.is_available())
            except Exception:
                cuda = False
        if cuda:
            try:
                from irodori_opt.tts_personal import SpeakerProfileStore
                store = SpeakerProfileStore(str(SPEAKERS_DIR))
                spk_name, dst, dur_s = store.register_wav(
                    wav_file, name=name, max_ref_seconds=30.0, device="cuda")
                self._log(f"[登録] GPU用プロフィール {spk_name}（{dur_s:.1f}秒 -> {dst.name}）")
                name = spk_name
                created.append("GPU用プロフィール")
            except Exception as e:
                self._log(f"[登録] GPU用プロフィール作成失敗（CPU用のみ続行）: {e}")
        else:
            self._log("[登録] このPCではGPU（CUDA）が使えないため、"
                      "GPU用プロフィールは作成しません")
        try:
            voice_file = create_voice_file(wav_file, name)
            self._log(f"[登録] CPU用声ファイル {voice_file.name}")
            created.append("CPU用声ファイル")
        except FileNotFoundError:
            self._log("[登録] CPU用プログラムが無いためCPU用声ファイルは未作成")
        except Exception as e:
            self._log(f"[登録] CPU用声ファイル作成失敗: {e}")
        if created:
            self._log(f"[登録] 完了: {'と'.join(created)}を作成しました（{name}）")
        else:
            self._log("[登録] 失敗: GPU用プロフィールもCPU用声ファイルも"
                      "作成できませんでした")
        self.ui_queue.put(("speaker_registered", name))

    def _set_thresh(self, v): self._thresh = v
    def _set_silence(self, v): self._silence_ms = int(v)

    def _log(self, msg: str):
        self.ui_queue.put(("log", msg))

    def _status(self, msg: str, color: str = WARN):
        self.ui_queue.put(("status", (msg, color)))

    def _device_id(self, items, combo):
        i = combo.current()
        return items[i][0] if 0 <= i < len(items) else None

    ## 開始と読み込み
    def _on_start(self):
        if self.running or self.loading:
            return
        if not self.spk_var.get():
            messagebox.showwarning("話者が未登録",
                                   "「+ WAVを登録」から話者プロフィールを追加してください。")
            return
        preset = self._engine_config()
        if "gpu" in (preset["asr"][0], preset["tts"][0]) \
                and self._cuda_available() is False:
            messagebox.showwarning(
                "GPUが使えません",
                "このPCではGPU（CUDA）が使えません。"
                "プリセット、音声認識、音声合成をCPUに変えてから"
                "開始してください。")
            return
        if preset["tts"][0] == "cpu":
            voice_file = VOICES_DIR / f"{self.spk_var.get()}.voice.gguf"
            out_dir = Path(os.environ.get("IRODORI_VC_OUTPUTS_DIR", ROOT / "outputs"))
            has_ref = out_dir.is_dir() and bool(
                list(out_dir.rglob(f"{self.spk_var.get()}_ref*.wav")))
            if not voice_file.is_file() and not has_ref:
                messagebox.showwarning(
                    "CPU用声ファイルがありません",
                    "この話者はCPU用の声ファイルが未作成です。"
                    "「+ WAVを登録」で同じ名前で登録し直してください。"
                    "声なしで合成すると知らない人の声になります。")
                return
        in_dev = self._device_id(self.inputs, self.in_combo)
        out_dev = self._device_id(self.outputs, self.out_combo)
        self.loading = True
        self.start_btn.config(state=tk.DISABLED)
        self._status("モデル読み込み中...", WARN)
        self._log(f"[開始] 音声認識={self._fmt_engine(preset['asr'])} "
                  f"音声合成={self._fmt_engine(preset['tts'])} 話者={self.spk_var.get()}")
        threading.Thread(target=self._load_and_run,
                         args=(preset, in_dev, out_dev), daemon=True).start()

    def _load_and_run(self, preset, in_dev, out_dev):
        try:
            import torch
            from irodori_opt.asr_opt import OptimizedParakeetASR

            ## GPU選択なのにCUDAが無い場合は読み込まずに止める
            if "gpu" in (preset["asr"][0], preset["tts"][0]) \
                    and not torch.cuda.is_available():
                self._log("[エラー] このPCではGPU（CUDA）が使えません。"
                          "プリセット、音声認識、音声合成をCPUに変えてから"
                          "開始してください。")
                self._status("エラー", ERR)
                self.loading = False
                self.ui_queue.put(("enable_start", None))
                return

            asr_mode, asr_threads = preset["asr"]
            if self.asr_key != preset["asr"] or self.asr is None:
                self.asr = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                hw = ROOT / "config" / "hotwords.txt"
                hw_file = str(hw) if hw.is_file() else None
                if asr_mode == "cpu":
                    torch.set_num_threads(asr_threads)
                    self._log(f"[音声認識] CPU {asr_threads}スレッド 読み込み中")
                    self.asr = OptimizedParakeetASR(mode="cpu", hotwords_file=hw_file)
                else:
                    self._log("[音声認識] GPU 読み込み中")
                    self.asr = OptimizedParakeetASR(mode="bf16", hotwords_file=hw_file)
                if hw_file:
                    self._log(f"[音声認識] hotwords {self.asr.num_hotwords}語 読み込み")
                self.asr_key = preset["asr"]
            # ASRウォームアップ（結果は捨てる）
            t = np.arange(16000, dtype=np.float32) / 16000.0
            dummy = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            t0 = time.perf_counter()
            self.asr.transcribe_ja(dummy)
            self._log(f"[音声認識] ウォームアップ {(time.perf_counter()-t0)*1000:.0f}ms")

            tts_mode, tts_threads = preset["tts"]
            speaker = self.spk_var.get()
            tts_key = (tts_mode, tts_threads, int(self.steps_var.get()), speaker)
            if self.tts_key != tts_key:
                self._close_tts()
                if tts_mode == "cpu":
                    self._log(f"[音声合成] CPU {tts_threads}スレッド 起動中")
                    self.tts_cpu = CpuTtsWorker(tts_threads, self._log, speaker=speaker)
                    t0 = time.perf_counter()
                    self.tts_cpu.synthesize("ウォームアップです。", lambda a: None)
                    self._log(f"[音声合成] ウォームアップ {(time.perf_counter()-t0)*1000:.0f}ms")
                else:
                    from irodori_opt.tts_personal import PersonalOptimizedIrodoriTTS
                    steps = int(self.steps_var.get())
                    self._log(f"[音声合成] GPU {steps}ステップ 読み込み中")
                    self.tts_gpu = PersonalOptimizedIrodoriTTS(
                        steps=steps, decoder_variant="w384-48k", precision="int8",
                        device="cuda", speakers_dir=str(SPEAKERS_DIR),
                        prune_encoder=True, enable_speaker_kv_cache=True)
                    for _ in range(2):
                        self.tts_gpu.synthesize_speaker(
                            "ウォームアップです。", speaker, max_seconds=3.0)
                self.tts_key = tts_key
            self.ui_queue.put(("start_streams", (in_dev, out_dev)))
        except Exception as e:
            self._log(f"[エラー] {e}\n{traceback.format_exc()}")
            self._status("エラー", ERR)
            self.loading = False
            self.ui_queue.put(("enable_start", None))

    def _close_tts(self):
        if self.tts_cpu is not None:
            self.tts_cpu.close()
            self.tts_cpu = None
        self.tts_gpu = None
        gc.collect()

    ## 音声入出力
    def _start_streams(self, in_dev, out_dev):
        self.loading = False
        self.running = True
        self.stop_event.clear()
        self.stop_btn.config(state=tk.NORMAL)
        self.test_btn.config(state=tk.NORMAL)
        self._status("動作中", "#81c784")
        for q in (self.utt_queue, self.play_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        in_sr = int(sd.query_devices(in_dev, "input").get("default_samplerate", 48000))
        out_sr = int(sd.query_devices(out_dev, "output").get("default_samplerate", 48000))
        frame_ms = 20
        frame_len = int(in_sr * frame_ms / 1000)
        self._log(f"[動作中] マイク={in_sr}Hz 出力={out_sr}Hz 閾値={self._thresh:.3f} 無音={self._silence_ms}ms")

        def playback():
            import soxr
            block = int(out_sr * 0.025)
            with sd.OutputStream(device=out_dev, samplerate=out_sr, channels=1,
                                 dtype="float32", blocksize=block) as s:
                while not self.stop_event.is_set():
                    try:
                        a48 = self.play_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    arr = _apply_pitch_speed(a48, self._pitch_semi,
                                             self._speed, out_sr)
                    arr = arr * (10 ** (self._out_gain_db / 20))
                    arr = np.clip(arr, -1.0, 1.0)
                    for i in range(0, len(arr), block):
                        if self.stop_event.is_set():
                            break
                        s.write(arr[i:i + block].reshape(-1, 1))

        def infer():
            import soxr
            while not self.stop_event.is_set():
                try:
                    raw, end_t = self.utt_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    a16 = (soxr.resample(raw, in_sr, 16000, quality="HQ").astype(np.float32)
                           if in_sr != 16000 else raw)
                    t0 = time.perf_counter()
                    text = self.asr.transcribe_ja(a16)
                    asr_ms = (time.perf_counter() - t0) * 1000
                    if getattr(self, "mic_test", False):
                        self.mic_test = False
                        raw48 = (soxr.resample(raw, in_sr, 48000, quality="HQ")
                                 .astype(np.float32) if in_sr != 48000 else raw)
                        self.play_queue.put(np.clip(raw48, -1, 1))
                        self._log(f"[マイクテスト] 認識「{text}」録音を再生します")
                    elif _clean(text):
                        self._speak(text, end_t, asr_ms)
                except Exception as e:
                    self._log(f"[認識エラー] {e}")

        threading.Thread(target=playback, daemon=True).start()
        threading.Thread(target=infer, daemon=True).start()

        state = {"in_speech": False, "frames": [], "pre": [], "silence": 0,
                 "last_voice": 0.0}
        min_frames = int(200 // frame_ms)
        max_frames = int(5000 // frame_ms)

        def callback(indata, frames, time_info, status):
            if self.muted:
                self.current_rms = 0.0
                self.is_speaking = False
                return
            mono = indata[:, 0].copy()
            rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
            self.current_rms = rms
            max_sil = max(1, self._silence_ms // frame_ms)
            if rms >= self._thresh:
                state["last_voice"] = time.perf_counter()
                if not state["in_speech"]:
                    state["in_speech"] = True
                    self.is_speaking = True
                    state["frames"] = list(state["pre"])
                state["frames"].append(mono)
                state["silence"] = 0
                if len(state["frames"]) >= max_frames:
                    self._push_utt(state)
            elif state["in_speech"]:
                state["frames"].append(mono)
                state["silence"] += 1
                if state["silence"] >= max_sil:
                    if len(state["frames"]) - state["silence"] >= min_frames:
                        self._push_utt(state)
                    state["in_speech"] = False
                    self.is_speaking = False
                    state["frames"] = []
                    state["silence"] = 0
            else:
                self.is_speaking = False
                state["pre"].append(mono)
                if len(state["pre"]) > 13:  # 260msプリロール
                    state["pre"].pop(0)

        self.in_stream = sd.InputStream(
            device=in_dev, samplerate=in_sr, channels=1, dtype="float32",
            blocksize=frame_len, callback=callback)
        self.in_stream.start()

    def _push_utt(self, state):
        arr = np.concatenate(state["frames"], axis=0)
        while self.utt_queue.qsize() >= 1:
            try:
                self.utt_queue.get_nowait()
            except queue.Empty:
                break
        self.utt_queue.put((arr, state["last_voice"]))
        state["frames"] = []

    ## 合成と再生
    def _speak(self, text: str, speech_end_t: float | None, asr_ms: float):
        while getattr(self, "_tts_reloading", False):
            time.sleep(0.05)
        clauses = split_clauses(text, by_sentence=True)
        for i, clause in enumerate(clauses):
            try:
                if self.tts_cpu is not None:
                    first_ms, total_ms = self.tts_cpu.synthesize(
                        clause, lambda a: self.play_queue.put(a),
                        style=("".join(STYLE_PRESETS[i][1] for i in sorted(self.style_sel)) + self.style_custom.get().strip()))
                else:
                    t0 = time.perf_counter()
                    res = self.tts_gpu.synthesize_speaker(
                        clause, self.spk_var.get(),
                        style_caption=("".join(STYLE_PRESETS[i][1] for i in sorted(self.style_sel)) + self.style_custom.get().strip()) or None)
                    arr = res.audio.detach().float().cpu().numpy()
                    if arr.ndim == 2:
                        arr = arr[0] if arr.shape[0] <= 2 else arr[:, 0]
                    self.play_queue.put(np.clip(arr, -1, 1).astype(np.float32))
                    first_ms = total_ms = (time.perf_counter() - t0) * 1000
                if speech_end_t is not None and i == 0:
                    e2e = (time.perf_counter() - speech_end_t) * 1000 - (total_ms - first_ms)
                    self._log(f"遅延={e2e:.0f}ms（無音判定={self._silence_ms} "
                              f"音声認識={asr_ms:.0f} 音声合成初音={first_ms:.0f}）| 「{text}」")
                else:
                    self._log(f"音声合成初音={first_ms:.0f}ms 全体={total_ms:.0f}ms | 「{clause}」")
            except Exception as e:
                self._log(f"[合成エラー] {e}")

    def _open_hotwords(self):
        hw = ROOT / "config" / "hotwords.txt"
        hw.parent.mkdir(parents=True, exist_ok=True)
        if not hw.is_file():
            hw.write_text("# 1行に1語、固有名詞を登録\n", encoding="utf-8")
        try:
            os.startfile(str(hw))
        except Exception as e:
            messagebox.showerror("単語登録", f"開けませんでした: {e}")
            return
        self._log("[単語登録] hotwords.txt を開きました。保存後、停止→開始で反映されます")

    def _on_mute(self):
        self.muted = not self.muted
        self.mute_btn.config(text="ミュート解除" if self.muted else "ミュート",
                             bg="#c62828" if self.muted else "#555555")
        self._log("[ミュート] " + ("オン" if self.muted else "オフ"))
        if self.running:
            self._status("ミュート中" if self.muted else "動作中",
                         "#c62828" if self.muted else "#81c784")

    def _on_test(self):
        if self.running:
            self.mic_test = True
            self._log("[マイクテスト] 話してください。録音をそのまま再生します")

    def _on_stop(self):
        self.running = False
        self.stop_event.set()
        self.is_speaking = False
        self.current_rms = 0.0
        if self.in_stream is not None:
            try:
                self.in_stream.stop()
                self.in_stream.close()
            except Exception:
                pass
            self.in_stream = None
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.test_btn.config(state=tk.DISABLED)
        self._status("停止中", WARN)

    ## 画面更新
    def _poll_ui(self):
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "log":
                    self.log_box.insert(tk.END, str(payload) + "\n")
                    self.log_box.see(tk.END)
                elif kind == "status":
                    msg, color = payload
                    fg = ("#69f0ae" if msg == "動作中" else
                          "#ff5252" if msg in ("ミュート中", "エラー") else
                          "#ffb74d" if "中" in msg else "#9e9e9e")
                    self.status_lbl.config(text="● " + msg, fg=fg)
                elif kind == "start_streams":
                    self._start_streams(*payload)
                elif kind == "enable_start":
                    self.start_btn.config(state=tk.NORMAL)
                elif kind == "speaker_registered":
                    self.reg_btn.config(state=tk.NORMAL)
                    self._refresh_speakers(select_name=str(payload))
                    self._status("動作中" if self.running else "登録完了",
                                 "#81c784")
        except queue.Empty:
            pass

        w = max(self.meter.winfo_width(), 100)
        h = max(self.meter.winfo_height(), 20)
        self.meter.delete("all")
        bar = int(w * min(1.0, self.current_rms / 0.06))
        self.meter.create_rectangle(0, 2, bar, h - 2,
                                    fill="#00e676" if self.is_speaking else "#4fc3f7", outline="")
        tx = int(w * min(1.0, self._thresh / 0.06))
        self.meter.create_line(tx, 0, tx, h, fill="#ff5252", width=2)
        if self.running:
            self.vad_lbl.config(
                text=(f"発話中...（音量={self.current_rms:.4f}）" if self.is_speaking
                      else f"待受中（音量={self.current_rms:.4f} / しきい値={self._thresh:.3f}）"),
                foreground="#00e676" if self.is_speaking else "#b0bec5")
        self.root.after(40, self._poll_ui)

    def _import_torch(self):
        try:
            import torch
            self._torch = torch
        except Exception:
            self._torch = False

    def _poll_gpu(self):
        #500msごとにVRAM使用量を更新する。
        torch = self._torch
        if torch:
            try:
                alloc = torch.cuda.memory_allocated() / (1024 * 1024)
                peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
                free_b, total_b = torch.cuda.mem_get_info()
                sys_used = (total_b - free_b) / (1024 * 1024)
                sys_tot = total_b / (1024 * 1024)
                self.gpu_lbl.config(
                    text=f"VRAM使用量: 確保={alloc:5.0f} MB | 最大={peak:5.0f} MB   ||   "
                         f"GPU全体: {sys_used:5.0f} / {sys_tot:5.0f} MB "
                         f"({sys_used / sys_tot * 100:.1f}%)")
            except Exception:
                self.gpu_lbl.config(text="GPU VRAM: 取得できません")
        elif torch is False:
            self.gpu_lbl.config(text="GPU VRAM: 取得できません")
        self.root.after(500, self._poll_gpu)

    ## 設定保存
    def _settings_file(self):
        return ROOT / "config" / "settings.json"

    def _save_settings(self):
        try:
            data = {
                "speaker": self.spk_var.get(),
                "preset": self.preset_combo.current(),
                "asr": self.asr_combo.current(),
                "tts": self.tts_combo.current(),
                "steps": self.steps_var.get(),
                "input": self.in_combo.get(),
                "output": self.out_combo.get(),
                "style_sel": sorted(self.style_sel),
                "style_custom": self.style_custom.get(),
                "pitch": self._pitch_semi,
                "speed": self._speed,
                "gain": self._out_gain_db,
                "thresh": self._thresh,
                "silence": self._silence_ms,
            }
            self._settings_file().parent.mkdir(parents=True, exist_ok=True)
            self._settings_file().write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _load_settings(self):
        try:
            d = json.loads(self._settings_file().read_text(encoding="utf-8"))
        except Exception:
            return
        try:
            if d.get("speaker"):
                self.spk_var.set(d["speaker"])
                self._refresh_speakers()
            for combo, key in ((self.preset_combo, "preset"),
                               (self.asr_combo, "asr"),
                               (self.tts_combo, "tts")):
                if isinstance(d.get(key), int) and 0 <= d[key] < len(combo["values"]):
                    combo.current(d[key])
            if d.get("steps") in (2, 4):
                self.steps_var.set(d["steps"])
            for combo, key in ((self.in_combo, "input"),
                               (self.out_combo, "output")):
                if d.get(key) in list(combo["values"]):
                    combo.set(d[key])
            if d.get("style_sel"):
                self.style_sel = {i for i in d["style_sel"]
                                  if 0 <= i < len(STYLE_PRESETS)} or {0}
                for i, btn in enumerate(self.style_btns):
                    on = i in self.style_sel
                    btn.config(bg="#ffd54f" if on else "#555555",
                               fg="#3d2e00" if on else "white")
            if d.get("style_custom"):
                self.style_custom.insert(0, d["style_custom"])
            self._pitch_semi = float(d.get("pitch", 0.0))
            self._speed = float(d.get("speed", 1.0))
            self._out_gain_db = float(d.get("gain", 0.0))
            for key, v in (("pitch", self._pitch_semi),
                           ("speed", self._speed),
                           ("gain", self._out_gain_db)):
                if key in self._voice_sliders:
                    self._voice_sliders[key].set(v)
            self._thresh = float(d.get("thresh", 0.010))
            self._silence_ms = int(d.get("silence", 220))
            if "thresh" in self._vad_sliders:
                self._vad_sliders["thresh"].set(self._thresh)
            if "silence" in self._vad_sliders:
                self._vad_sliders["silence"].set(self._silence_ms)
            self._update_summary()
        except Exception:
            pass

    def _on_close(self):
        self._save_settings()
        self._on_stop()
        self._close_tts()
        self.root.destroy()


## 起動
def main():
    root = tk.Tk()
    VoiceChangerV2(root)
    root.mainloop()


if __name__ == "__main__":
    main()
