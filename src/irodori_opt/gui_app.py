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

from irodori_opt.integrations import (
    DEFAULT_READING_TEMPLATE,
    DEFAULT_REPLACE_TEMPLATE,
    ReplaceDictionary,
    VoicevoxClient,
    send_vrc_chatbox,
    send_vrc_typing,
)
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
    ("VOICEVOX (起動中)", ("voicevox", 0)),
]

PRESETS = {
    "light4":    {"label": "軽量 4", "note": "省CPU",             "asr": ("cpu", 4), "tts": ("cpu", 4)},
    "standard6": {"label": "標準 6", "note": "おすすめ",           "asr": ("cpu", 6), "tts": ("cpu", 6)},
    "fast8":     {"label": "高速 8", "note": "CPUに余裕があるとき", "asr": ("cpu", 8), "tts": ("cpu", 8)},
    "gpu":       {"label": "GPU",    "note": "最速・VRAM約2.6GB", "asr": ("gpu", 0), "tts": ("gpu", 0)},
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
    """高さはリサンプル+伸縮で長さを戻し、速さは伸縮だけで変える。"""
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
        root.geometry("675x770")
        root.resizable(False, False)
        root.configure(bg=BG)

        self.asr = None
        self.asr_key: tuple | None = None
        self.tts_cpu: CpuTtsWorker | None = None
        self.tts_gpu = None
        self.tts_vv: VoicevoxClient | None = None
        self.vv_speakers: list[tuple[str, int]] = [("ずんだもん（ノーマル）", 3)]
        self.vv_speaker_id: int = 3
        self.vrc_osc_var = tk.BooleanVar(value=False)
        self.vrc_typing_var = tk.BooleanVar(value=True)
        self._vrc_osc_on = False
        self._vrc_typing_on = True
        self.replace_dict = ReplaceDictionary(ROOT / "config" / "replace.txt")
        self.reading_dict = ReplaceDictionary(ROOT / "config" / "reading.txt")
        self.tts_key: tuple | None = None
        self.running = False
        self.loading = False
        self.stop_event = threading.Event()
        self.utt_queue: queue.Queue = queue.Queue()
        self.play_queue: queue.Queue = queue.Queue()
        self.ui_queue: queue.Queue = queue.Queue()
        self.in_stream = None
        self.out_stream = None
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
        # 同じ機器がMME/WASAPI/WDM-KS等で重複するため、機器名ごとに
        # 1つだけ残す。番号は機器の追加でずれるので表示・保存に使わない。
        # コールバック＋ステレオ出力でWASAPIを安定動作させる（機器の既定レートで再生・フル名）。
        # WDM-KSは低レベルAPIで仮想ドライバとの不整合・別名重複が多いため除外する。
        rank = {"Windows WASAPI": 0, "Windows DirectSound": 1, "MME": 2}
        devs, apis = sd.query_devices(), sd.query_hostapis()
        best_in, best_out = {}, {}
        for i, d in enumerate(devs):
            api = apis[d["hostapi"]]["name"]
            if api == "Windows WDM-KS":
                continue
            key = f"{d['name']} ({api})"
            item = (rank.get(api, 4), i, d["name"], key)
            # MMEは名前を31文字で切るため、先頭31文字で同じ機器とみなす。
            group = d["name"][:31]
            if d["max_input_channels"] > 0:
                if group not in best_in or item < best_in[group]:
                    best_in[group] = item
            if d["max_output_channels"] > 0:
                if group not in best_out or item < best_out[group]:
                    best_out[group] = item
        ins = [(i, label, key) for _r, i, label, key in best_in.values()]
        outs = [(i, label, key) for _r, i, label, key in best_out.values()]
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
        style.configure("TCheckbutton", background=BG, foreground=INK, font=(FONT, 9))
        style.map("TCheckbutton", background=[("active", BG)])

        style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=[0, 0, 0, 0])
        style.configure("TNotebook.Tab", background=SURFACE, foreground=INK,
                        font=(FONT, 9, "bold"), padding=(10, 5), width=10, anchor="center")
        style.map("TNotebook.Tab", background=[("selected", BG)],
                  foreground=[("selected", ACCENT)],
                  padding=[("selected", (10, 5))],
                  expand=[("selected", [0, 0, 0, 0])])
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True)
        main = ttk.Frame(notebook, padding=10)
        settings = ttk.Frame(notebook, padding=10)
        extra = ttk.Frame(notebook, padding=10)
        notebook.add(main, text="メイン")
        notebook.add(settings, text="オーディオ")
        notebook.add(extra, text="辞書・連携")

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
                  text="話者プロフィール（5〜30秒のWAVを登録）",
                  foreground=ACCENT, font=(FONT, 9, "bold")).pack(side=tk.LEFT)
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
                                 value=v, command=self._schedule_save)
            rb.pack(side=tk.LEFT, padx=2)
            self.steps_radios.append(rb)
        ttk.Label(steps_row,
                  text="2は速さ優先、4は音質と読みの正確さ寄り（GPU時のみ・CPUは4固定）",
                  foreground=MUTED).pack(anchor=tk.W)

        def_in, def_out = sd.default.device
        ttk.Label(dev_frame, text="マイク入力:").grid(row=3, column=0, sticky=tk.W,
                                                     padx=(0, 6), pady=2)
        self.in_combo = ttk.Combobox(dev_frame, values=[l for _, l, _k in self.inputs],
                                     state="readonly", width=36)
        self.in_combo.grid(row=3, column=1, columnspan=2, sticky=tk.EW, pady=2)
        self._select_default(self.inputs, self.in_combo, def_in)
        self.in_combo.bind("<<ComboboxSelected>>",
                           lambda _e: self._schedule_save())

        ttk.Label(dev_frame, text="出力:").grid(row=4, column=0, sticky=tk.W,
                                                  padx=(0, 6), pady=2)
        self.out_combo = ttk.Combobox(dev_frame, values=[l for _, l, _k in self.outputs],
                                      state="readonly", width=36)
        self.out_combo.grid(row=4, column=1, columnspan=2, sticky=tk.EW, pady=2)
        self._select_default(self.outputs, self.out_combo, def_out)
        self.out_combo.bind("<<ComboboxSelected>>",
                            lambda _e: self._schedule_save())
        dev_btn_row = ttk.Frame(dev_frame)
        dev_btn_row.grid(row=5, column=0, columnspan=3, sticky=tk.EW, pady=(4, 0))
        tk.Button(dev_btn_row, text="デバイス更新", relief=tk.FLAT,
                  padx=10, pady=3,
                  command=self._refresh_devices).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(dev_btn_row, text="VOICEVOX話者:").pack(side=tk.LEFT, padx=(0, 4))
        self.vv_combo = ttk.Combobox(
            dev_btn_row, values=[l for l, _ in self.vv_speakers],
            state="disabled", width=22)
        self.vv_combo.current(0)
        self.vv_combo.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.vv_combo.bind("<<ComboboxSelected>>", self._on_vv_speaker_combo)
        self.vv_refresh_btn = tk.Button(
            dev_btn_row, text="取得", relief=tk.FLAT, padx=8, pady=3,
            state=tk.DISABLED, command=self._refresh_vv_speakers)
        self.vv_refresh_btn.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(
            dev_frame,
            text="※ VOICEVOX利用時は各キャラ規約に従いクレジット表記を行ってください（例: VOICEVOX:ずんだもん）",
            foreground=MUTED, font=(FONT, 8),
        ).grid(row=6, column=0, columnspan=3, sticky=tk.W, pady=(2, 0))

        self._update_summary()
        style_frame = ttk.LabelFrame(
            settings, text="話し方（Irodori-TTS専用・VOICEVOXでは無効）", padding=8)
        style_frame.pack(fill=tk.X, pady=(6, 0))
        self.style_idx = 0
        self.style_rows: list[tk.Label] = []
        style_wrap = ttk.Frame(style_frame)
        style_wrap.pack(fill=tk.X)
        style_canvas = tk.Canvas(style_wrap, height=210, bg=SURFACE,
                                 highlightthickness=1, highlightbackground=LINE)
        style_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        style_scroll = ttk.Scrollbar(style_wrap, orient=tk.VERTICAL,
                                     command=style_canvas.yview)
        style_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        style_canvas.config(yscrollcommand=style_scroll.set)
        self._style_list = tk.Frame(style_canvas, bg=LINE)
        style_win = style_canvas.create_window((0, 0), window=self._style_list, anchor=tk.NW)
        style_canvas.bind("<Configure>", lambda e: style_canvas.itemconfig(style_win, width=e.width))
        self._style_list.bind("<Configure>", lambda _e: style_canvas.config(
            scrollregion=style_canvas.bbox("all")))

        _style_file = ROOT / "config" / "style_presets.json"
        if _style_file.is_file():
            try:
                loaded = json.loads(_style_file.read_text(encoding="utf-8"))
                STYLE_PRESETS[1:] = [
                    (t, t) for item in loaded
                    if (t := (item.get("text") or "").strip())
                ]
            except Exception:
                pass
        self._rebuild_style_list()

        custom_row = ttk.Frame(style_frame)
        custom_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(custom_row, text="長文を追加:").pack(side=tk.LEFT, padx=(0, 6))
        self.style_custom = tk.Entry(custom_row, font=(FONT, 9))
        self.style_custom.pack(side=tk.LEFT, fill=tk.X, expand=True)

        def _save_custom_styles():
            try:
                saved = [{"label": t, "text": t} for _l, t in STYLE_PRESETS[1:]]
                _style_file.parent.mkdir(parents=True, exist_ok=True)
                _style_file.write_text(json.dumps(saved, ensure_ascii=False),
                                       encoding="utf-8")
            except Exception:
                pass

        def _add_style_preset():
            text = self.style_custom.get().strip()
            if not text:
                return
            STYLE_PRESETS.append((text, text))
            _save_custom_styles()
            self.style_custom.delete(0, tk.END)
            self.style_idx = len(STYLE_PRESETS) - 1
            self._rebuild_style_list()

        def _delete_style_preset():
            if self.style_idx == 0:
                messagebox.showinfo("話し方", "「標準」は削除できません。")
                return
            STYLE_PRESETS.pop(self.style_idx)
            _save_custom_styles()
            self.style_idx = min(self.style_idx, len(STYLE_PRESETS) - 1)
            self._rebuild_style_list()

        tk.Button(custom_row, text="追加", relief=tk.FLAT, padx=10, pady=4,
                  command=_add_style_preset).pack(side=tk.LEFT, padx=(6, 0))
        tk.Button(custom_row, text="削除", relief=tk.FLAT, padx=10, pady=4,
                  command=_delete_style_preset).pack(side=tk.LEFT, padx=(4, 0))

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
                self._schedule_save()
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
        ttk.Label(
            voice_frame,
            text="※ 音量以外（声の高さ・話す速さ）を変更すると、特にCPU合成時にプツプツ音や声の破綻が起きる場合があります。",
            foreground=MUTED,
            font=(FONT, 8),
        ).pack(anchor=tk.W, pady=(4, 0))

        ttk.Label(settings,
                  text="DeNA Irodori-TTS / DeNA Parakeet / irodori-cpu 使用（MIT / CC BY 4.0 / Apache-2.0）作者: のん (@nozomi_nonbiri)",
                  foreground=MUTED, font=(FONT, 8)).pack(side=tk.BOTTOM, anchor=tk.W, pady=(10, 0))

        ## マイクレベルと発話検出
        vad_frame = ttk.LabelFrame(main, text="マイクレベルと発話検出", padding=6)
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
                self._schedule_save()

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

        ## 開始・停止・状態表示
        btn_frame = ttk.Frame(main)
        btn_frame.pack(fill=tk.X, pady=(0, 6))
        btn_frame.columnconfigure(4, weight=1)
        self.start_btn = tk.Button(
            btn_frame, text="開始", bg="#2e7d32", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, width=7, pady=6,
            command=self._on_start)
        self.start_btn.grid(row=0, column=0, sticky="ns", padx=(0, 6))
        self.stop_btn = tk.Button(
            btn_frame, text="停止", bg="#c62828", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, width=7, pady=6,
            state=tk.DISABLED, command=self._on_stop)
        self.stop_btn.grid(row=0, column=1, sticky="ns", padx=(0, 6))
        self.test_btn = tk.Button(
            btn_frame, text="テスト発声", bg="#1565c0", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, width=10, pady=6,
            state=tk.DISABLED, command=self._on_test)
        self.test_btn.grid(row=0, column=2, sticky="ns", padx=(0, 6))
        self.muted = False
        self.mute_btn = tk.Button(
            btn_frame, text="ミュート", bg="#555555", fg="white",
            font=(FONT, 10, "bold"), relief=tk.FLAT, width=9, pady=6,
            command=self._on_mute)
        self.mute_btn.grid(row=0, column=3, sticky="ns", padx=(0, 8))
        self.status_box = tk.Frame(btn_frame, bg="#2b2e36", height=36,
                                   highlightthickness=1,
                                   highlightbackground="#8a8f98")
        self.status_box.grid(row=0, column=4, sticky="nsew")
        self.status_box.pack_propagate(False)
        self.status_lbl = tk.Label(self.status_box, text="● 未開始",
                                   bg="#2b2e36", fg="#9e9e9e",
                                   font=(FONT, 11, "bold"))
        self.status_lbl.pack(expand=True)

        ## 辞書・連携タブの中身
        dict_frame = ttk.LabelFrame(extra, text="辞書設定（固有名詞・置き換え・読み方）", padding=10)
        dict_frame.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(
            dict_frame,
            text="※ いずれのファイルも、先頭に「#」が付いている行はメモ扱いで無効になります。有効にする行は先頭の「#」を外してください。",
            foreground=WARN, font=(FONT, 8), wraplength=600, justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 8))

        def _dict_row(title, desc, btn_text, btn_bg, cmd):
            row = ttk.Frame(dict_frame)
            row.pack(fill=tk.X, pady=4)
            tk.Button(row, text=btn_text, bg=btn_bg, fg="white",
                      font=(FONT, 9, "bold"), relief=tk.FLAT, width=16, pady=4,
                      command=cmd).pack(side=tk.LEFT, padx=(0, 10))
            info = ttk.Frame(row)
            info.pack(side=tk.LEFT, fill=tk.X, expand=True)
            ttk.Label(info, text=title, font=(FONT, 9, "bold")).pack(anchor=tk.W)
            ttk.Label(info, text=desc, foreground=MUTED, font=(FONT, 8),
                      wraplength=460, justify=tk.LEFT).pack(anchor=tk.W)

        _dict_row(
            "固有名詞（hotwords.txt）",
            "音声認識の段階で出やすくする単語を1行1語で登録（保存後、停止→開始で反映）",
            "固有名詞を開く", "#6a4c93", self._open_hotwords,
        )
        _dict_row(
            "置き換え辞書（replace.txt）",
            "固定の誤変換を修正（例: 金巻紙=黄巻紙）。ログ・VRCチャット・音声すべてに即反映",
            "置き換え辞書を開く", "#455a64", self._open_replace_dict,
        )
        _dict_row(
            "読み（フリガナ）辞書（reading.txt）",
            "音声の読み方だけ変更（例: 黄巻紙=きまきがみ）。VRCチャット表示は元の表記のまま即反映",
            "読み辞書を開く", "#2e7d32", self._open_reading_dict,
        )

        vrc_frame = ttk.LabelFrame(extra, text="VRChat 連携（OSC）", padding=10)
        vrc_frame.pack(fill=tk.X, pady=(0, 10))
        def _on_vrc_toggle():
            self._vrc_osc_on = bool(self.vrc_osc_var.get())
            self._vrc_typing_on = bool(self.vrc_typing_var.get())
            self._schedule_save()
        cb_opts = dict(bg=BG, fg=INK, selectcolor=SURFACE,
                       activebackground=BG, activeforeground=INK,
                       highlightthickness=0, font=(FONT, 9))
        tk.Checkbutton(
            vrc_frame,
            text="VRChatチャットボックスに認識テキストを表示する（UDP 127.0.0.1:9000）",
            variable=self.vrc_osc_var,
            command=_on_vrc_toggle, **cb_opts,
        ).pack(anchor=tk.W)
        tk.Checkbutton(
            vrc_frame,
            text="話し始めに頭上へ「入力中（...）」も表示する（/chatbox/typing）",
            variable=self.vrc_typing_var,
            command=_on_vrc_toggle, **cb_opts,
        ).pack(anchor=tk.W, padx=(18, 0), pady=(3, 0))
        ttk.Label(
            vrc_frame,
            text="※ VRChat 内のラジアルメニュー → Options → OSC → Enabled をオンにして使用してください。",
            foreground=MUTED, font=(FONT, 8),
        ).pack(anchor=tk.W, pady=(4, 0))

        ## チャット読み上げ（BOTTOM固定でレイアウト縮小時の潰れを防ぐ）
        chat_row = ttk.Frame(main)
        chat_row.pack(side=tk.BOTTOM, fill=tk.X, pady=(6, 0))
        ttk.Label(chat_row, text="チャット読み上げ:").pack(side=tk.LEFT, padx=(0, 6))
        self.chat_entry = tk.Entry(chat_row, bg=SURFACE, fg=INK,
                                   insertbackground="white", font=(FONT, 9))
        self.chat_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6), ipady=3)
        self.chat_entry.bind("<Return>", lambda _e: self._on_send_chat())
        self.chat_send_btn = tk.Button(
            chat_row, text="送信", bg="#1565c0", fg="white",
            font=(FONT, 9, "bold"), relief=tk.FLAT, padx=14, pady=3,
            command=self._on_send_chat)
        self.chat_send_btn.pack(side=tk.LEFT)

        ## ログ
        log_frame = ttk.LabelFrame(main, text="リアルタイムログ", padding=5)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_box = scrolledtext.ScrolledText(
            log_frame, bg=SURFACE, fg=DARK_TEXT, font=(MONO, 9),
            insertbackground="white", height=11, wrap=tk.WORD)
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _refresh_devices(self):
        # Steam Link接続後など、起動後に増えた機器を取り直す。
        selected = (self._device_key(self.inputs, self.in_combo),
                    self._device_key(self.outputs, self.out_combo))
        if not self.running and not self.loading:
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass
        self.inputs, self.outputs = self._devices()
        for combo, items, saved in ((self.in_combo, self.inputs, selected[0]),
                                    (self.out_combo, self.outputs, selected[1])):
            combo.config(values=[label for _i, label, _k in items])
            for i, (_dev_id, label, dev_key) in enumerate(items):
                if saved in (dev_key, label) or saved.startswith(label + " ("):
                    combo.current(i)
                    break
            else:
                if items:
                    combo.current(0)
        self._log(f"[デバイス] 更新 入力{len(self.inputs)}件 "
                  f"出力{len(self.outputs)}件")
        self._schedule_save()

    @staticmethod
    def _select_default(items, combo, default_id):
        if not items:
            return
        try:
            default_name = sd.query_devices(default_id)["name"]
        except Exception:
            default_name = None
        for i, (dev_id, label, _key) in enumerate(items):
            if dev_id == default_id or label == default_name:
                combo.current(i)
                return
        combo.current(0)

    ## 話し方リストの選択・再描画
    def _select_style(self, idx: int):
        if not 0 <= idx < len(STYLE_PRESETS):
            idx = 0
        self.style_idx = idx
        for i, row in enumerate(self.style_rows):
            on = i == self.style_idx
            row.config(bg="#1565c0" if on else SURFACE,
                       fg="white" if on else DARK_TEXT)
        self._schedule_save()

    def _rebuild_style_list(self):
        for w in self._style_list.winfo_children():
            w.destroy()
        self.style_rows = []
        for idx, (_label, cap) in enumerate(STYLE_PRESETS):
            text = "標準（指定なし）" if idx == 0 else cap
            row = tk.Label(self._style_list, text=text, anchor=tk.W,
                           justify=tk.LEFT, wraplength=580,
                           font=(FONT, 9), padx=8, pady=5, cursor="hand2")
            row.pack(fill=tk.X, pady=(0, 1))
            row.bind("<Button-1>", lambda _e, i=idx: self._select_style(i))
            self.style_rows.append(row)
        self._select_style(self.style_idx)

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
        if combo is self.tts_combo and options[combo.current()][1][0] == "voicevox":
            self._refresh_vv_speakers(silent=True)
        self._update_summary()
        self._schedule_save()

    def _on_vv_speaker_combo(self, _event=None):
        i = self.vv_combo.current()
        if 0 <= i < len(self.vv_speakers):
            self.vv_speaker_id = self.vv_speakers[i][1]
            self._schedule_save()

    def _refresh_vv_speakers(self, silent: bool = False):
        def _worker():
            try:
                items = VoicevoxClient().list_speakers()
                if items:
                    self.root.after(0, lambda: self._apply_vv_speakers(items))
            except Exception as e:
                if not silent:
                    self._log(f"[VOICEVOX] {e}")
        threading.Thread(target=_worker, daemon=True).start()

    def _apply_vv_speakers(self, items: list[tuple[str, int]]):
        self.vv_speakers = items
        self.vv_combo.config(values=[l for l, _ in items])
        for idx, (_lbl, sid) in enumerate(items):
            if sid == self.vv_speaker_id:
                self.vv_combo.current(idx)
                break
        else:
            self.vv_combo.current(0)
            self.vv_speaker_id = items[0][1]
        self._log(f"[VOICEVOX] 話者 {len(items)}件 を取得しました")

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
        self._schedule_save()

    def _engine_config(self) -> dict:
        return {"asr": ASR_OPTIONS[self.asr_combo.current()][1],
                "tts": TTS_OPTIONS[self.tts_combo.current()][1]}

    @staticmethod
    def _fmt_engine(val) -> str:
        mode, threads = val
        if mode == "gpu":
            return "GPU"
        if mode == "voicevox":
            return "VOICEVOX"
        return f"CPU {threads}スレッド"

    def _update_summary(self):
        cfg = self._engine_config()
        uses_gpu = "gpu" in (cfg["asr"][0], cfg["tts"][0])
        vram = "VRAM使用" if uses_gpu else "VRAM 0"
        summary = (f"音声認識 {self._fmt_engine(cfg['asr'])} / "
                   f"音声合成 {self._fmt_engine(cfg['tts'])}（{vram}）")
        self.summary_lbl.config(text=summary)
        if hasattr(self, "gpu_frame"):
            self.gpu_frame.config(text=f"GPU / VRAMモニター（{summary}）")
        steps_state = "normal" if cfg["tts"][0] == "gpu" else "disabled"
        for rb in getattr(self, "steps_radios", []):
            rb.config(state=steps_state)
        is_vv = cfg["tts"][0] == "voicevox"
        if hasattr(self, "vv_combo"):
            self.vv_combo.config(state="readonly" if is_vv else "disabled")
        if hasattr(self, "vv_refresh_btn"):
            self.vv_refresh_btn.config(state=tk.NORMAL if is_vv else tk.DISABLED)

    ## 話者登録
    def _speaker_names(self) -> list[str]:
        found = {p.stem for p in SPEAKERS_DIR.glob("*.pt")} | {
            p.name.replace(".voice.gguf", "")
            for p in VOICES_DIR.glob("*.voice.gguf")
            if not p.name.startswith("tmp-voice-")}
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
        self._schedule_save()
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
        # speaker_images/ を優先し、speakers/ 内の画像にも対応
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
        for ext in (".png", ".gif"):
            old = SPEAKERS_DIR / f"{name}{ext}"
            if old.is_file():
                old.unlink()
        self._refresh_speaker_tiles()
        self._log(f"[話者] 画像を保存 -> {dest.name}")

    ## 話者名の変更・並び替え・削除・WAV登録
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

    @staticmethod
    def _device_key(items, combo):
        i = combo.current()
        return items[i][2] if 0 <= i < len(items) else combo.get()

    ## 開始と読み込み
    def _on_start(self):
        if self.running or self.loading:
            return
        self._save_settings()
        preset = self._engine_config()
        if preset["tts"][0] != "voicevox" and not self.spk_var.get():
            messagebox.showwarning("話者が未登録",
                                   "「+ WAVを登録」から話者プロフィールを追加してください。")
            return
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
        self._log(f"[デバイス] 入力={self._device_key(self.inputs, self.in_combo)} "
                  f"出力={self._device_key(self.outputs, self.out_combo)}")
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
            n_rep = self.replace_dict.reload()
            if n_rep:
                self._log(f"[置き換え辞書] {n_rep}件 読み込み")
            n_read = self.reading_dict.reload()
            if n_read:
                self._log(f"[読み辞書] {n_read}件 読み込み")
            tts_key = (tts_mode, tts_threads, int(self.steps_var.get()),
                       self.vv_speaker_id if tts_mode == "voicevox" else speaker)
            if self.tts_key != tts_key:
                self._close_tts()
                if tts_mode == "voicevox":
                    vv = VoicevoxClient()
                    items = vv.list_speakers()
                    if items:
                        self.root.after(0, lambda it=items: self._apply_vv_speakers(it))
                    self.tts_vv = vv
                    vv_name = next((l for l, sid in items if sid == self.vv_speaker_id),
                                   f"ID={self.vv_speaker_id}")
                    self._log(f"[VOICEVOX] 接続OK（{vv_name} / 利用規約に従いクレジット表記を行ってください）")
                    t0 = time.perf_counter()
                    vv.synthesize_48k("あ", self.vv_speaker_id)
                    self._log(f"[音声合成] ウォームアップ {(time.perf_counter()-t0)*1000:.0f}ms")
                elif tts_mode == "cpu":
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
                    style_cap = STYLE_PRESETS[self.style_idx][1] or None
                    t0 = time.perf_counter()
                    for _ in range(2):
                        self.tts_gpu.synthesize_speaker(
                            "ウォームアップです。", speaker, style_caption=style_cap)
                    self._log(f"[音声合成] ウォームアップ {(time.perf_counter()-t0)*1000:.0f}ms")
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
        self.tts_vv = None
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

        ## 音声再生（WASAPIはTkinterメインスレッドで開始してCOM競合を避ける）
        from collections import deque
        out_info = sd.query_devices(out_dev, "output")
        out_ch = 2 if int(out_info.get("max_output_channels", 1)) >= 2 else 1
        buf_q: deque[np.ndarray] = deque()
        buf_lock = threading.Lock()
        cur = [np.zeros(0, dtype=np.float32)]

        def out_cb(outdata, frames, _time_info, _status):
            filled = 0
            with buf_lock:
                while filled < frames:
                    if len(cur[0]) == 0:
                        if not buf_q:
                            break
                        cur[0] = buf_q.popleft()
                    take = min(frames - filled, len(cur[0]))
                    seg = cur[0][:take]
                    cur[0] = cur[0][take:]
                    if out_ch == 2:
                        outdata[filled:filled + take, 0] = seg
                        outdata[filled:filled + take, 1] = seg
                    else:
                        outdata[filled:filled + take, 0] = seg
                    filled += take
            if filled < frames:
                outdata[filled:] = 0.0

        self.out_stream = sd.OutputStream(
            device=out_dev, samplerate=out_sr, channels=out_ch,
            dtype="float32", callback=out_cb)
        self.out_stream.start()

        def playback():
            while not self.stop_event.is_set():
                try:
                    a48 = self.play_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    arr = _apply_pitch_speed(a48, self._pitch_semi,
                                             self._speed, out_sr)
                    arr = arr * (10 ** (self._out_gain_db / 20))
                    arr = np.clip(arr, -1.0, 1.0).astype(np.float32)
                    if len(arr):
                        with buf_lock:
                            buf_q.append(arr)
                except Exception as e:
                    self._log(f"[再生エラー] {e}")

        ## 音声認識・合成スレッド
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
                    if _clean(text):
                        replaced = self.replace_dict.apply(text)
                        if replaced != text:
                            self._log(f"[置き換え] 「{text}」→「{replaced}」")
                            text = replaced
                        if self._vrc_osc_on:
                            try:
                                send_vrc_chatbox(text)
                                if self._vrc_typing_on:
                                    send_vrc_typing(False)
                            except Exception as e:
                                self._log(f"[OSC送信エラー] {e}")
                        speak_text = self.reading_dict.apply(text)
                        if speak_text != text:
                            self._log(f"[読み変換] 「{text}」→ 読み「{speak_text}」")
                        self._speak(speak_text, end_t, asr_ms)
                    else:
                        if self._vrc_osc_on and self._vrc_typing_on:
                            try:
                                send_vrc_typing(False)
                            except Exception:
                                pass
                except Exception as e:
                    self._log(f"[認識エラー] {e}")

        threading.Thread(target=playback, daemon=True).start()
        threading.Thread(target=infer, daemon=True).start()

        state = {"in_speech": False, "frames": [], "pre": [], "silence": 0,
                 "last_voice": 0.0}
        min_frames = int(200 // frame_ms)
        max_frames = int(5000 // frame_ms)

        in_info = sd.query_devices(in_dev, "input")
        in_ch = 2 if int(in_info.get("max_input_channels", 1)) >= 2 else 1
        in_buf = [np.zeros(0, dtype=np.float32)]

        ## マイク入力と無音判定（VAD）
        def _process_frame(mono: np.ndarray):
            rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
            self.current_rms = rms
            max_sil = max(1, self._silence_ms // frame_ms)
            if rms >= self._thresh:
                state["last_voice"] = time.perf_counter()
                if not state["in_speech"]:
                    state["in_speech"] = True
                    self.is_speaking = True
                    state["frames"] = list(state["pre"])
                    if self._vrc_osc_on and self._vrc_typing_on:
                        try:
                            send_vrc_typing(True)
                        except Exception:
                            pass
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
                    elif self._vrc_osc_on and self._vrc_typing_on:
                        try:
                            send_vrc_typing(False)
                        except Exception:
                            pass
                    state["in_speech"] = False
                    self.is_speaking = False
                    state["frames"] = []
                    state["silence"] = 0
            else:
                self.is_speaking = False
                state["pre"].append(mono)
                if len(state["pre"]) > 13:  # 260msプリロール
                    state["pre"].pop(0)

        def callback(indata, frames, time_info, status):
            if self.muted:
                self.current_rms = 0.0
                self.is_speaking = False
                in_buf[0] = np.zeros(0, dtype=np.float32)
                return
            chunk = (indata.mean(axis=1).astype(np.float32)
                     if in_ch > 1 else indata[:, 0].copy())
            buf = np.concatenate([in_buf[0], chunk]) if len(in_buf[0]) else chunk
            pos = 0
            while pos + frame_len <= len(buf):
                _process_frame(buf[pos:pos + frame_len].copy())
                pos += frame_len
            in_buf[0] = buf[pos:].copy() if pos < len(buf) else np.zeros(0, dtype=np.float32)

        self.in_stream = sd.InputStream(
            device=in_dev, samplerate=in_sr, channels=in_ch, dtype="float32",
            callback=callback)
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
        style_text = STYLE_PRESETS[self.style_idx][1] if 0 <= self.style_idx < len(STYLE_PRESETS) else ""
        for i, clause in enumerate(clauses):
            try:
                if self.tts_vv is not None:
                    t0 = time.perf_counter()
                    arr = self.tts_vv.synthesize_48k(clause, self.vv_speaker_id)
                    if len(arr):
                        self.play_queue.put(arr)
                    first_ms = total_ms = (time.perf_counter() - t0) * 1000
                elif self.tts_cpu is not None:
                    first_ms, total_ms = self.tts_cpu.synthesize(
                        clause, lambda a: self.play_queue.put(a),
                        style=style_text)
                else:
                    t0 = time.perf_counter()
                    res = self.tts_gpu.synthesize_speaker(
                        clause, self.spk_var.get(),
                        style_caption=style_text or None)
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

    ## 辞書・ミュート・テスト発声・チャット送信・停止
    def _open_hotwords(self):
        hw = ROOT / "config" / "hotwords.txt"
        hw.parent.mkdir(parents=True, exist_ok=True)
        if not hw.is_file():
            example = ROOT / "config" / "hotwords.example.txt"
            if example.is_file():
                shutil.copyfile(example, hw)
            else:
                hw.write_text("# 1行に1語、固有名詞を登録\n", encoding="utf-8")
        try:
            os.startfile(str(hw))
        except Exception as e:
            messagebox.showerror("単語登録", f"開けませんでした: {e}")
            return
        self._log("[単語登録] hotwords.txt を開きました。保存後、停止→開始で反映されます")

    def _open_replace_dict(self):
        rp = ROOT / "config" / "replace.txt"
        rp.parent.mkdir(parents=True, exist_ok=True)
        if not rp.is_file():
            rp.write_text(DEFAULT_REPLACE_TEMPLATE, encoding="utf-8")
        try:
            os.startfile(str(rp))
        except Exception as e:
            messagebox.showerror("置き換え辞書", f"開けませんでした: {e}")
            return
        self._log("[置き換え辞書] replace.txt を開きました。保存すると自動で反映されます")

    def _open_reading_dict(self):
        rp = ROOT / "config" / "reading.txt"
        rp.parent.mkdir(parents=True, exist_ok=True)
        if not rp.is_file():
            rp.write_text(DEFAULT_READING_TEMPLATE, encoding="utf-8")
        try:
            os.startfile(str(rp))
        except Exception as e:
            messagebox.showerror("読み辞書", f"開けませんでした: {e}")
            return
        self._log("[読み辞書] reading.txt を開きました。保存すると自動で反映されます")

    def _on_mute(self):
        self.muted = not self.muted
        self.mute_btn.config(text="ミュート解除" if self.muted else "ミュート",
                             bg="#c62828" if self.muted else "#555555")
        self._log("[ミュート] " + ("オン" if self.muted else "オフ"))
        if self.running:
            self._status("ミュート中" if self.muted else "動作中",
                         "#c62828" if self.muted else "#81c784")

    def _on_test(self):
        if not self.running:
            return
        self._log("[テスト発声] 現在の音声合成設定でテスト再生します")
        threading.Thread(
            target=lambda: self._speak("こんにちは、ボイスチェンジャーのテストです。", None, 0.0),
            daemon=True,
        ).start()

    def _on_send_chat(self):
        raw_text = self.chat_entry.get().strip()
        if not raw_text:
            return
        if not self.running:
            self._log("[チャット] 先に「開始」を押してください")
            return
        self.chat_entry.delete(0, tk.END)
        def _run():
            text = self.replace_dict.apply(raw_text)
            if self._vrc_osc_on:
                try:
                    send_vrc_chatbox(text)
                except Exception as e:
                    self._log(f"[OSC送信エラー] {e}")
            speak_text = self.reading_dict.apply(text)
            if speak_text != text:
                self._log(f"[チャット] 「{text}」→ 読み「{speak_text}」")
            self._speak(speak_text, None, 0.0)
        threading.Thread(target=_run, daemon=True).start()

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
        if self.out_stream is not None:
            try:
                self.out_stream.stop()
                self.out_stream.close()
            except Exception:
                pass
            self.out_stream = None
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self.test_btn.config(state=tk.DISABLED)
        if self._vrc_osc_on and self._vrc_typing_on:
            try:
                send_vrc_typing(False)
            except Exception:
                pass
        self._status("停止中", WARN)
        self._save_settings()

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

    def _schedule_save(self):
        if not hasattr(self, "style_custom"):
            return
        job = getattr(self, "_save_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
        self._save_job = self.root.after(500, self._save_settings)

    def _save_settings(self):
        self._save_job = None
        if not hasattr(self, "style_custom"):
            return
        try:
            data = {
                "speaker": self.spk_var.get(),
                "preset": self.preset_combo.current(),
                "asr": self.asr_combo.current(),
                "tts": self.tts_combo.current(),
                "steps": self.steps_var.get(),
                "input": self._device_key(self.inputs, self.in_combo),
                "output": self._device_key(self.outputs, self.out_combo),
                "style_idx": self.style_idx,
                "style_text": (STYLE_PRESETS[self.style_idx][1]
                               if 0 <= self.style_idx < len(STYLE_PRESETS)
                               else ""),
                "style_custom": self.style_custom.get(),
                "pitch": self._voice_sliders['pitch'].get(),
                "speed": self._voice_sliders['speed'].get(),
                "gain": self._voice_sliders['gain'].get(),
                "thresh": self._vad_sliders['thresh'].get(),
                "silence": int(self._vad_sliders['silence'].get()),
                "vrc_osc": bool(self.vrc_osc_var.get()),
                "vrc_typing": bool(self.vrc_typing_var.get()),
                "vv_speaker_id": int(self.vv_speaker_id),
            }
            path = self._settings_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(path)
        except Exception as e:
            self._log(f"[設定] 保存に失敗しました: {e}")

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
            for combo, items, key in ((self.in_combo, self.inputs, "input"),
                                      (self.out_combo, self.outputs, "output")):
                saved = re.sub(r"^\[\d+\]\s*", "", str(d.get(key) or ""))
                for i, (_dev_id, label, dev_key) in enumerate(items):
                    if saved in (dev_key, label) or saved.startswith(label + " ("):
                        combo.current(i)
                        break
            style_texts = [cap for _label, cap in STYLE_PRESETS]
            if d.get("style_text") in style_texts:
                self._select_style(style_texts.index(d["style_text"]))
            elif "style_idx" in d and isinstance(d["style_idx"], int):
                self._select_style(d["style_idx"])
            elif d.get("style_sel"):
                self._select_style(int(d["style_sel"][0]))
            if d.get("style_custom"):
                self.style_custom.insert(0, d["style_custom"])
            self._pitch_semi = min(6.0, max(-6.0, float(d.get("pitch", 0.0))))
            self._speed = min(1.4, max(0.7, float(d.get("speed", 1.0))))
            self._out_gain_db = min(12.0, max(-12.0, float(d.get("gain", 0.0))))
            for key, v in (("pitch", self._pitch_semi),
                           ("speed", self._speed),
                           ("gain", self._out_gain_db)):
                if key in self._voice_sliders:
                    self._voice_sliders[key].set(v)
            self._thresh = min(0.050, max(0.001, float(d.get("thresh", 0.010))))
            self._silence_ms = min(500, max(140, int(d.get("silence", 220))))
            if "thresh" in self._vad_sliders:
                self._vad_sliders["thresh"].set(self._thresh)
            if "silence" in self._vad_sliders:
                self._vad_sliders["silence"].set(self._silence_ms)
            self.vrc_osc_var.set(bool(d.get("vrc_osc", False)))
            self.vrc_typing_var.set(bool(d.get("vrc_typing", True)))
            self._vrc_osc_on = bool(self.vrc_osc_var.get())
            self._vrc_typing_on = bool(self.vrc_typing_var.get())
            if isinstance(d.get("vv_speaker_id"), int):
                self.vv_speaker_id = int(d["vv_speaker_id"])
            self._update_summary()
        except Exception as e:
            self._log(f"[設定] 読み込みに失敗しました: {e}")

    def _on_close(self):
        job = getattr(self, "_save_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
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
