## CPU音声合成
"""外部プログラムとGGUFモデルで合成する。VRAMは使わない。

既定の配置は bin/、models/、voices/。場所を変える場合は
IRODORI_VC_ROOT などの環境変数で指定する。導入は
scripts/download_cpu_tts.py を使う。
"""

from __future__ import annotations

import base64
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

## 配置場所
APP_DIR = Path(__file__).resolve().parents[2]      # リポジトリルート
ROOT = Path(os.environ.get("IRODORI_VC_ROOT", APP_DIR))


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


WORKER_EXE = _env_path("IRODORI_VC_WORKER_EXE",
                       ROOT / "bin" / "irodori-cpu-worker.exe")
MODEL_DIR = _env_path("IRODORI_VC_MODEL_DIR", ROOT / "models")
VOICES_DIR = _env_path("IRODORI_VC_VOICES_DIR", ROOT / "voices")


## workerへ渡すパス
def _worker_path(path: Path) -> str:
    # workerはUTF-8のパスを従来方式で開くため、日本語を含む絶対パスを
    # 開けない。ROOT配下なら相対パスにして渡す（cwd=ROOTで起動する）
    try:
        return str(Path(path).resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


## 声ファイル作成
def create_voice_file(wav_file: str | Path, name: str) -> Path:
    """参照WAVからCPU用声ファイル（voices/<name>.voice.gguf）を作る。

    CPU用プログラムが無い場合は FileNotFoundError、作成失敗は
    RuntimeError（stderr末尾付き）を送出する。
    """
    if not WORKER_EXE.is_file():
        raise FileNotFoundError(f"CPU用プログラムが見つかりません: {WORKER_EXE}")
    voice_file = VOICES_DIR / f"{name}.voice.gguf"
    voice_file.parent.mkdir(parents=True, exist_ok=True)
    model = find_model_gguf()
    if model is None:
        raise RuntimeError(f"モデルファイルが見つかりません: {MODEL_DIR}")
    env = dict(os.environ, SPEECH_MODEL_DIR=str(MODEL_DIR),
               SPEECH_NO_UPDATE_CHECK="1", NO_COLOR="1")
    ## 日本語ファイル名のままではworkerが開けないため、英字の一時名で渡す
    with tempfile.TemporaryDirectory(dir=voice_file.parent,
                                     prefix="tmp-voice-") as tmp:
        tmp_dir = Path(tmp)
        ref_tmp = tmp_dir / "ref.wav"
        out_tmp = tmp_dir / "out.voice.gguf"
        # 長い参照音声は先頭30秒に切り取る（上限120秒のため）
        try:
            import soundfile as sf
            info = sf.info(str(wav_file))
            if info.duration > 30:
                data, sr = sf.read(str(wav_file),
                                   frames=int(30 * info.samplerate))
                sf.write(str(ref_tmp), data, sr)
            else:
                shutil.copyfile(wav_file, ref_tmp)
        except Exception:
            shutil.copyfile(wav_file, ref_tmp)
        p = subprocess.run([str(WORKER_EXE), "voice", _worker_path(model),
                            _worker_path(ref_tmp), _worker_path(out_tmp)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900, env=env,
                           cwd=str(ROOT))
        if p.returncode == 0 and out_tmp.is_file():
            shutil.move(str(out_tmp), str(voice_file))
            return voice_file
        raise RuntimeError((p.stderr or p.stdout or "")[:500])


## モデル検索
def find_model_gguf() -> Path | None:
    if not MODEL_DIR.is_dir():
        return None
    ggufs = [g for g in MODEL_DIR.rglob("*.gguf") if "voice" not in g.name.lower()]
    if not ggufs:
        return None
    pdd = [g for g in ggufs if "PDD-4step" in g.name]
    if pdd:
        return max(pdd, key=lambda p: p.stat().st_size)
    return max(ggufs, key=lambda p: p.stat().st_size)


## 合成プログラムとの通信
class CpuTtsWorker:
    """合成プログラムを常駐させ、JSON Linesでやり取りする。"""

    def __init__(self, threads: int, log=print, speaker: str = ""):
        self.log = log
        model = find_model_gguf()
        if not WORKER_EXE.is_file():
            raise RuntimeError(f"CPU用プログラムが見つかりません: {WORKER_EXE}")
        if model is None:
            raise RuntimeError(f"モデルファイルが見つかりません: {MODEL_DIR}")
        self.speaker = speaker
        self.voice_file = VOICES_DIR / f"{speaker}.voice.gguf"
        self._voice_tmp: Path | None = None
        voice_name = self._ensure_voice()
        cmd = [str(WORKER_EXE), "worker", _worker_path(model),
               "--threads", str(threads), "--precision", "int8"]
        if voice_name:
            ## 日本語ファイル名のままではworkerが開けないため英字の一時名で渡す
            fd, tmp_name = tempfile.mkstemp(dir=VOICES_DIR,
                                            prefix="tmp-voice-",
                                            suffix=".voice.gguf")
            os.close(fd)
            self._voice_tmp = Path(tmp_name)
            shutil.copyfile(self.voice_file, self._voice_tmp)
            cmd += ["--add-voice",
                    f"{voice_name}={_worker_path(self._voice_tmp)}"]
        self.voice = voice_name or "none"
        env = dict(os.environ, SPEECH_MODEL_DIR=str(MODEL_DIR),
                   SPEECH_NO_UPDATE_CHECK="1", NO_COLOR="1")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, cwd=str(ROOT))
        self.lines: queue.Queue = queue.Queue()
        self.stderr_tail: list[str] = []
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()
        ready = self._wait(lambda m: m.get("type") in ("ready", "fatal"), 120)
        if ready.get("type") != "ready":
            raise RuntimeError(f"CPU用プログラム起動失敗: {ready} / {self.stderr_tail[-3:]}")
        self.sample_rate = int((ready.get("model") or {}).get("sample_rate") or 48000)
        self._seq = 0
        self._lock = threading.Lock()

    ## 声ファイルの確認
    def _ensure_voice(self) -> str | None:
        if not self.speaker:
            return None
        if self.voice_file.is_file():
            return "speaker"  # worker内の声名は英字に固定する
        ref = None
        out_dir = _env_path("IRODORI_VC_OUTPUTS_DIR", ROOT / "outputs")
        if out_dir.is_dir():
            hits = sorted(out_dir.rglob(f"{self.speaker}_ref*.wav"))
            ref = hits[0] if hits else None
        if WORKER_EXE.is_file() and ref is not None:
            self.voice_file.parent.mkdir(parents=True, exist_ok=True)
            self.log("[声] 声ファイルを作成中...")
            try:
                create_voice_file(ref, self.speaker)
                self.log("[声] 作成完了")
                return "speaker"  # worker内の声名は英字に固定する
            except Exception as e:
                self.log(f"[声] 作成失敗、声なしで続行: {e}")
        else:
            self.log(f"[声] {self.speaker} の声ファイルなし（声なしで合成。"
                     "WAV登録で作成できます）")
        return None

    def _pump_out(self):
        for raw in self.proc.stdout:
            try:
                self.lines.put(json.loads(raw.decode("utf-8")))
            except Exception:
                pass

    def _pump_err(self):
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            self.stderr_tail.append(line)
            self.stderr_tail = self.stderr_tail[-50:]
            if line:
                self.log(f"[CPU合成] {line}")

    def _wait(self, pred, timeout):
        deadline = time.perf_counter() + timeout
        while True:
            remain = deadline - time.perf_counter()
            if remain <= 0:
                raise TimeoutError(f"CPU用プログラム応答なし / {self.stderr_tail[-3:]}")
            msg = self.lines.get(timeout=remain)
            if pred(msg):
                return msg

    ## 合成実行
    def synthesize(self, text: str, on_chunk, style: str = "") -> tuple[float, float]:
        """on_chunk(float32配列) を順に呼ぶ。(初音ms, 全体ms) を返す。"""
        with self._lock:
            self._seq += 1
            rid = f"r{self._seq}"
            req = {"type": "synthesize", "id": rid, "text": text,
                   "voice": self.voice, "seed": 42, "steps": 4}
            if style:
                req["instructions"] = style
            t0 = time.perf_counter()
            self.proc.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
            first_ms = None
            while True:
                msg = self.lines.get(timeout=120)
                if msg.get("id") != rid:
                    continue
                if msg.get("type") == "chunk":
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
                    pcm = np.frombuffer(base64.b64decode(msg.get("pcm") or ""),
                                        dtype=np.int16).astype(np.float32) / 32768.0
                    if len(pcm):
                        on_chunk(pcm)
                elif msg.get("type") == "end":
                    return first_ms or 0.0, (time.perf_counter() - t0) * 1000
                elif msg.get("type") in ("error", "cancelled"):
                    raise RuntimeError(f"CPU用プログラムエラー: {msg}")

    def synthesize_array(self, text: str):
        """全文を合成して (float32配列, 初音ms, 全体ms) を返す。"""
        chunks: list = []
        first_ms, total_ms = self.synthesize(text, chunks.append)
        arr = (np.concatenate(chunks) if chunks
               else np.zeros(0, dtype=np.float32))
        return arr, first_ms, total_ms

    ## 終了処理
    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
        if self._voice_tmp is not None:
            self._voice_tmp.unlink(missing_ok=True)
            self._voice_tmp = None
