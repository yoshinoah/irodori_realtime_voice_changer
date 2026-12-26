## 話者プロファイル管理
"""話者ファイル（.pt / .voice.gguf / 画像 / order.txt）の読み書きを管理する。

GUI（Tkinter）に依存しないため、ファイル操作だけを独立してテストできる。
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path


class SpeakerStore:
    """話者プロファイル・CPU声ファイル・画像・並び順をまとめて扱う。"""

    def __init__(self, speakers_dir: Path, voices_dir: Path, images_dir: Path) -> None:
        self.speakers_dir = Path(speakers_dir)
        self.voices_dir = Path(voices_dir)
        self.images_dir = Path(images_dir)

    @property
    def order_file(self) -> Path:
        return self.speakers_dir / "order.txt"

    @staticmethod
    def sanitize_name(raw: str) -> str:
        return re.sub(r'[\\/:*?"<>|\s]+', "_", (raw or "").strip())

    def list_names(self) -> list[str]:
        """登録済み話者名を order.txt の並び順で返す（tmp-voice- は除外）。"""
        found = {p.stem for p in self.speakers_dir.glob("*.pt")} | {
            p.name.replace(".voice.gguf", "")
            for p in self.voices_dir.glob("*.voice.gguf")
            if not p.name.startswith("tmp-voice-")
        }
        order: list[str] = []
        if self.order_file.is_file():
            order = [
                ln.strip()
                for ln in self.order_file.read_text(encoding="utf-8").splitlines()
                if ln.strip() in found
            ]
        names = order + sorted(found - set(order))
        try:
            self.speakers_dir.mkdir(parents=True, exist_ok=True)
            self.order_file.write_text("\n".join(names) + "\n", encoding="utf-8")
        except OSError:
            pass
        return names

    def image_path(self, name: str) -> Path | None:
        """speaker_images/ を優先し、speakers/ 内の画像にも対応する。"""
        for folder in (self.images_dir, self.speakers_dir):
            for ext in (".png", ".gif"):
                p = folder / f"{name}{ext}"
                if p.is_file():
                    return p
        return None

    def save_image(self, name: str, src_file: str | Path) -> Path:
        """話者画像を speaker_images/ に保存し、旧配置の画像を掃除する。"""
        self.images_dir.mkdir(parents=True, exist_ok=True)
        dest = self.images_dir / f"{name}{Path(src_file).suffix.lower()}"
        shutil.copyfile(src_file, dest)
        for ext in (".png", ".gif"):
            old = self.speakers_dir / f"{name}{ext}"
            if old.is_file():
                old.unlink()
        return dest

    def rename(self, old: str, new_raw: str) -> str:
        """話者名と関連ファイルを一括リネームする。重複時は ValueError。"""
        new = self.sanitize_name(new_raw)
        if not new or new == old:
            return old
        targets = [
            (self.speakers_dir / f"{old}.pt", self.speakers_dir / f"{new}.pt"),
            (self.voices_dir / f"{old}.voice.gguf", self.voices_dir / f"{new}.voice.gguf"),
            (self.images_dir / f"{old}.png", self.images_dir / f"{new}.png"),
            (self.images_dir / f"{old}.gif", self.images_dir / f"{new}.gif"),
            (self.speakers_dir / f"{old}.png", self.speakers_dir / f"{new}.png"),
            (self.speakers_dir / f"{old}.gif", self.speakers_dir / f"{new}.gif"),
        ]
        if any(dst.exists() for _src, dst in targets):
            raise ValueError("その名前は既に使われています。")
        for src, dst in targets:
            if src.is_file():
                src.rename(dst)
        if self.order_file.is_file():
            lines = [
                new if ln.strip() == old else ln.strip()
                for ln in self.order_file.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.order_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return new

    def move(self, name: str, delta: int) -> list[str] | None:
        """話者の並び順を delta 分だけ入れ替えて保存する。"""
        names = self.list_names()
        if name not in names:
            return None
        i = names.index(name)
        j = i + delta
        if j < 0 or j >= len(names):
            return None
        names[i], names[j] = names[j], names[i]
        self.order_file.write_text("\n".join(names) + "\n", encoding="utf-8")
        return names

    def delete(self, name: str) -> None:
        """話者に関連するファイルと order.txt のエントリを削除する。"""
        for path in (
            self.speakers_dir / f"{name}.pt",
            self.voices_dir / f"{name}.voice.gguf",
            self.images_dir / f"{name}.png",
            self.images_dir / f"{name}.gif",
            self.speakers_dir / f"{name}.png",
            self.speakers_dir / f"{name}.gif",
        ):
            if path.is_file():
                path.unlink()
        if self.order_file.is_file():
            lines = [
                ln.strip()
                for ln in self.order_file.read_text(encoding="utf-8").splitlines()
                if ln.strip() and ln.strip() != name
            ]
            self.order_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
