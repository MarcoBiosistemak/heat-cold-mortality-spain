"""Logging, atomic I/O, chunk manifests, HTTP downloads with retries, timers."""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

LOG = logging.getLogger("heatmort")


def setup_logging(level: str = "INFO", logfile: str | Path | None = None) -> logging.Logger:
    root = logging.getLogger("heatmort")
    if root.handlers:
        root.setLevel(level)
        return root
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    root.addHandler(h)
    if logfile:
        Path(logfile).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        root.addHandler(fh)
    root.setLevel(level)
    root.propagate = False
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"heatmort.{name}")


@contextlib.contextmanager
def timer(label: str, log: logging.Logger | None = None):
    t0 = time.time()
    yield
    (log or LOG).info("%s done in %.1f s", label, time.time() - t0)


def atomic_write_parquet(df: pd.DataFrame, path: str | Path, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False, compression=kw.pop("compression", "zstd"), **kw)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def atomic_write_text(text: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
    return path


def write_json(obj: Any, path: str | Path) -> Path:
    return atomic_write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), path)


def read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


class Manifest:
    """A small JSON ledger of completed chunks (one file per download family, not one per chunk).

    Lets downloads/aggregations resume: ``if m.done(key): skip``; ``m.mark(key, **info)``.
    Writes are atomic and re-read before each update, so array tasks writing different keys
    rarely collide; a lock file serialises concurrent writers on the same node/filesystem.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> dict:
        return read_json(self.path, {}) or {}

    def done(self, key: str) -> bool:
        return key in self._load()

    def get(self, key: str) -> dict | None:
        return self._load().get(key)

    def keys(self) -> list[str]:
        return list(self._load().keys())

    def mark(self, key: str, **info) -> None:
        lock = self.path.with_suffix(".lock")
        for _ in range(600):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                break
            except FileExistsError:
                if time.time() - lock.stat().st_mtime > 120:
                    with contextlib.suppress(FileNotFoundError):
                        lock.unlink()
                time.sleep(0.2)
        try:
            d = self._load()
            d[key] = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **info}
            write_json(d, self.path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                lock.unlink()

    def unmark(self, key: str) -> None:
        d = self._load()
        if d.pop(key, None) is not None:
            write_json(d, self.path)


def http_download(url: str, dest: str | Path, timeout: int = 600, retries: int = 4, wait: float = 30,
                  session=None, min_bytes: int = 1, headers: dict | None = None) -> Path:
    """Stream ``url`` to ``dest`` atomically, following redirects, with retries. Idempotent."""
    import requests

    dest = Path(dest)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    s = session or requests.Session()
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        tmp = dest.with_name("." + dest.name + ".part")
        try:
            with s.get(url, stream=True, timeout=timeout, allow_redirects=True,
                       headers={"User-Agent": "heatmort/0.1 (research)", **(headers or {})}) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            if tmp.stat().st_size < min_bytes:
                raise IOError(f"download too small ({tmp.stat().st_size} bytes)")
            os.replace(tmp, dest)
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            LOG.warning("download %s failed (attempt %d/%d): %s", url, attempt, retries, e)
            with contextlib.suppress(FileNotFoundError):
                tmp.unlink()
            if attempt < retries:
                time.sleep(wait * attempt)
    raise RuntimeError(f"could not download {url}: {last}")


def sha1_of(obj: Any) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def keep_raw(cfg, name: str) -> bool:
    """Keep the raw download of source ``name``? storage.keep_raw (everything) or storage.keep_raw_sources."""
    return bool(cfg.get_path("storage.keep_raw", False)) or name in (cfg.get_path("storage.keep_raw_sources", []) or [])


def remove_path(p: str | Path) -> None:
    p = Path(p)
    if p.is_dir():
        shutil.rmtree(p, ignore_errors=True)
    elif p.exists():
        p.unlink()


def consolidate_parts(parts_dir: str | Path, out_path: str | Path, pattern: str = "*.parquet",
                      delete: bool = True, sort_by: Iterable[str] | None = None) -> pd.DataFrame | None:
    """Merge array-task part files into ONE parquet and delete the parts (file-count discipline)."""
    parts_dir = Path(parts_dir)
    files = sorted(parts_dir.glob(pattern)) if parts_dir.exists() else []
    frames = []
    out_path = Path(out_path)
    if out_path.exists():
        frames.append(pd.read_parquet(out_path))
    frames += [pd.read_parquet(f) for f in files]
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    if sort_by:
        df = df.sort_values(list(sort_by)).reset_index(drop=True)
    atomic_write_parquet(df, out_path)
    if delete:
        for f in files:
            f.unlink()
        with contextlib.suppress(OSError):
            parts_dir.rmdir()
    return df
