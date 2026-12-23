"""File-count and size accounting. On Atlas-EDR the beegfs chunk-file quota (~20 k files) is the binding
constraint; on Hyperion the quota is 2 TiB and 10 M files per user, so the budget is only a tidiness guard."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .utils import get_logger

log = get_logger("storage")


def scan(root: str | Path, depth: int = 2) -> pd.DataFrame:
    """Files and bytes per sub-directory (aggregated to ``depth`` levels below root)."""
    root = Path(root)
    rows: dict[str, list[int]] = {}
    if not root.exists():
        return pd.DataFrame(columns=["dir", "files", "bytes"])
    for dirpath, _dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        key = str(Path(*rel.parts[:depth])) if rel.parts else "."
        acc = rows.setdefault(key, [0, 0])
        for f in filenames:
            try:
                acc[0] += 1
                acc[1] += os.lstat(os.path.join(dirpath, f)).st_size
            except FileNotFoundError:
                pass
    df = pd.DataFrame([(k, v[0], v[1]) for k, v in rows.items()], columns=["dir", "files", "bytes"])
    return df.sort_values("files", ascending=False).reset_index(drop=True)


def human(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PiB"


def beegfs_quota(path: str | Path = "/scratch") -> str | None:
    """beegfs quota of the user on the file system holding ``path`` (Hyperion: ``--mount=/scratch``;
    Atlas: ``--storagepoolid=1``). None when beegfs-ctl is not installed."""
    if shutil.which("beegfs-ctl") is None:
        return None
    user = os.environ.get("USER") or os.getlogin()
    parts = Path(path).resolve().parts
    mount = "/" + parts[1] if len(parts) > 1 else "/scratch"
    for extra in ([f"--mount={mount}"], ["--storagepoolid=1"], []):
        try:
            out = subprocess.run(["beegfs-ctl", "--getquota", "--uid", user, *extra], capture_output=True, text=True, timeout=60)
        except Exception as e:  # noqa: BLE001
            return f"(beegfs-ctl failed: {e})"
        txt = out.stdout.strip()
        if out.returncode == 0 and user in txt:
            return txt
    return "(beegfs-ctl gave no quota line)"


def report(cfg, extra_roots: list[str | Path] | None = None) -> str:
    root = Path(cfg["paths"]["data_root"])
    df = scan(root)
    total_files, total_bytes = int(df["files"].sum()) if len(df) else 0, int(df["bytes"].sum()) if len(df) else 0
    budget = int(cfg.get_path("storage.max_files", 20000))
    lines = [f"# Storage report for {root}", "",
             f"files: {total_files:,} (budget {budget:,}, {100 * total_files / max(budget, 1):.1f}%)",
             f"size:  {human(total_bytes)}", "", "| dir | files | size |", "|---|---:|---:|"]
    for _, r in df.head(40).iterrows():
        lines.append(f"| {r['dir']} | {int(r['files']):,} | {human(r['bytes'])} |")
    for extra in extra_roots or []:
        e = scan(extra, depth=0)
        if len(e):
            lines.append(f"| {extra} (environment) | {int(e['files'].sum()):,} | {human(e['bytes'].sum())} |")
    q = beegfs_quota(root)
    if q:
        lines += ["", "beegfs quota:", "```", q, "```"]
    if total_files > budget:
        lines.append(f"\n**WARNING: {total_files:,} files exceed the budget of {budget:,}. "
                     "Run `heatmort prune --apply` or raise storage.max_files.**")
    return "\n".join(lines)


def check_budget(cfg, about_to_create: int = 0) -> None:
    """Raise if creating ``about_to_create`` more files would exceed the configured budget."""
    root = Path(cfg["paths"]["data_root"])
    n = int(scan(root, depth=0)["files"].sum()) if root.exists() else 0
    budget = int(cfg.get_path("storage.max_files", 20000))
    if n + about_to_create > budget:
        raise RuntimeError(f"file budget exceeded: {n}+{about_to_create} > {budget} under {root}")
    if n + about_to_create > cfg.get_path("storage.warn_fraction", 0.8) * budget:
        log.warning("file count %d is above %.0f%% of the budget %d", n, 100 * cfg.get_path("storage.warn_fraction", 0.8), budget)
