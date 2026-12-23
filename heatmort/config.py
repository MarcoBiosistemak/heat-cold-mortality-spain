"""Configuration: YAML files, deep merge, ``--set a.b=c`` overrides, ${VAR:-default} expansion."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

PKG_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_ROOT.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
SMOKE_CONFIG = PROJECT_ROOT / "configs" / "smoke.yaml"



def deep_merge(base: dict, over: dict) -> dict:
    """Recursive merge; a mapping containing ``_replace: true`` replaces instead of merging."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and v.get("_replace"):
            out[k] = {kk: copy.deepcopy(vv) for kk, vv in v.items() if kk != "_replace"}
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(s: str) -> Any:
    try:
        return yaml.safe_load(s)
    except yaml.YAMLError:
        return s


def set_path(d: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


class Config(dict):
    """A dict with ``cfg.get_path("a.b.c")`` and resolved paths under ``cfg.path("panel")``."""

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for k in dotted.split("."):
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def path(self, key: str) -> Path:
        p = Path(self["paths"][key])
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def smoke(self) -> bool:
        return bool(self.get("_smoke", False))

    @property
    def synthetic(self) -> bool:
        return bool(self.get("_synthetic", False))

    def provinces(self) -> list[int]:
        from . import provinces as P

        sel = self.get("provinces", "all")
        return P.all_codes() if sel in (None, "all") else [int(x) for x in sel]

    def years(self) -> list[int]:
        return list(range(int(self["years"]["start"]), int(self["years"]["end"]) + 1))


SYNTHETIC_MARKER = "SYNTHETIC_DATA"


def _expand(value: str, ctx: dict) -> str:
    """Expand ${NAME}, ${NAME:-default} (defaults may contain nested ${...}) and ~."""
    out, i = [], 0
    while i < len(value):
        if value.startswith("${", i):
            depth, j = 1, i + 2
            while j < len(value) and depth:
                if value.startswith("${", j):
                    depth += 1
                    j += 2
                    continue
                if value[j] == "}":
                    depth -= 1
                j += 1
            inner = value[i + 2: j - 1]
            name, sep, default = inner.partition(":-")
            if name in ctx:
                rep = str(ctx[name])
            elif os.environ.get(name) not in (None, ""):
                rep = os.environ[name]
            elif sep:
                rep = _expand(default, ctx)
            elif name == "USER":
                import getpass

                rep = getpass.getuser()
            else:
                rep = "${" + inner + "}"
            out.append(rep)
            i = j
        else:
            out.append(value[i])
            i += 1
    return os.path.expanduser("".join(out))


def _resolve_paths(cfg: dict) -> None:
    paths = cfg.get("paths", {})
    ctx: dict[str, str] = {}
    # data_root first, then the others can refer to it
    if "data_root" in paths:
        paths["data_root"] = _expand(str(paths["data_root"]), ctx)
        ctx["data_root"] = paths["data_root"]
    for k, v in paths.items():
        if k != "data_root":
            paths[k] = _expand(str(v), ctx)


def load(config: str | Path | None = None, overrides: list[str] | None = None, smoke: bool = False,
         synthetic: bool = False, data_root: str | None = None) -> Config:
    with open(config or DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if config and Path(config).resolve() != DEFAULT_CONFIG.resolve():
        with open(DEFAULT_CONFIG, encoding="utf-8") as fh:
            cfg = deep_merge(yaml.safe_load(fh), cfg)
    if smoke:
        with open(SMOKE_CONFIG, encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh))
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"--set expects key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        set_path(cfg, k.strip(), _parse_value(v.strip()))
    if data_root:
        cfg["paths"]["data_root"] = data_root
        for k in list(cfg["paths"]):
            if k != "data_root":
                cfg["paths"][k] = "${data_root}/" + k
    _resolve_paths(cfg)
    if synthetic and not data_root:
        # synthetic inputs get their own folder (e.g. .../smoke_synthetic): every step skips work whose output
        # already exists, so real and synthetic files must never share a folder
        old = cfg["paths"]["data_root"]
        new = old.rstrip("/") + "_synthetic"
        for k, v in cfg["paths"].items():
            if isinstance(v, str) and v.startswith(old):
                cfg["paths"][k] = new + v[len(old):]
    marker = Path(cfg["paths"]["data_root"]) / SYNTHETIC_MARKER
    if not synthetic and marker.exists():
        raise RuntimeError(f"{cfg['paths']['data_root']} holds SYNTHETIC inputs ({SYNTHETIC_MARKER}); real data must go to "
                           "a clean folder: delete it or use another --data-root / HEATMORT_DATA")
    st = cfg.get("storage") or {}
    if isinstance(st.get("max_files"), str):          # e.g. ${HEATMORT_MAX_FILES:-500000} (set per site)
        try:
            st["max_files"] = int(_expand(st["max_files"], {}))
        except ValueError:
            st["max_files"] = 500000
    cfg["_smoke"] = bool(smoke)
    cfg["_synthetic"] = bool(synthetic)
    return Config(cfg)
