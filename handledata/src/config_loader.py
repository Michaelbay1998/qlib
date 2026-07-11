# -*- coding: utf-8 -*-
"""
Configuration loader for the A-share data processing pipeline.

Reads YAML config, resolves ${ENV_VAR} patterns, and returns
a frozen PipelineConfig dataclass.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


# ---------------------------------------------------------------------------
# Configuration dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DownloadConfig:
    retry_count: int = 3
    retry_delay: float = 0.5
    max_workers: int = 2
    requests_per_minute: int = 200
    batch_size: int = 50


@dataclass(frozen=True)
class NormalizeConfig:
    max_workers: int = 16
    batch_size: int = 10
    adj_type: str = "qfq"


@dataclass(frozen=True)
class SqliteConfig:
    db_path: str = "C:/sqlite/qlib.db"
    table_stock_basic: str = "股票基本资料"
    table_stock_selected: str = "股票自选已选"


@dataclass(frozen=True)
class DumpConfig:
    max_workers: int = 16
    include_fields: List[str] = field(default_factory=lambda: [
        "open", "close", "high", "low", "volume",
        "amount", "vwap", "factor", "change", "adjclose",
    ])
    exclude_fields: List[str] = field(default_factory=lambda: ["symbol", "date"])
    freq: str = "day"
    file_suffix: str = ".csv"
    symbol_field_name: str = "symbol"
    date_field_name: str = "date"


@dataclass(frozen=True)
class PipelineConfig:
    """Frozen configuration for the entire data pipeline."""
    mode: str = "initial"
    tushare_token: str = ""
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    data_root: Path = Path("./data")
    raw_dir: Path = Path("./data/raw")
    normalized_dir: Path = Path("./data/normalized")
    qlib_dir: Path = Path("../qlib/qlib_data/cn_data")
    download: DownloadConfig = field(default_factory=DownloadConfig)
    normalize: NormalizeConfig = field(default_factory=NormalizeConfig)
    dump: DumpConfig = field(default_factory=DumpConfig)
    sqlite: SqliteConfig = field(default_factory=SqliteConfig)
    log_level: str = "INFO"


# ---------------------------------------------------------------------------
# YAML loading helpers
# ---------------------------------------------------------------------------

_ENV_VAR_PATTERN = re.compile(r"\$\{(\w+)\}")


def _resolve_env_vars(value: str) -> str:
    """Resolve ${ENV_VAR} patterns in a string value."""
    if not isinstance(value, str):
        return value

    def _replacer(m: re.Match) -> str:
        var_name = m.group(1)
        return os.environ.get(var_name, "")

    return _ENV_VAR_PATTERN.sub(_replacer, value)


def _resolve_dict(d: dict) -> dict:
    """Recursively resolve env vars in all string values of a dict."""
    result = {}
    for key, value in d.items():
        if isinstance(value, str):
            result[key] = _resolve_env_vars(value)
        elif isinstance(value, dict):
            result[key] = _resolve_dict(value)
        elif isinstance(value, list):
            result[key] = [
                _resolve_env_vars(v) if isinstance(v, str) else v
                for v in value
            ]
        else:
            result[key] = value
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> PipelineConfig:
    """
    Load YAML configuration file and return a frozen PipelineConfig.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        PipelineConfig instance with all values resolved and validated.

    Raises:
        FileNotFoundError: If config_path does not exist.
        ValueError: If TUSHARE_TOKEN is empty or mode is invalid.
    """
    config_path = Path(config_path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    resolved = _resolve_dict(raw)

    # --- Tushare token ---
    tushare_cfg = resolved.get("tushare", {})
    token = tushare_cfg.get("token", "")
    if not token:
        raise ValueError(
            "TUSHARE_TOKEN is not set. "
            "Please set the environment variable: export TUSHARE_TOKEN=\"your_token\"\n"
            "Register at https://tushare.pro to get a token."
        )

    # --- Mode ---
    mode = resolved.get("mode", "initial")
    valid_modes = ("init_stockcode", "initial", "incremental", "download", "normalize", "dump")
    if mode not in valid_modes:
        raise ValueError(f"Invalid mode '{mode}'. Must be one of: {', '.join(valid_modes)}.")

    # --- Date range ---
    date_range = resolved.get("date_range", {})
    start_date = date_range.get("start") if mode == "initial" else None
    end_date = date_range.get("end") if mode == "initial" else None
    if end_date is not None:
        end_date = str(end_date)

    # --- Paths ---
    paths = resolved.get("paths", {})
    data_root = Path(paths.get("data_root", "./data")).resolve()
    qlib_dir = Path(paths.get("qlib_dir", "../qlib/qlib_data/cn_data")).resolve()

    raw_dir = data_root / "raw"
    normalized_dir = data_root / "normalized"

    # --- Download ---
    dl_cfg = resolved.get("download", {})
    download = DownloadConfig(
        retry_count=int(dl_cfg.get("retry_count", 3)),
        retry_delay=float(dl_cfg.get("retry_delay", 0.5)),
        max_workers=int(dl_cfg.get("max_workers", 2)),
        requests_per_minute=int(dl_cfg.get("requests_per_minute", 200)),
        batch_size=int(dl_cfg.get("batch_size", 50)),
    )

    # --- Normalize ---
    norm_cfg = resolved.get("normalize", {})
    normalize = NormalizeConfig(
        max_workers=int(norm_cfg.get("max_workers", 16)),
        batch_size=int(norm_cfg.get("batch_size", 10)),
        adj_type=str(norm_cfg.get("adj_type", "qfq")),
    )

    # --- Dump ---
    dump_cfg = resolved.get("dump", {})
    dump = DumpConfig(
        max_workers=int(dump_cfg.get("max_workers", 16)),
        include_fields=list(dump_cfg.get("include_fields", DumpConfig().include_fields)),
        exclude_fields=list(dump_cfg.get("exclude_fields", ["symbol", "date"])),
        freq=str(dump_cfg.get("freq", "day")),
        file_suffix=str(dump_cfg.get("file_suffix", ".csv")),
        symbol_field_name=str(dump_cfg.get("symbol_field_name", "symbol")),
        date_field_name=str(dump_cfg.get("date_field_name", "date")),
    )

    # --- SQLite ---
    sqlite_cfg = resolved.get("sqlite", {})
    sqlite = SqliteConfig(
        db_path=str(sqlite_cfg.get("db_path", "C:/sqlite/qlib.db")),
        table_stock_basic=str(sqlite_cfg.get("table_stock_basic", "股票基本资料")),
        table_stock_selected=str(sqlite_cfg.get("table_stock_selected", "股票自选已选")),
    )

    # --- Logging ---
    log_cfg = resolved.get("logging", {})
    log_level = str(log_cfg.get("level", "INFO"))

    config = PipelineConfig(
        mode=mode,
        tushare_token=token,
        start_date=start_date,
        end_date=end_date,
        data_root=data_root,
        raw_dir=raw_dir,
        normalized_dir=normalized_dir,
        qlib_dir=qlib_dir,
        download=download,
        normalize=normalize,
        dump=dump,
        sqlite=sqlite,
        log_level=log_level,
    )

    _validate_config(config)
    return config


def _validate_config(cfg: PipelineConfig) -> None:
    """Validate configuration consistency."""
    # Check qlib_dir for incremental mode
    if cfg.mode == "incremental":
        if not cfg.qlib_dir.exists():
            raise FileNotFoundError(
                f"Qlib data directory not found: {cfg.qlib_dir}\n"
                "Run in 'initial' mode first to create the binary data."
            )
        calendars = cfg.qlib_dir / "calendars" / "day.txt"
        if not calendars.exists():
            raise FileNotFoundError(
                f"Calendar file not found: {calendars}\n"
                "Run in 'initial' mode first."
            )
