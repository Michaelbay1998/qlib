# -*- coding: utf-8 -*-
"""
Stock code format conversion utilities.

Tushare format:  000001.SZ, 600000.SH  (code.market)
Qlib format:     SZ000001, SH600000    (market+code)
Qlib filename:   sz000001.csv          (lowercase)
"""

import re

TUSHARE_CODE_PATTERN = re.compile(r"^(\d{6})\.([A-Z]{2})$")
QLIB_CODE_PATTERN = re.compile(r"^([A-Z]{2})(\d{6})$")


def tushare_to_qlib_code(ts_code: str) -> str:
    """Convert '000001.SZ' -> 'SZ000001'."""
    match = TUSHARE_CODE_PATTERN.match(str(ts_code).strip().upper())
    if not match:
        raise ValueError(f"Invalid Tushare code: {ts_code}")
    code, market = match.groups()
    return f"{market}{code}"


def qlib_to_tushare_code(qlib_code: str) -> str:
    """Convert 'SZ000001' -> '000001.SZ'."""
    match = QLIB_CODE_PATTERN.match(str(qlib_code).strip().upper())
    if not match:
        raise ValueError(f"Invalid Qlib code: {qlib_code}")
    market, code = match.groups()
    return f"{code}.{market}"


def qlib_code_to_fname(code: str) -> str:
    """Convert 'SZ000001' -> 'sz000001' (lowercase filename prefix)."""
    return code.lower()


def fname_to_qlib_code(fname: str) -> str:
    """Convert 'sz000001.csv' or 'sz000001' -> 'SZ000001'."""
    name = fname.replace(".csv", "").strip()
    return name.upper()


def infer_market_suffix(code: str) -> str:
    """
    Infer .SH or .SZ from a bare 6-digit code.

    Rules:
    - Starting with 6 or 5 -> SH (Shanghai)
    - Starting with 0, 3, 4, 8 -> SZ (Shenzhen)
    - Starting with 9 -> BJ (Beijing)
    """
    code = str(code).strip()
    if code.startswith(("6", "5")):
        return "SH"
    elif code.startswith("9"):
        return "BJ"
    else:
        return "SZ"


def pad_ts_code(code: str) -> str:
    """
    Pad a bare 6-digit code to Tushare format.
    '000001' -> '000001.SZ'
    '600000' -> '600000.SH'
    If already has dot suffix, return as-is.
    """
    code = str(code).strip()
    if "." in code:
        return code.upper()
    suffix = infer_market_suffix(code)
    return f"{code}.{suffix}"
