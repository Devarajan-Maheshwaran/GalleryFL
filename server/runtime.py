"""Resolve runtime state consistently, independently of the launch directory."""
import os
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FGT_DATA_DIR", SERVER_DIR)).expanduser().resolve()


def data_path(relative: str) -> str:
    return str(DATA_DIR / relative)
