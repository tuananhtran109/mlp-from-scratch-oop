"""Điểm vào chạy giao diện đồ họa qua ``python -m digitapp.gui``."""

from __future__ import annotations

from digitapp.gui.app import _parse_args, main, verify_numpy_runtime

__all__ = ["_parse_args", "main", "verify_numpy_runtime"]

if __name__ == "__main__":
    raise SystemExit(main())
