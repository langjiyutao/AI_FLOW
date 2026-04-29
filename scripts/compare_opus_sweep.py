#!/usr/bin/env python3
"""Convenience wrapper for the Opus bitrate sweep workflow."""

from __future__ import annotations

import sys

from aiflow_local_repro.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["compare-sweep", *sys.argv[1:]]))
