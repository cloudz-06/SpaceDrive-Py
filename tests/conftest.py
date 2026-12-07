"""
conftest.py — Pytest configuration ensuring SpaceDrive-Py root is on sys.path.
"""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
