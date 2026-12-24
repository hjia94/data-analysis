"""Put the Jun-2026 campaign scripts on ``sys.path``; import this before any ``Jun2026_*`` module."""
import os
import sys

JUN2026_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "experiments", "ucla-lapd", "Jun-2026")
)
if JUN2026_DIR not in sys.path:
    sys.path.insert(0, JUN2026_DIR)
