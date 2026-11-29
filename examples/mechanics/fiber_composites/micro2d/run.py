"""Run the micro2d paper model."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from examples.mechanics.runner import main

if __name__ == "__main__":
    main("micro2d")
