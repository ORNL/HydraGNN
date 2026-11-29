"""Run the shared crystal-plasticity PNA model."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.mechanics.runner import main

if __name__ == "__main__":
    main("crystal_plasticity_multitask")
