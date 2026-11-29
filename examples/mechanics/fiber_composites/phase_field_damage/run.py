"""Run the phase field damage paper model."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from examples.mechanics.runner import main

if __name__ == "__main__":
    main("phase_field_damage")
