"""Locations for separately supplied FIP data; no data are stored in this example."""

import os
from pathlib import Path

RAW_GRAPH = "examples/cpfem_fip_data/outputs/full_data_v5.pt"


def data_root():
    value = os.environ.get("FIP_DATA_ROOT")
    if not value:
        raise ValueError("Set FIP_DATA_ROOT or pass --data-root to the runner")
    return Path(value).expanduser().resolve()


def data_path(relative):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Expected a relative FIP archive member")
    root = data_root()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Data path escapes FIP_DATA_ROOT")
    return path


def rebase_path(value):
    # Released preprocessing pickles store this stable graph identifier.
    text = str(value).replace("\\", "/")
    if text == RAW_GRAPH or text.endswith("/" + RAW_GRAPH):
        return data_path(RAW_GRAPH)
    raise ValueError(
        "Preprocessing must identify the released full_data_v5.pt graph archive"
    )
