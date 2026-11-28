"""Locate study source or run a verified frozen study workspace."""

import argparse
import json
import hashlib
import os
import subprocess
import zipfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fip_release_paths import code_path

FROZEN_CODE_SHA256 = "6044d29cc1a249ac419bf6b97c0a95982ca5759405cf62d63e16272c6dc125a0"


def verify_workspace(workspace, archive, required_member=None):
    """Anchor executable files to the deposited ZIP, not a mutable local manifest."""
    workspace, archive = workspace.resolve(), archive.resolve()
    if workspace == ROOT:
        raise ValueError("Use a separate assembled archive workspace.")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != FROZEN_CODE_SHA256:
        raise ValueError("The code archive does not match the deposited snapshot.")
    with zipfile.ZipFile(archive) as source:
        if required_member is not None and required_member not in source.namelist():
            raise ValueError("The launcher is not part of the verified code archive.")
        for member in source.infolist():
            if member.is_dir():
                continue
            path = (workspace / member.filename).resolve()
            if not path.is_relative_to(workspace):
                raise ValueError("Archive member escapes the workspace.")
            if not path.is_file() or path.read_bytes() != source.read(member):
                raise ValueError(f"Archived source differs: {member.filename}")
    return workspace



def main():
    registry = json.loads(code_path("examples/fip/reproducibility/studies.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=sorted(registry))
    parser.add_argument(
        "--show", action="store_true", help="Print the entrypoint without executing it."
    )
    parser.add_argument("--archive-workspace", type=Path, help="Writable directory containing the extracted frozen code and data.")
    parser.add_argument("--archive-code", type=Path, help="Downloaded FIP_code.zip used to verify that workspace.")
    args, rest = parser.parse_known_args()
    path = code_path(registry[args.study])
    if args.show:
        print(
            json.dumps(
                {"study": args.study, "source": str(path), "exists": path.is_file(),
                 "execution": "verified frozen workspace (--archive-workspace and --archive-code)"}
            )
        )
        return
    if args.archive_workspace is None or args.archive_code is None:
        parser.error("Historical studies require --archive-workspace and --archive-code; see README.md. Fixed-model replay uses replay_fixed_joint.py directly.")
    layout = json.loads(code_path("examples/fip/reproducibility/archive_paths.json").read_text())
    launcher = next(old for old,new in layout["files"].items() if new == "examples/fip/run.py")
    workspace = verify_workspace(args.archive_workspace, args.archive_code, required_member=launcher)
    env = {k:v for k,v in os.environ.items() if not k.startswith('FIP_') and k not in ('PYTHONPATH','PYTHONHOME')}
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    command = [sys.executable, str(workspace / launcher), args.study, '--']
    command += rest[1:] if rest[:1] == ['--'] else rest
    subprocess.run(command, cwd=workspace, env=env, check=True)


if __name__ == "__main__":
    main()
