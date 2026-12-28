"""Package submission/ as an offline Kaggle notebook, using only the stdlib.

Run from any directory: python scripts/build_kaggle_notebook.py
This builds a notebook; it never uploads or submits anything.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[1]


def cell(kind: str, source: str) -> dict:
    value = {
        "cell_type": kind,
        "metadata": {},
        "source": textwrap.dedent(source).strip().splitlines(keepends=True),
    }
    if kind == "code":
        value.update(execution_count=None, outputs=[])
    return value


def build(output: Path) -> None:
    submission = ROOT / "submission"
    paths = sorted(p for p in submission.rglob("*.py") if "__pycache__" not in p.parts)
    if submission / "agent.py" not in paths:
        raise ValueError("submission/agent.py is required")
    files = {}
    for path in paths:
        source = path.read_text(encoding="utf-8-sig")
        ast.parse(source, filename=str(path))
        files[path.relative_to(submission).as_posix()] = source
    manifest = {
        "format_version": 1,
        "files": {name: hashlib.sha256(src.encode()).hexdigest() for name, src in files.items()},
    }
    manifest_json = json.dumps(manifest, sort_keys=True, indent=2)
    artifact_id = hashlib.sha256(manifest_json.encode()).hexdigest()[:16]

    cells = [
        cell("markdown", f"""
            # GGA submission — {artifact_id}

            Generated from `submission/` by `scripts/build_kaggle_notebook.py`.
            This version packages Python source only. No model weights or dependencies are embedded.

            Attach **Generalist Gaming Agent** competition data and disable Internet.
            The starter needs no GPU. Select the competition GPU when a model backend is added.
            Use **Save Version → Save & Run All**, then submit that saved version.

            An ordinary run checks startup and produces a placeholder `submission.parquet`.
            Actual gameplay and scores happen during the competition rerun.
        """),
        cell("code", """
            import importlib.util
            import json
            import os
            from pathlib import Path
            import platform
            import sys

            if sys.version_info < (3, 12):
                raise RuntimeError("The supplied Kaggle evaluation framework requires Python 3.12+.")
            working = Path('/kaggle/working')
            if not working.is_dir():
                raise RuntimeError("Run this notebook on Kaggle with the competition data attached.")

            # Bound discovery depth so attached model weight trees are never scanned.
            input_root = Path('/kaggle/input')
            candidates = set()
            for pattern in ('*', '*/*', '*/*/*'):
                for path in input_root.glob(pattern):
                    if (path / 'gga/protocol.py').is_file() and (path / 'kaggle_evaluation').is_dir():
                        candidates.add(path.resolve())
            if len(candidates) != 1:
                raise RuntimeError(
                    f'Expected one competition harness, found {len(candidates)}. '
                    'Attach Generalist Gaming Agent competition data; remove duplicate harness datasets.'
                )
            harness = candidates.pop()
            os.environ['GGA_ROOT'] = str(harness)
            sys.path.insert(0, str(harness))

            diagnostics = {
                'python': platform.python_version(),
                'rerun': os.getenv('KAGGLE_IS_COMPETITION_RERUN', '').lower() in {'1', 'true'},
                'harness': str(harness),
            }
            print(json.dumps(diagnostics, indent=2))
            (working / 'environment.json').write_text(json.dumps(diagnostics, indent=2))
        """),
        cell("code", "# Embedded source snapshot; rebuild locally after editing submission/.\n"
             + "import hashlib\n"
             + f"sources = json.loads({json.dumps(json.dumps(files))})\n"
             + f"manifest = json.loads({json.dumps(manifest_json)})\n"
             + f"manifest['artifact_id'] = {artifact_id!r}\n"
             + textwrap.dedent("""
                for name, source in sources.items():
                    if hashlib.sha256(source.encode()).hexdigest() != manifest['files'][name]:
                        raise RuntimeError(f'Source hash mismatch: {name}')
                    relative = Path(name)
                    if relative.is_absolute() or '..' in relative.parts:
                        raise ValueError(f'Invalid packaged path: {name}')
                    target = working / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(source, encoding='utf-8', newline='\\n')
                (working / 'build-manifest.json').write_text(json.dumps(manifest, indent=2))
                sys.path.insert(0, str(working))
                print('Packaged', len(sources), 'source file(s); artifact', manifest['artifact_id'])
             """).lstrip()),
        cell("code", """
            # Load Agent once, then let the organizer server manage the rerun.
            # Ordinary Save & Run All writes a placeholder; it does not play games.
            from gga.protocol import API_VERSION
            if API_VERSION != '1.3':
                raise RuntimeError(f'Review the agent contract before using harness API {API_VERSION}.')
            from kaggle_evaluation.gga.gga_inference_server import GGAInferenceServer
            GGAInferenceServer().run()
        """),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"isInternetEnabled": False, "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    for index, item in enumerate(cells):
        if item["cell_type"] == "code":
            ast.parse("".join(item["source"]), filename=f"notebook-cell-{index}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".manifest.json").write_text(
        json.dumps({**manifest, "artifact_id": artifact_id}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Built {output}\nArtifact: {artifact_id}\nPython source files: {len(files)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/gga-submission.ipynb")
    args = parser.parse_args()
    build(args.output.resolve())
