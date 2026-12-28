"""Read-only preflight for offline model inputs. Select a model or a TOML profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tomllib
from typing import Any


def read_object(path: Path) -> dict[str, Any]:
    """Read UTF-8 JSON from `path` and return its top-level dictionary.

    Raise `ValueError` if the text is invalid JSON or has a different root type.
    """
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object in {path}')
    return value


def check_wheelhouse(root: Path, required_wheels: list[str]) -> str:
    """Check the bundle directory at `root` for a lockfile and wheel files.

    `required_wheels` lists distributions that must each have exactly one wheel.
    Return a count summary. Raise `ValueError` when a required file is missing,
    empty, or ambiguous. Version and platform checks belong to the audit.
    """
    lock = root / 'requirements.lock'
    if not lock.is_file() or not lock.stat().st_size:
        raise ValueError(f'Missing or empty requirements.lock under {root}')
    wheels = sorted(path for path in (root / 'wheels').glob('*.whl')
                    if path.is_file() and path.stat().st_size)
    if not wheels:
        raise ValueError(f'No wheel files under {root / "wheels"}')
    for package in required_wheels:
        # The distribution part of a wheel filename uses underscores as separators.
        distribution = package.lower().replace('-', '_')
        matches = [wheel.name for wheel in wheels
                   if wheel.name.split('-', 1)[0].lower() == distribution]
        if len(matches) != 1:
            raise ValueError(f'Expected one {package} wheel under {root / "wheels"}, found {len(matches)}')
    return f'{len(wheels)} wheels and a lockfile present'


def check_fields(actual: Any, expected: Any, name: str) -> None:
    """Compare `actual` metadata with the subset specified by `expected`.

    Use `name` as the field path in error messages and extend it for nested keys.
    Return `None` if the specified values and types match. Raise `ValueError` at
    the first mismatch.
    """
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            raise ValueError(f'Expected an object at {name}')
        for key, value in expected.items():
            check_fields(actual.get(key), value, f'{name}.{key}')
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f'{name}: expected {expected!r}, found {actual!r}')


def checkpoint_file(root: Path, name: str) -> Path:
    """Join checkpoint directory `root` and a relative filename `name`.

    Return the joined path without opening it. Raise `ValueError` for absolute,
    drive-qualified, or parent-traversing filenames.
    """
    relative = PurePosixPath(name)
    if (not relative.parts or relative.is_absolute() or '..' in relative.parts
            or PureWindowsPath(name).drive or '\\' in name):
        raise ValueError(f'Invalid checkpoint file path: {name}')
    return root.joinpath(*relative.parts)


def check_checkpoint(root: Path, options: dict[str, Any]) -> str:
    """Check a mounted checkpoint at `root` against its model or draft `options`.

    Options can specify config values, required files, and single-file or
    indexed weights. Return a summary with the number of weight files present.
    Missing files or incompatible metadata raise an exception. Model tensors
    are not loaded by this check.
    """
    config_path = root / 'config.json'
    config = read_object(config_path)
    if expected := options.get('config'):
        check_fields(config, expected, str(config_path))
    for name in options.get('required_files', ()):
        path = checkpoint_file(root, name)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Missing or empty checkpoint file: {path}')

    weights = options.get('weights', 'auto')
    index_path = root / 'model.safetensors.index.json'
    if weights == 'indexed' or (weights == 'auto' and index_path.is_file()):
        mapping = read_object(index_path).get('weight_map')
        if not isinstance(mapping, dict) or not mapping or not all(
            isinstance(name, str) and name.endswith('.safetensors') for name in mapping.values()
        ):
            raise ValueError(f'Expected an indexed safetensors checkpoint in {root}')
        prefix = options.get('weight_key_prefix')
        if prefix and not any(name.startswith(prefix) for name in mapping):
            raise ValueError(f'Expected tensor names starting with {prefix!r} in {index_path}')
        files = {checkpoint_file(root, name) for name in mapping.values()}
    else:
        files = {checkpoint_file(root, options.get('weights_file', 'model.safetensors'))}
    for path in sorted(files):
        if not path.is_file() or path.stat().st_size < 8:
            raise ValueError(f'Missing or empty weights file: {path}')
    return f'{root} ({len(files)} weights file(s) present)'


def check_python(executable: Path, version: tuple[int, int], headers: bool) -> str:
    """Run `executable` to verify its CPython major and minor `version`.

    With `headers=True`, also check for `Python.h`. Return the interpreter path
    as text on success. Raise `ValueError` for a version or header mismatch.
    """
    probe = (
        'import pathlib, sys, sysconfig; '
        'header = pathlib.Path(sysconfig.get_path("include")) / "Python.h"; '
        f'sys.exit(0 if sys.implementation.name == "cpython" '
        f'and sys.version_info[:2] == {version!r} and (not {headers!r} or header.is_file()) else 1)'
    )
    result = subprocess.run([str(executable.absolute()), '-I', '-S', '-B', '-c', probe], timeout=10)
    if result.returncode:
        suffix = ' with Python.h' if headers else ''
        raise ValueError(f'Expected CPython {version[0]}.{version[1]}{suffix} at {executable}')
    return str(executable)


def check_archive(path: Path) -> str:
    """Return a presence summary for a nonempty archive at `path`.

    Raise `ValueError` if the file is absent or empty. Leave its contents unread.
    """
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Missing or empty archive: {path}')
    return f'{path} present (contents unchecked)'


def check_dependency_audit(executable: Path, wheelhouse: Path, mode: str, overrides: list[str]) -> str:
    """Run the dependency audit with the selected server `executable`.

    `wheelhouse` contains the lock and wheels. `mode` selects wheel coverage,
    installed versions, or both. `overrides` names packages whose wheel takes
    precedence over the lock. Return the audit summary or raise `ValueError`
    with its diagnostics on failure.
    """
    script = Path(__file__).with_name('dependency_audit.py').absolute()
    command = [str(executable.absolute()), '-I', '-B', str(script), str(wheelhouse), '--mode', mode]
    for package in overrides:
        command.extend(('--override', package))
    result = subprocess.run(command, timeout=45, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f'Audit exited with code {result.returncode}')
    return result.stdout.strip()


def read_profile(path: Path) -> dict[str, Any]:
    """Read a TOML model profile from `path` and return its sections as a dict.

    Validate supported fields, value types, and combinations of weight options.
    Invalid TOML or unsupported fields raise `ValueError`.
    """
    with path.open('rb') as source:
        profile = tomllib.load(source)
    sections = {
        'model': {
            'path': str, 'weights': str, 'weights_file': str, 'required_files': list, 'config': dict,
        },
        'draft': {
            'path': str, 'weights': str, 'weights_file': str, 'required_files': list, 'config': dict,
            'weight_key_prefix': str,
        },
        'runtime': {
            'backend': str, 'served_name': str, 'wheelhouse': str, 'required_wheels': list,
            'wheel_overrides': list, 'python': str, 'headers': bool,
        },
        'server': {
            'args': list, 'env': dict, 'bundled_cuda': bool, 'cuda_capability': str,
            'smoke_thinking': bool,
        },
    }
    for name, fields in profile.items():
        if name not in sections or not isinstance(fields, dict):
            raise ValueError(f'Unknown or invalid profile section: {name}')
        for key, value in fields.items():
            if key not in sections[name] or not isinstance(value, sections[name][key]):
                raise ValueError(f'Unknown or invalid profile field: {name}.{key}')
            if isinstance(value, list) and not all(isinstance(item, str) for item in value):
                raise ValueError(f'{name}.{key} must contain strings')
        weights = fields.get('weights', 'auto')
        if weights not in {'auto', 'indexed', 'single'}:
            raise ValueError(f'{name}.weights must be auto, indexed, or single')
        if 'weights_file' in fields and weights != 'single':
            raise ValueError(f'{name}.weights_file requires weights = "single"')
        if 'weight_key_prefix' in fields and weights != 'indexed':
            raise ValueError(f'{name}.weight_key_prefix requires weights = "indexed"')
    return profile


def main(argv: list[str] | None = None) -> int:
    """Run preflight using argument list `argv` or the current CLI arguments.

    Print a result for each selected check. Return 0 if they pass and 1 if any
    fail. Invalid command syntax or incompatible options exit via `argparse`.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', type=Path, help='TOML file specifying a model and its optional runtime.')
    parser.add_argument('--model', type=Path, help='Checkpoint directory. Overrides the profile path.')
    parser.add_argument('--wheelhouse', type=Path, help='Offline lockfile and wheels directory.')
    parser.add_argument('--draft', type=Path, help='Enable the drafter and specify its checkpoint directory.')
    parser.add_argument('--use-draft', action='store_true', help='Enable the drafter from the selected profile.')
    runtime_group = parser.add_mutually_exclusive_group()
    runtime_group.add_argument('--python', type=Path, help='Existing server interpreter to check.')
    runtime_group.add_argument('--python-archive', type=Path, help='Attached runtime to check for presence only.')
    parser.add_argument('--audit-deps', choices=('wheels', 'installed', 'both'),
                        help='Check lockfile versions against wheels or installed packages in the target Python.')
    parser.add_argument('--prebuilt', type=Path, help='Attached server/cache archive to check for presence only.')
    args = parser.parse_args(argv)

    try:
        profile = read_profile(args.profile) if args.profile else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    model = profile.get('model', {})
    draft = profile.get('draft', {})
    runtime = profile.get('runtime', {})
    model_path = args.model or model.get('path')
    draft_path = args.draft or (draft.get('path') if args.use_draft else None)
    wheelhouse_path = args.wheelhouse or runtime.get('wheelhouse')
    required_wheels = runtime.get('required_wheels', [])
    python_version = runtime.get('python')
    if not model_path:
        parser.error('provide --model or a --profile with model.path')
    if args.use_draft and not draft_path:
        parser.error('provide --draft or a --profile with draft.path')
    if required_wheels and not wheelhouse_path:
        parser.error('provide --wheelhouse or set runtime.wheelhouse in the profile')
    if python_version and not re.fullmatch(r'3\.[0-9]+', python_version):
        parser.error('runtime.python must be a version such as "3.12"')
    if runtime.get('headers') and not python_version:
        parser.error('set runtime.python in the profile to check the server interpreter')
    if args.audit_deps and (not wheelhouse_path or args.python_archive):
        parser.error('--audit-deps requires a wheelhouse and a runnable Python, not a Python archive')

    executable = args.python
    if python_version:
        major, minor = map(int, python_version.split('.'))
        if not executable:
            discovered = shutil.which(f'python{python_version}')
            if discovered:
                executable = Path(discovered)
            elif sys.version_info[:2] == (major, minor):
                executable = Path(sys.executable)
    if args.audit_deps and not executable:
        parser.error('--audit-deps requires --python or a runnable runtime.python from the profile')

    errors = []

    def report(label, check, *values):
        """Call `check` with `values` and print the result under `label`.

        Return `None`. Append the label to `errors` if the check raises a
        validation, filesystem, or timeout exception.
        """
        try:
            result = check(*values)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            errors.append(label)
            print(f'{label}: {exc}', file=sys.stderr)
        else:
            print(f'{label}: {result}')

    if backend := runtime.get('backend'):
        print(f'Configured backend: {backend}')
    report('Model checkpoint', check_checkpoint, Path(model_path), model)
    if wheelhouse_path:
        report('Wheelhouse', check_wheelhouse, Path(wheelhouse_path), required_wheels)
    if draft_path:
        report('Draft checkpoint', check_checkpoint, Path(draft_path), draft)
    if args.python_archive:
        report('Python archive', check_archive, args.python_archive)
    elif python_version:
        if executable:
            report('Server Python', check_python, executable, (major, minor), runtime.get('headers', False))
        else:
            errors.append('Server Python')
            print(f'Server Python {python_version}: provide --python or --python-archive', file=sys.stderr)
    if args.audit_deps and 'Server Python' not in errors:
        report('Dependency audit', check_dependency_audit, executable, Path(wheelhouse_path),
               args.audit_deps, runtime.get('wheel_overrides', []))
    if args.prebuilt:
        report('Prebuilt server/cache', check_archive, args.prebuilt)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
