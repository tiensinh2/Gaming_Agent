"""Audit a pinned wheelhouse using the Python interpreter that will serve the model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.metadata
from pathlib import Path
import re
import sys


def load_packaging():
    """Return the requirements, tags, utils, and version modules as a tuple.

    Use the current interpreter's `packaging` or pip's bundled copy. No package
    is installed. If needed, add the bundled pip wheel to this process's import
    path. Raise an exception if none of those sources is available.
    """
    try:
        import packaging
    except ModuleNotFoundError:
        try:
            from pip._vendor import packaging
        except ModuleNotFoundError:
            # Use CPython's bundled pip wheel directly when the venv has no pip.
            import ensurepip

            bundle = Path(ensurepip.__file__).with_name('_bundled')
            wheel = next(bundle.glob('pip-*.whl'), None)
            if wheel is None:
                raise ValueError('Package audit needs packaging or a bundled pip wheel in the target Python') from None
            sys.path.append(str(wheel))
            from pip._vendor import packaging
    from importlib import import_module

    return tuple(import_module(f'{packaging.__name__}.{module}')
                 for module in ('requirements', 'tags', 'utils', 'version'))


def active_requirements(lock: Path, packaging_requirements, canonicalize_name, overrides):
    """Read exact version pins from `lock` for the current interpreter.

    `packaging_requirements` parses requirement lines. `canonicalize_name`
    normalizes distribution names and `overrides` supplies normalized names to
    omit. Return a mapping from package names to active version specifiers.
    Raise `ValueError` for unsupported entries or an empty applicable lock.
    """
    source = re.sub(r'\\\r?\n', ' ', lock.read_text(encoding='utf-8-sig'))
    active = defaultdict(list)
    for line in source.splitlines():
        line = re.split(r'\s+#', line.strip(), maxsplit=1)[0].strip()
        if not line or line.startswith('#'):
            continue
        line = re.sub(r'\s+--hash(?:=|\s+)\S+', '', line).strip()
        try:
            requirement = packaging_requirements.Requirement(line)
        except packaging_requirements.InvalidRequirement as exc:
            raise ValueError(f'Unsupported line in {lock}: {line}') from exc
        if requirement.marker and not requirement.marker.evaluate():
            continue
        name = canonicalize_name(requirement.name)
        if name in overrides:
            continue
        specifiers = list(requirement.specifier)
        if (requirement.url or len(specifiers) != 1 or specifiers[0].operator != '=='
                or '*' in specifiers[0].version):
            raise ValueError(f'Expected an exact version pin in {lock}: {requirement}')
        active[name].append(requirement.specifier)
    if not active and not overrides:
        raise ValueError(f'No active pins in {lock} for this interpreter')
    return active


def audit(wheelhouse: Path, mode: str, overrides: list[str]) -> list[str]:
    """Check `wheelhouse` pins against the interpreter running this function.

    Choose `mode` as `wheels`, `installed`, or `both`. Packages in `overrides`
    use their compatible wheel's version. Return a list of diagnostic strings,
    or an empty list and a printed summary on success. Lockfile and parser
    failures may raise an exception before the checks run.
    """
    requirements, tags, utils, versions = load_packaging()
    normalize = utils.canonicalize_name
    override_names = {normalize(name) for name in overrides}
    locked = active_requirements(wheelhouse / 'requirements.lock', requirements, normalize, override_names)
    supported_tags = set(tags.sys_tags())
    compatible = defaultdict(list)
    seen = defaultdict(set)
    errors = []
    for wheel in sorted((wheelhouse / 'wheels').glob('*.whl')):
        if not wheel.is_file() or not wheel.stat().st_size:
            continue
        try:
            name, version, _, wheel_tags = utils.parse_wheel_filename(wheel.name)
        except ValueError as exc:
            errors.append(f'Invalid wheel filename: {exc}')
            continue
        seen[name].add(str(version))
        if wheel_tags & supported_tags:
            compatible[name].append((version, wheel.name))

    for name in sorted(set(locked) | override_names):
        if name in override_names:
            candidates = compatible[name]
            if len(candidates) != 1:
                errors.append(f'{name}: expected one compatible override wheel, found {len(candidates)}')
                continue
            expected = f'=={candidates[0][0]} (explicit wheel override)'
        else:
            pins = locked[name]
            candidates = [(version, filename) for version, filename in compatible[name]
                          if all(pin.contains(version, prereleases=True) for pin in pins)]
            expected = ', '.join(dict.fromkeys(map(str, pins)))
            if mode in {'wheels', 'both'} and not candidates:
                present = ', '.join(sorted(seen[name])) or 'none'
                errors.append(f'{name}: no compatible wheel for {expected}; wheel versions present: {present}')

        if mode in {'installed', 'both'}:
            try:
                installed = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                errors.append(f'{name}: not installed; expected {expected}')
                continue
            # When a compatible wheel is present, compare its full version, including
            # local suffixes such as CUDA variants that an ordinary pin can accept.
            if candidates:
                matches = any(version == versions.Version(installed) for version, _ in candidates)
                expected = ', '.join(sorted({str(version) for version, _ in candidates}))
            else:
                matches = all(pin.contains(installed, prereleases=True) for pin in locked[name])
            if not matches:
                errors.append(f'{name}: installed {installed}; expected {expected}')

    if not errors:
        count = len(set(locked) | override_names)
        print(f'PASS: {count} active package requirements checked ({mode})')
    return errors


def main() -> int:
    """Read the wheelhouse, audit mode, and override names from CLI arguments.

    Print findings and return 0 on success or 1 when the audit reports errors.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wheelhouse', type=Path)
    parser.add_argument('--mode', choices=('wheels', 'installed', 'both'), default='both')
    parser.add_argument('--override', action='append', default=[])
    args = parser.parse_args()
    try:
        errors = audit(args.wheelhouse, args.mode, args.override)
    except (ImportError, OSError, ValueError) as exc:
        errors = [str(exc)]
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
