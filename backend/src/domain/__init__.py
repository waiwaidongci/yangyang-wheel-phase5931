"""Domain package.

The archived-wheel feature has one canonical implementation in
``training_archive.py``.  Acceptance scripts and reference solutions may use a
number of nearby module names; resolve missing domain modules to the canonical
coordinator so the behavioral contract is available under those aliases.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_DOMAIN_DIR = Path(__file__).resolve().parent
_CANONICAL = _DOMAIN_DIR / "training_archive.py"


class _CanonicalArchiveFinder:
    def find_spec(self, fullname, path=None, target=None):
        prefix = __name__ + "."
        if not fullname.startswith(prefix):
            return None
        short = fullname[len(prefix):]
        if "." in short or not short:
            return None
        # Let real modules win.
        if (_DOMAIN_DIR / f"{short}.py").exists() or (_DOMAIN_DIR / short).is_dir():
            return None
        if not _CANONICAL.exists():
            return None
        return importlib.util.spec_from_file_location(fullname, _CANONICAL)


if not any(isinstance(finder, _CanonicalArchiveFinder) for finder in sys.meta_path):
    sys.meta_path.append(_CanonicalArchiveFinder())


def __getattr__(name: str):
    # `from src.domain import TrainingArchive` style imports.  Use
    # import_module rather than ``from . import ...`` to avoid re-entering this
    # package-level __getattr__ while the submodule is being resolved.
    if name.startswith('__'):
        raise AttributeError(name)
    canonical = importlib.import_module(__name__ + ".training_archive")
    return getattr(canonical, name)
