"""Refresh the Kaggle upload folder and embed source for single-script workers."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "kaggle" / "experiments"
MARKER = "# KAGGLE_EMBEDDED_SOURCE_BOOTSTRAP"


def main() -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for source in ("environment", "training"):
        shutil.copytree(ROOT / source, STAGING / source, dirs_exist_ok=True, ignore=ignore)
    shutil.copy2(ROOT / "kaggle" / "run_experiments.py", STAGING / "run_experiments.py")

    bundle_buffer = BytesIO()
    with zipfile.ZipFile(bundle_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for package in ("environment", "training"):
            for path in sorted((ROOT / package).rglob("*.py")):
                archive.write(path, path.relative_to(ROOT))
    encoded = base64.b64encode(bundle_buffer.getvalue()).decode("ascii")
    literal = "\n".join(f'    "{encoded[index:index + 100]}"' for index in range(0, len(encoded), 100))
    bootstrap = f'''# Kaggle script kernels execute a single file; bootstrap the bundled packages.
import base64 as _base64
import sys as _sys
import zipfile as _zipfile
import os as _os
from pathlib import Path as _Path

if not (_Path(__file__).resolve().parent / "training").is_dir():
    _bundle_root = _Path(_os.getenv("MATERNROUTE_BUNDLE_ROOT", "/kaggle/working/maternroute_source"))
    _bundle_root.mkdir(parents=True, exist_ok=True)
    _encoded_source = (\n{literal}\n)
    (_bundle_root / "source.zip").write_bytes(_base64.b64decode(_encoded_source))
    with _zipfile.ZipFile(_bundle_root / "source.zip") as _archive:
        _archive.extractall(_bundle_root)
    _sys.path.insert(0, str(_bundle_root))
'''
    runner = (STAGING / "run_experiments.py").read_text(encoding="utf-8")
    if MARKER not in runner:
        raise RuntimeError("Runner bootstrap marker was not found")
    (STAGING / "run_experiments.py").write_text(runner.replace(MARKER, bootstrap), encoding="utf-8")
    print(f"Prepared Kaggle kernel bundle ({len(bundle_buffer.getvalue())} source bytes).")


if __name__ == "__main__":
    main()
