"""Stage a relocatable, symlink-free Python 3.12 backend for `rune bundle`.

Builds `<out_dir>/` containing:
- `python/`         Relocatable standalone Python 3.12 (via `uv`), pruned & symlink-free
- `site-packages/`  Locked core dependencies from `uv.lock` (CPU torch on Linux/Windows)
- `app/src/rag/`    The existing `src/rag` engine (excluding `src/notebook`)
- `app/data-example/` Committed starter corpus
- `backend-manifest.json` Metadata used by the Rust desktop binary
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BUNDLE_FILES = 60_000

_PYTHON_PRUNE_DIRS = {
    "__pycache__",
    "ensurepip",
    "idlelib",
    "include",
    "pydoc_data",
    "share",
    "tcl",
    "test",
    "tests",
    "tkinter",
    "turtledemo",
    "venv",
    "Doc",
    "Tools",
    "libs",
}

_SITE_PRUNE_DIR_NAMES = {
    "__pycache__",
}

_SITE_PRUNE_SUBPATHS = (
    ("torch", "include"),
    ("torch", "share"),
    ("torch", "test"),
    ("pandas", "tests"),
    ("numpy", "tests"),
    ("numpy", "_core", "tests"),
    ("numpy", "f2py", "tests"),
    ("pymupdf", "include"),
)

_BINARY_EXTS = {".so", ".dylib", ".dll", ".pyd"}


def _run(cmd: list[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> str:
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _find_managed_python() -> Path:
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("`uv` is required to stage the standalone Python runtime.")
    try:
        found = _run([uv, "python", "find", "--managed-python", "3.12"])
    except RuntimeError:
        _run([uv, "python", "install", "3.12"])
        found = _run([uv, "python", "find", "--managed-python", "3.12"])
    exe = Path(found).resolve()
    # Managed uv Python lives at <root>/bin/python3.12 (Unix) or <root>/python.exe (Windows)
    if exe.parent.name == "bin":
        return exe.parent.parent
    return exe.parent


def _copy_pruned_python(src_root: Path, dst_root: Path) -> str:
    is_win = os.name == "nt"
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    for entry in sorted(src_root.iterdir()):
        name = entry.name
        if name in _PYTHON_PRUNE_DIRS or name.startswith("."):
            continue
        target = dst_root / name
        if entry.is_symlink():
            continue
        if entry.is_dir():
            shutil.copytree(
                entry,
                target,
                symlinks=True,
                ignore=shutil.ignore_patterns(
                    "__pycache__",
                    "*.pyc",
                    "*.pyo",
                    "*.a",
                    "pkgconfig",
                    "test",
                    "tests",
                    "idlelib",
                    "tkinter",
                    "turtledemo",
                    "ensurepip",
                    "pydoc_data",
                ),
            )
        else:
            shutil.copy2(entry, target)

    # Remove unneeded binaries in bin/ on Unix, keeping only python3.12
    if not is_win:
        bin_dir = dst_root / "bin"
        if bin_dir.is_dir():
            for item in list(bin_dir.iterdir()):
                if item.name != "python3.12":
                    if item.is_dir() and not item.is_symlink():
                        shutil.rmtree(item)
                    else:
                        item.unlink(missing_ok=True)
        rel_exe = "python/bin/python3.12"
        exe_path = dst_root / "bin" / "python3.12"
        if exe_path.is_symlink():
            real = exe_path.resolve()
            exe_path.unlink()
            shutil.copy2(real, exe_path)
        exe_path.chmod(0o755)
    else:
        rel_exe = "python/python.exe"
        exe_path = dst_root / "python.exe"
        if not exe_path.is_file():
            raise RuntimeError(f"Expected Windows Python executable at {exe_path}")

    _eliminate_symlinks(dst_root)
    return rel_exe


def _eliminate_symlinks(root: Path) -> None:
    """Replace shared-library symlinks with real copies; delete non-essential symlinks."""
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dp = Path(dirpath)
        # Handle directory symlinks first
        for dname in list(dirnames):
            cand = dp / dname
            if cand.is_symlink():
                dirnames.remove(dname)
                cand.unlink()
        for fname in filenames:
            cand = dp / fname
            if not cand.is_symlink():
                continue
            target = cand.resolve()
            cand.unlink()
            is_shared_lib = (
                any(suffix in _BINARY_EXTS for suffix in cand.suffixes)
                or ".so." in cand.name
            )
            if is_shared_lib and target.is_file():
                shutil.copy2(target, cand)


def _stage_site_packages(dst_site: Path) -> None:
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("`uv` is required to install locked Python dependencies.")

    with tempfile.TemporaryDirectory(prefix="lc-stage-venv-") as tmp:
        venv_dir = Path(tmp) / "venv"
        env = os.environ.copy()
        env["UV_PROJECT_ENVIRONMENT"] = str(venv_dir)
        _run([uv, "sync", "--frozen", "--no-dev"], env=env, cwd=ROOT)

        if os.name == "nt":
            src_site = venv_dir / "Lib" / "site-packages"
        else:
            candidates = list((venv_dir / "lib").glob("python3.*/site-packages"))
            if not candidates:
                raise RuntimeError(f"Could not locate site-packages inside {venv_dir}")
            src_site = candidates[0]

        if dst_site.exists():
            shutil.rmtree(dst_site)
        shutil.copytree(
            src_site,
            dst_site,
            symlinks=True,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.pyo",
                "*.pdb",
                "*.lib",
                "*.a",
            ),
        )

    for parts in _SITE_PRUNE_SUBPATHS:
        sub = dst_site.joinpath(*parts)
        if sub.is_dir() and not sub.is_symlink():
            shutil.rmtree(sub)

    for dirpath, dirnames, _filenames in os.walk(dst_site, topdown=True, followlinks=False):
        dp = Path(dirpath)
        for dname in list(dirnames):
            if dname in _SITE_PRUNE_DIR_NAMES:
                target = dp / dname
                dirnames.remove(dname)
                if target.is_symlink():
                    target.unlink()
                else:
                    shutil.rmtree(target)

    # Remove editable/local-catalogue pth files if any (we ship app/ explicitly)
    for pth in dst_site.glob("*local_catalogue*"):
        if pth.is_dir() and not pth.is_symlink():
            shutil.rmtree(pth)
        else:
            pth.unlink(missing_ok=True)

    _eliminate_symlinks(dst_site)


def _stage_app_sources(dst_app: Path) -> None:
    if dst_app.exists():
        shutil.rmtree(dst_app)
    src_dst = dst_app / "src"
    src_dst.mkdir(parents=True, exist_ok=True)
    init_py = ROOT / "src" / "__init__.py"
    if init_py.is_file():
        shutil.copy2(init_py, src_dst / "__init__.py")
    else:
        (src_dst / "__init__.py").write_text("", encoding="utf-8")

    shutil.copytree(
        ROOT / "src" / "rag",
        src_dst / "rag",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    shutil.copytree(
        ROOT / "data-example",
        dst_app / "data-example",
        ignore=shutil.ignore_patterns(".DS_Store"),
    )
    _eliminate_symlinks(dst_app)


def _audit_stage(out_dir: Path) -> tuple[int, int]:
    file_count = 0
    total_bytes = 0
    symlinks: list[str] = []
    for dirpath, dirnames, filenames in os.walk(out_dir, followlinks=False):
        dp = Path(dirpath)
        for dname in dirnames:
            p = dp / dname
            if p.is_symlink():
                symlinks.append(str(p.relative_to(out_dir)))
        for fname in filenames:
            p = dp / fname
            if p.is_symlink():
                symlinks.append(str(p.relative_to(out_dir)))
            else:
                file_count += 1
                total_bytes += p.stat().st_size
    if symlinks:
        sample = ", ".join(symlinks[:10])
        raise RuntimeError(f"Staged backend contains {len(symlinks)} symlink(s): {sample}")
    if file_count > MAX_BUNDLE_FILES:
        raise RuntimeError(
            f"Staged backend has {file_count} files (exceeds safe ZIP limit {MAX_BUNDLE_FILES})."
        )
    return file_count, total_bytes


def _verify_self_check(out_dir: Path, rel_python: str) -> dict[str, object]:
    py_exe = out_dir / rel_python
    site_dir = out_dir / "site-packages"
    app_dir = out_dir / "app"
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "TEMP": os.environ.get("TEMP", "/tmp"),
        "TMP": os.environ.get("TMP", "/tmp"),
        "HOME": os.environ.get("HOME", ""),
        "USERPROFILE": os.environ.get("USERPROFILE", ""),
        "PYTHONPATH": os.pathsep.join([str(app_dir), str(site_dir)]),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
    }
    output = _run(
        [str(py_exe), "-s", "-u", "-m", "src.rag.desktop_backend", "--self-check"],
        env=env,
        cwd=out_dir,
    )
    report = json.loads(output.splitlines()[-1])
    if not report.get("ok"):
        raise RuntimeError(f"Bundled backend self-check failed: {report}")
    return report


def stage(out_dir: Path) -> dict[str, object]:
    out_dir = out_dir.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    python_root = _find_managed_python()
    print(f"Staging standalone Python from {python_root}", flush=True)
    rel_python = _copy_pruned_python(python_root, out_dir / "python")

    print("Staging locked core site-packages (no notebook extra)...", flush=True)
    _stage_site_packages(out_dir / "site-packages")

    print("Staging src/rag and data-example...", flush=True)
    _stage_app_sources(out_dir / "app")

    file_count, total_bytes = _audit_stage(out_dir)
    manifest = {
        "schema_version": 1,
        "platform": sys.platform,
        "python_rel": rel_python,
        "site_packages_rel": "site-packages",
        "app_rel": "app",
        "example_dir_rel": "app/data-example",
        "file_count": file_count,
        "total_bytes": total_bytes,
    }
    (out_dir / "backend-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    report = _verify_self_check(out_dir, rel_python)
    print(
        f"Staged backend OK: {file_count} files, {total_bytes / (1024 * 1024):.1f} MiB, "
        f"python={report['python']}, torch={report['torch']}, pymupdf={report['pymupdf']}",
        flush=True,
    )
    return {"manifest": manifest, "self_check": report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage Python backend for Rune desktop bundle")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "desktop" / "staged" / "backend",
        help="Destination directory for staged backend resources",
    )
    args = parser.parse_args(argv)
    stage(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
