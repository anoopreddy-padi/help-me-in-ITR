"""Build a Linux x86_64 AWS Lambda deployment zip (dist/lambda_package.zip) from any OS."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT_DIR / "dist"
BUILD_DIR = DIST_DIR / "lambda_build"
ZIP_PATH = DIST_DIR / "lambda_package.zip"
REQ_FILE = ROOT_DIR / "requirements-lambda.txt"

# Unused runtime folders stripped to keep lambda_package.zip cleanly under AWS's 50 MB direct-upload limit:
# - pypdfium2 / pypdfium2_raw are only used by pdfplumber.Page.to_image() (visual debugging), not text/table extraction.
# - bin contains CLI wrapper scripts unused in Lambda.
PRUNE_TOP_LEVEL_DIRS = ("pypdfium2", "pypdfium2_raw", "bin")


def build_zip(python_version: str = "3.11", skip_install: bool = False) -> Path:
    if not skip_install:
        if BUILD_DIR.exists():
            shutil.rmtree(BUILD_DIR)
        BUILD_DIR.mkdir(parents=True, exist_ok=True)

        print(f"Installing Linux x86_64 wheels for Python {python_version} into {BUILD_DIR} ...")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--requirement",
                str(REQ_FILE),
                "--target",
                str(BUILD_DIR),
                "--platform",
                "manylinux2014_x86_64",
                "--implementation",
                "cp",
                "--python-version",
                python_version,
                "--only-binary=:all:",
                "--upgrade",
            ],
            check=True,
        )

    # Copy application code, statutory markdown knowledge base, and static frontend UI
    shutil.copytree(ROOT_DIR / "app", BUILD_DIR / "app", dirs_exist_ok=True)
    shutil.copytree(ROOT_DIR / "data", BUILD_DIR / "data", dirs_exist_ok=True)
    if (ROOT_DIR / "frontend").exists():
        shutil.copytree(ROOT_DIR / "frontend", BUILD_DIR / "frontend", dirs_exist_ok=True)

    # Strip caches, dist-info, test suites, and unused pdfplumber visual rendering binaries
    for top_dir in PRUNE_TOP_LEVEL_DIRS:
        target = BUILD_DIR / top_dir
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    for pattern in ("__pycache__", "*.pyc", "*.dist-info", "tests"):
        for path in BUILD_DIR.rglob(pattern):
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    print(f"Creating {ZIP_PATH} ...")
    with zipfile.ZipFile(
        ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for file_path in BUILD_DIR.rglob("*"):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(BUILD_DIR))

    zip_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    unzipped_mb = sum(f.stat().st_size for f in BUILD_DIR.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"Built {ZIP_PATH} (zip: {zip_mb:.2f} MB | unzipped: {unzipped_mb:.2f} MB)")
    return ZIP_PATH


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build AWS Lambda deployment zip.")
    parser.add_argument("--python-version", default="3.11")
    parser.add_argument("--skip-install", action="store_true")
    args = parser.parse_args()
    build_zip(python_version=args.python_version, skip_install=args.skip_install)
