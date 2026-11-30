#!/usr/bin/env python
"""One-command local visual demo for the Churn Risk Console.

Run from the project root:

    python scripts/run_demo.py

The script checks for trained artifacts, trains only if the dataset is present,
starts FastAPI on 127.0.0.1, opens the browser, and stops the server on exit.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "churn_model.keras"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.joblib"
DATA_PATH = ROOT / "data" / "raw" / "telco_churn.csv"


def artifacts_ready() -> bool:
    return MODEL_PATH.exists() and PREPROCESSOR_PATH.exists()


def ensure_artifacts() -> bool:
    if artifacts_ready():
        return True

    if not DATA_PATH.exists():
        print("Missing trained model artifacts.")
        print(f"Expected: {MODEL_PATH}")
        print(f"Expected: {PREPROCESSOR_PATH}")
        print(f"No dataset found at {DATA_PATH}.")
        print("Download data/raw/telco_churn.csv (see data/README.md), then run: python -m src.train")
        return False

    print("Trained artifacts are missing; training from data/raw/telco_churn.csv first...")
    subprocess.run([sys.executable, "-m", "src.train"], cwd=ROOT, check=True)
    return artifacts_ready()


def wait_ready(url: str, timeout_seconds: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(0.25)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a one-command local visual demo of the Churn Risk Console."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host for the FastAPI server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for the FastAPI server.")
    parser.add_argument("--no-open", action="store_true", help="Do not open a browser automatically.")
    args = parser.parse_args()

    host = args.host
    port = args.port
    url = f"http://{host}:{port}/"

    if not ensure_artifacts():
        return 1

    python = shutil.which(sys.executable) or sys.executable
    command = [
        python,
        "-m",
        "uvicorn",
        "src.api.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]

    print(f"Starting Churn Risk Console at {url}")
    print("Press Ctrl+C to stop.")
    process = subprocess.Popen(command, cwd=ROOT)

    try:
        if wait_ready(f"http://{host}:{port}/health"):
            if not args.no_open:
                webbrowser.open(url)
        else:
            print("Server did not become ready in time; check the output above.")

        while process.poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping demo server.")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()

    return process.returncode or 0


if __name__ == "__main__":
    raise SystemExit(main())
