#!/usr/bin/env python3
"""
Download Orthrus model files from HuggingFace mirror.
Supports resume for slow/unreliable connections.
"""

import os
import sys
import time
import json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError

MODEL_ID = "chiennv/Orthrus-Qwen3-1.7B"
MIRROR_BASE = "https://hf-mirror.com"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models"
CHUNK_SIZE = 8 * 1024 * 1024  # 8MB chunks

REQUIRED_FILES = [
    "config.json",
    "modeling_orthrus.py",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
]

# Large files that need progress tracking
LARGE_FILES = [
    "model.safetensors",
]

ALL_FILES = REQUIRED_FILES + LARGE_FILES


def download_file(url: str, dest: Path, resume: bool = True):
    """Download a file with resume support."""
    start_byte = 0
    if resume and dest.exists():
        start_byte = dest.stat().st_size
        if start_byte > 0:
            print(f"  Resuming from {start_byte / (1024*1024):.1f} MB...")

    headers = {}
    if start_byte > 0:
        headers["Range"] = f"bytes={start_byte}-"

    req = Request(url, headers=headers)

    try:
        with urlopen(req, timeout=300) as response:
            total_size = int(response.headers.get("Content-Length", 0))
            if total_size == 0 and start_byte > 0:
                # Server doesn't support range, restart
                print(f"  Server doesn't support resume, restarting...")
                start_byte = 0
                req = Request(url)
                with urlopen(req, timeout=300) as response2:
                    total_size = int(response2.headers.get("Content-Length", 0))
                    mode = "wb"
                    start_byte = 0
            else:
                mode = "ab" if start_byte > 0 else "wb"

            if total_size > 0:
                total_str = f"{total_size / (1024*1024):.1f}MB"
            else:
                total_str = "unknown"

            downloaded = start_byte
            last_report = time.time()

            with open(dest, mode) as f:
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    if now - last_report > 2:  # Report every 2 seconds
                        progress = ""
                        if total_size > 0:
                            pct = downloaded / total_size * 100
                            speed = (downloaded - start_byte) / (now - last_report + 0.01) / (1024*1024)
                            progress = f" {pct:.1f}% ({downloaded/(1024*1024):.1f}/{total_str}MB, {speed:.1f}MB/s)"
                        else:
                            progress = f" ({downloaded/(1024*1024):.1f}MB)"
                        print(f"\r  Downloading...{progress}", end="", flush=True)
                        last_report = now

            print(f"\r  Downloaded: {downloaded/(1024*1024):.1f}MB  {'':<20}")

    except Exception as e:
        print(f"\n  Error downloading {dest.name}: {e}")
        raise


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {MODEL_ID} to {OUTPUT_DIR}")
    print("=" * 50)

    success = 0
    failed = []

    for filename in ALL_FILES:
        url = f"{MIRROR_BASE}/{MODEL_ID}/resolve/main/{filename}"
        dest = OUTPUT_DIR / filename

        if dest.exists() and filename not in LARGE_FILES:
            print(f"[SKIP] {filename} (already exists)")
            success += 1
            continue

        print(f"\n[{success}/{len(ALL_FILES)}] Downloading {filename}...")
        try:
            download_file(url, dest)
            success += 1
        except Exception as e:
            failed.append(filename)
            print(f"  FAILED: {e}")

    print("\n" + "=" * 50)
    print(f"Download complete: {success}/{len(ALL_FILES)} files")

    if failed:
        print(f"Failed files: {', '.join(failed)}")
        sys.exit(1)

    # Verify key files
    config_path = OUTPUT_DIR / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        print(f"\nModel config verified:")
        print(f"  Architecture: {config.get('architectures')}")
        print(f"  Parameters: {config.get('hidden_size')} hidden, {config.get('num_hidden_layers')} layers")
        print(f"  Vocab size: {config.get('vocab_size')}")

    return 0


if __name__ == "__main__":
    main()
