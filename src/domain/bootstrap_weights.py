#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cong cu tai tu dong trong so ONNX (Piper-VN & Wav2Lip-96) da nen tang (Windows / macOS / Linux)."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

from src.domain.schemas import PROJECT_ROOT


WEIGHT_ARTIFACTS: Tuple[Tuple[str, str, int], ...] = (
    (
        "weights/tts_onnx/vi_VN-vais1000-medium.onnx",
        "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx",
        10_000_000,
    ),
    (
        "weights/tts_onnx/vi_VN-vais1000-medium.onnx.json",
        "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json",
        1_000,
    ),
    (
        "weights/lipsync_onnx/wav2lip_96.onnx",
        "https://huggingface.co/bluefoxcreation/Wav2lip-Onnx/resolve/main/wav2lip.onnx",
        50_000_000,
    ),
)


def inspect_local_weights(root: Path = PROJECT_ROOT) -> List[Dict[str, object]]:
    """Kiem tra trang thai cac tep trong so ONNX cuc bo."""
    report: List[Dict[str, object]] = []
    for rel_path, url, min_bytes in WEIGHT_ARTIFACTS:
        target = root / rel_path
        exists = target.exists() and target.stat().st_size >= min_bytes
        size_mb = round(target.stat().st_size / (1024 * 1024), 2) if target.exists() else 0.0
        report.append(
            {
                "path": rel_path,
                "url": url,
                "ready": exists,
                "size_mb": size_mb,
            }
        )
    return report


def ensure_local_weights(root: Path = PROJECT_ROOT, force: bool = False) -> List[Dict[str, object]]:
    """Tai cac tep trong so ONNX con thieu ve thu muc weights/."""
    for rel_path, url, min_bytes in WEIGHT_ARTIFACTS:
        target = root / rel_path
        if not force and target.exists() and target.stat().st_size >= min_bytes:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_suffix(target.suffix + ".part")
        print(f"[Bootstrap] Downloading {rel_path} from {url} ...")
        urllib.request.urlretrieve(url, str(tmp_target))
        if tmp_target.stat().st_size < min_bytes:
            tmp_target.unlink(missing_ok=True)
            raise RuntimeError(f"Tep tai ve qua nho hoac loi: {rel_path}")
        tmp_target.replace(target)
    return inspect_local_weights(root=root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiem tra & tai trong so ONNX cho Golden Stack v2.0")
    parser.add_argument("--check-only", action="store_true", help="Chi kiem tra trang thai khong tai")
    parser.add_argument("--force", action="store_true", help="Tai lai du tep da ton tai")
    args = parser.parse_args()

    status = inspect_local_weights() if args.check_only else ensure_local_weights(force=args.force)
    for item in status:
        mark = "READY" if item["ready"] else "MISSING"
        print(f"[{mark}] {item['path']} ({item['size_mb']} MB)")


if __name__ == "__main__":
    main()
