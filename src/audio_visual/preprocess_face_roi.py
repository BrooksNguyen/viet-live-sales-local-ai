#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tien xu ly toa do khuon mat & vung mieng bang MediaPipe (CPU), xuat tep .npz."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple


def _detect_with_mediapipe(frame_rgb) -> Optional[Tuple[int, int, int, int]]:
    try:
        import mediapipe as mp  # type: ignore
    except ImportError:
        return None
    height, width = frame_rgb.shape[:2]
    mp_face = mp.solutions.face_detection
    with mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5) as detector:
        result = detector.process(frame_rgb)
    if not result.detections:
        return None
    bbox = result.detections[0].location_data.relative_bounding_box
    x1 = max(0, int(bbox.xmin * width))
    y1 = max(0, int(bbox.ymin * height))
    x2 = min(width, int((bbox.xmin + bbox.width) * width))
    y2 = min(height, int((bbox.ymin + bbox.height) * height))
    return (x1, y1, x2, y2)


def _detect_with_haar(frame_gray, cascade) -> Optional[Tuple[int, int, int, int]]:
    faces = cascade.detectMultiScale(frame_gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    return (int(x), int(y), int(x + w), int(y + h))


def extract_face_roi_cache(video_path: Path, out_npz_path: Path, roi_size: int = 256) -> dict:
    """Doc video nhan vat mau, trich xuat bbox tung frame va luu ra tep .npz."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    bboxes: List[Tuple[int, int, int, int]] = []
    last_box: Optional[Tuple[int, int, int, int]] = None

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        box = _detect_with_mediapipe(frame_rgb)
        if box is None:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            box = _detect_with_haar(gray, cascade)
        if box is None:
            box = last_box or (0, 0, frame_bgr.shape[1], frame_bgr.shape[0])
        last_box = box
        bboxes.append(box)
    cap.release()

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz_path),
        bboxes=np.array(bboxes, dtype=np.int32),
        fps=np.array([fps], dtype=np.float32),
        roi_size=np.array([roi_size], dtype=np.int32),
    )
    return {"frames": len(bboxes), "fps": fps, "roi_size": roi_size, "output": str(out_npz_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Trich xuat cache toa do khuon mat .npz bang MediaPipe/OpenCV")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan sample_avatar.mp4")
    parser.add_argument("--out", type=Path, required=True, help="Duong dan tep .npz dau ra")
    parser.add_argument("--roi-size", type=int, default=256, help="Kich thuoc ROI tham chieu")
    args = parser.parse_args()
    summary = extract_face_roi_cache(args.video, args.out, roi_size=args.roi_size)
    print(f"Da xuat cache ROI: {summary}")


if __name__ == "__main__":
    main()
