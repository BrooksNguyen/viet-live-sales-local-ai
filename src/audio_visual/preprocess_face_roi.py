#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tien xu ly toa do khuon mat & vung mieng bang MediaPipe / OpenCV (CPU), xuat tep .npz."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Optional, Tuple


def detect_face_bbox_bgr(frame_bgr, cascade=None, mp_detector=None) -> Optional[Tuple[int, int, int, int]]:
    """Phat hien khung khuon mat (x1, y1, x2, y2) tuong thich ca MediaPipe 0.10.x va 1.x + OpenCV."""
    import cv2  # type: ignore

    height, width = frame_bgr.shape[:2]
    if mp_detector is not None:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = mp_detector.process(frame_rgb)
        if getattr(result, "detections", None):
            bbox = result.detections[0].location_data.relative_bounding_box
            x1 = max(0, int(bbox.xmin * width))
            y1 = max(0, int(bbox.ymin * height))
            x2 = min(width, int((bbox.xmin + bbox.width) * width))
            y2 = min(height, int((bbox.ymin + bbox.height) * height))
            if x2 > x1 + 20 and y2 > y1 + 20:
                return (x1, y1, x2, y2)

    if cascade is not None and not cascade.empty():
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) > 0:
            x, y, w, h = max(faces, key=lambda rect: int(rect[2]) * int(rect[3]))
            return (int(x), int(y), int(x + w), int(y + h))

    return None


def _create_legacy_mp_detector():
    """Khoi tao MediaPipe solutions.face_detection neu phien ban mediapipe ho tro."""
    try:
        import mediapipe as mp  # type: ignore

        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "face_detection"):
            return solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)
    except Exception:
        return None
    return None


def extract_face_roi_cache(video_path: Path, out_npz_path: Path, roi_size: int = 256) -> dict:
    """Doc video nhan vat mau, trich xuat bbox tung frame va luu ra tep .npz."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 480)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    mp_detector = _create_legacy_mp_detector()

    bboxes: List[Tuple[int, int, int, int]] = []
    default_center_box = (
        int(width * 0.25),
        int(height * 0.16),
        int(width * 0.75),
        int(height * 0.72),
    )
    last_box: Optional[Tuple[int, int, int, int]] = None

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            box = detect_face_bbox_bgr(frame_bgr, cascade=cascade, mp_detector=mp_detector)
            if box is None:
                box = last_box or default_center_box
            last_box = box
            bboxes.append(box)
    finally:
        cap.release()
        if mp_detector is not None and hasattr(mp_detector, "close"):
            mp_detector.close()

    if not bboxes:
        bboxes.append(default_center_box)

    out_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_npz_path),
        bboxes=np.array(bboxes, dtype=np.int32),
        fps=np.array([fps], dtype=np.float32),
        roi_size=np.array([roi_size], dtype=np.int32),
    )
    return {"frames": len(bboxes), "fps": fps, "roi_size": roi_size, "output": str(out_npz_path)}


def generate_sample_avatar_video(
    video_path: Path,
    duration_sec: float = 3.0,
    fps: float = 25.0,
    size: Tuple[int, int] = (480, 480),
) -> Path:
    """Tao video nhan vat mau chinh dien (Idle Loop, nhay mat tu nhien) khi chua co video quay that."""
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    video_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = size
    total_frames = max(25, int(round(duration_sec * fps)))
    raw_path = video_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    cx, cy = width // 2, int(height * 0.43)
    for idx in range(total_frames):
        t = idx / fps
        breath_dy = int(round(2.0 * math.sin(2.0 * math.pi * t / max(duration_sec, 1.0))))
        frame = np.full((height, width, 3), (248, 245, 240), dtype=np.uint8)

        # Studio background header & torso
        cv2.rectangle(frame, (0, 0), (width, 54), (138, 58, 30), -1)
        cv2.ellipse(frame, (cx, height + 15), (155, 130), 0, 180, 360, (140, 70, 35), -1)
        cv2.rectangle(frame, (cx - 26, cy + 95 + breath_dy), (cx + 26, cy + 135 + breath_dy), (200, 212, 232), -1)

        # Hair & head
        cv2.ellipse(frame, (cx, cy - 12 + breath_dy), (104, 118), 0, 0, 360, (45, 40, 38), -1)
        cv2.ellipse(frame, (cx, cy + 4 + breath_dy), (88, 104), 0, 0, 360, (206, 218, 238), -1)

        # Eyebrows & natural blink cycle
        is_blink = (idx % 62) in (28, 29, 30)
        eye_y = cy - 18 + breath_dy
        cv2.line(frame, (cx - 50, eye_y - 18), (cx - 20, eye_y - 20), (50, 45, 42), 3, cv2.LINE_AA)
        cv2.line(frame, (cx + 20, eye_y - 20), (cx + 50, eye_y - 18), (50, 45, 42), 3, cv2.LINE_AA)
        if is_blink:
            cv2.line(frame, (cx - 46, eye_y), (cx - 22, eye_y), (45, 45, 45), 3, cv2.LINE_AA)
            cv2.line(frame, (cx + 22, eye_y), (cx + 46, eye_y), (45, 45, 45), 3, cv2.LINE_AA)
        else:
            cv2.circle(frame, (cx - 34, eye_y), 9, (40, 38, 36), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 34, eye_y), 9, (40, 38, 36), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx - 31, eye_y - 3), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx + 37, eye_y - 3), 3, (255, 255, 255), -1, cv2.LINE_AA)

        # Nose & closed smiling mouth in idle state
        cv2.line(frame, (cx, eye_y + 10), (cx - 4, eye_y + 34), (165, 175, 195), 2, cv2.LINE_AA)
        mouth_y = cy + 48 + breath_dy
        cv2.ellipse(frame, (cx, mouth_y), (24, 6), 0, 0, 180, (95, 85, 175), 3, cv2.LINE_AA)
        writer.write(frame)

    writer.release()

    # Re-encode to browser-compatible H.264 yuv420p if FFmpeg is available
    from src.audio_visual.lipsync_engine import resolve_ffmpeg_binary
    import subprocess

    ffmpeg_bin = resolve_ffmpeg_binary()
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode == 0 and video_path.exists():
            raw_path.unlink(missing_ok=True)
            return video_path

    raw_path.replace(video_path)
    return video_path


def ensure_sample_avatar_assets(
    video_path: Path,
    npz_path: Path,
    roi_size: int = 256,
) -> dict:
    """Dam bao luon co sample_avatar.mp4 va mouth_roi_256.npz hop le tren may cuc bo."""
    if not video_path.exists():
        generate_sample_avatar_video(video_path)
    if not npz_path.exists():
        return extract_face_roi_cache(video_path, npz_path, roi_size=roi_size)
    return {"video": str(video_path), "output": str(npz_path), "roi_size": roi_size}


def main() -> None:
    parser = argparse.ArgumentParser(description="Trich xuat cache toa do khuon mat .npz bang MediaPipe/OpenCV")
    parser.add_argument("--video", type=Path, required=True, help="Duong dan sample_avatar.mp4")
    parser.add_argument("--out", type=Path, required=True, help="Duong dan tep .npz dau ra")
    parser.add_argument("--roi-size", type=int, default=256, help="Kich thuoc ROI tham chieu")
    parser.add_argument(
        "--generate-if-missing",
        action="store_true",
        help="Tu sinh video nhan vat mau neu sample_avatar.mp4 chua ton tai",
    )
    args = parser.parse_args()
    if args.generate_if_missing and not args.video.exists():
        generate_sample_avatar_video(args.video)
    summary = extract_face_roi_cache(args.video, args.out, roi_size=args.roi_size)
    print(f"Da xuat cache ROI: {summary}")


if __name__ == "__main__":
    main()
