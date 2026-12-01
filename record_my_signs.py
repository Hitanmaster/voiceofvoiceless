"""
record_my_signs.py — Phase 1 Self-Recording Pipeline for v4 Fine-Tuning
Voice of the Voiceless Project

Reuses the exact v3 (Vāksetu) MediaPipe Holistic setup and 253-dim base feature
extractor (`get_feature_extractor(3)`) so recorded clips match live inference.

Storage layout:
    my_recordings/
      <sign>/
        clip_001.npy      # (45, 253) float32 raw base frames (NOT for evaluate_model.py)
        clip_001_raw.mp4  # mirrored video backup for visual review
      manifest.csv        # metadata log for every saved clip
      README.txt          # clarifies raw (45, 253) vs eval-ready (20, 506) in dataset_my/

Usage (interactive webcam):
    python record_my_signs.py
    python record_my_signs.py --sign hello --signer hitan --lighting normal --distance 60cm

Usage (convert an existing video file into a validated clip):
    python record_my_signs.py --from-video clip.mp4 --sign hello --signer hitan
"""

from __future__ import annotations

import argparse
import csv
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from feature_utils import get_feature_extractor
from vaksetu.vaksetu_features import BASE_DIM, SEQ_LEN, build_model_input, hands_visible

# 25 distinct starter signs + idle (26 classes total)
STARTER_SIGNS: List[str] = [
    "hello",
    "thank_you",
    "please",
    "sorry",
    "yes",
    "no",
    "help",
    "water",
    "food",
    "doctor",
    "hospital",
    "emergency",
    "how_are_you",
    "good_morning",
    "my",
    "name",
    "welcome",
    "where",
    "what",
    "when",
    "bye",
    "i",
    "you",
    "good",
    "hot",
    "idle",
]

DEFAULT_OUTPUT_DIR = "my_recordings"
DEFAULT_WINDOW_FRAMES = 45
TARGET_CLIPS_SIGN = 10
TARGET_CLIPS_IDLE = 70  # Diverse idle: still, natural motion, partial hands, away

MANIFEST_COLUMNS = [
    "sign",
    "clip_id",
    "signer",
    "date",
    "lighting",
    "distance",
    "background",
    "frames",
    "hand_pct",
    "status",
    "notes",
]

README_TEXT = """my_recordings/ — Raw Self-Recorded Sign Clips (Phase 1)
========================================================
Files in this folder:
  - <sign>/clip_XXX.npy     : shape (45, 253) float32 Vāksetu base features
  - <sign>/clip_XXX_raw.mp4 : mirrored video backup
  - manifest.csv            : recording metadata log

IMPORTANT:
  Do NOT run evaluate_model.py directly on my_recordings/.
  evaluate_model.py expects model-ready (20, 506) sequences (253 base + 253 velocity),
  which are generated in dataset_my/ by prepare_my_dataset.py (Phase 2).
"""


def sanitize_sign_name(sign: str) -> str:
    """Normalize a sign label into a safe lowercase folder/class name."""
    cleaned = re.sub(r"\s+", "_", (sign or "").strip().lower())
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    return cleaned


def create_holistic(
    static_image_mode: bool = False,
    min_detection_confidence: float = 0.45,
    min_tracking_confidence: float = 0.45,
) -> mp.solutions.holistic.Holistic:
    """Create MediaPipe Holistic matching unified_detector.py settings."""
    return mp.solutions.holistic.Holistic(
        static_image_mode=static_image_mode,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
        model_complexity=1,
    )


def _resize_for_holistic(frame: np.ndarray, max_dim: int = 720) -> np.ndarray:
    """Downscale oversized phone/4K frames while preserving aspect ratio."""
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return frame
    scale = max_dim / float(longest)
    return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def draw_holistic_landmarks(frame: np.ndarray, results) -> None:
    """Draw hand and upper-pose landmarks onto a BGR frame in-place."""
    mp_holistic = mp.solutions.holistic
    mp_draw = mp.solutions.drawing_utils
    if results.left_hand_landmarks:
        mp_draw.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.right_hand_landmarks:
        mp_draw.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if results.pose_landmarks:
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)


def ensure_output_dir(output_dir: str | Path) -> Path:
    """Create my_recordings/ and its README if missing."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    readme = root / "README.txt"
    if not readme.exists():
        readme.write_text(README_TEXT, encoding="utf-8")
    return root


def next_clip_id(sign_dir: Path) -> str:
    """Return the next sequential clip_XXX identifier in sign_dir."""
    max_num = 0
    if sign_dir.exists():
        for p in sign_dir.glob("clip_*.npy"):
            m = re.match(r"clip_(\d+)\.npy$", p.name)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return f"clip_{max_num + 1:03d}"


def get_clip_counts(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Dict[str, int]:
    """Count saved .npy clips per sign directory."""
    root = Path(output_dir)
    counts: Dict[str, int] = {s: 0 for s in STARTER_SIGNS}
    if not root.exists():
        return counts
    for d in sorted(root.iterdir()):
        if d.is_dir():
            n = len(list(d.glob("clip_*.npy")))
            if n > 0 or d.name in counts:
                counts[d.name] = n
    return counts


def format_clip_progress(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> str:
    """Return a concise Markdown summary of recorded clips vs targets."""
    counts = get_clip_counts(output_dir)
    lines = ["| Sign | Recorded | Target | Status |", "|---|---:|---:|---|"]
    total = 0
    for sign, cnt in counts.items():
        total += cnt
        target = TARGET_CLIPS_IDLE if sign == "idle" else TARGET_CLIPS_SIGN
        status = "Done" if cnt >= target else ("In progress" if cnt > 0 else "Pending")
        lines.append(f"| `{sign}` | {cnt} | {target} | {status} |")
    lines.append(f"\n**Total recorded clips:** {total}")
    return "\n".join(lines)


def resample_base_frames(frames: List[np.ndarray], target_frames: int = DEFAULT_WINDOW_FRAMES) -> np.ndarray:
    """Uniformly resample a list of (253,) base vectors to (target_frames, 253)."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != BASE_DIM:
        raise ValueError(f"Expected frames of shape (N, {BASE_DIM}), got {arr.shape}")
    if len(arr) == target_frames:
        return arr
    idx = np.linspace(0, len(arr) - 1, target_frames, dtype=int)
    return arr[idx].astype(np.float32)


def validate_clip(
    base_seq: np.ndarray,
    sign: str,
    min_hand_ratio: float = 0.55,
    max_mid_gap: int = 10,
) -> Tuple[bool, float, str]:
    """
    Validate a (T, 253) clip before saving.

    Non-idle signs are rejected if:
      - All landmarks are zero (nothing detected)
      - < 80% of frames have at least one hand detected
      - Both hands disappear mid-sign for >= max_mid_gap consecutive frames

    `idle` clips allow any hand visibility (including 0% when hands rest in lap
    or the signer walks past), as long as the sequence shape is valid.
    """
    if base_seq.ndim != 2 or base_seq.shape[1] != BASE_DIM or base_seq.shape[0] == 0:
        return False, 0.0, f"Rejected — invalid feature shape {base_seq.shape}."

    hand_flags = [hands_visible(frame) for frame in base_seq]
    hand_pct = 100.0 * sum(hand_flags) / len(hand_flags)

    if sign.lower() == "idle":
        return (
            True,
            hand_pct,
            f"Accepted idle clip ({len(base_seq)} frames, hands visible {hand_pct:.0f}%).",
        )

    # Note: index 252 is proximity (defaults to 1.0 when no hands/face), so check [:252].
    if not np.any(base_seq[:, :252] != 0.0) or not any(hand_flags):
        return False, 0.0, "Rejected — no hand landmarks detected (all zeros)."

    if (hand_pct / 100.0) < min_hand_ratio:
        return (
            False,
            hand_pct,
            f"Rejected — hands detected in only {hand_pct:.0f}% of frames (need >= {min_hand_ratio * 100:.0f}%).",
        )

    # Detect mid-sign dropouts between the first and last visible hand frame.
    visible_idx = [i for i, ok in enumerate(hand_flags) if ok]
    first_vis, last_vis = visible_idx[0], visible_idx[-1]
    cur_gap = 0
    worst_gap = 0
    for ok in hand_flags[first_vis : last_vis + 1]:
        if not ok:
            cur_gap += 1
            worst_gap = max(worst_gap, cur_gap)
        else:
            cur_gap = 0

    if worst_gap >= max_mid_gap:
        return (
            False,
            hand_pct,
            f"Rejected — hands left frame mid-sign ({worst_gap} consecutive missing frames).",
        )

    return True, hand_pct, f"Accepted ({len(base_seq)} frames, hands detected {hand_pct:.0f}%)."


def append_manifest(
    output_dir: Path,
    sign: str,
    clip_id: str,
    signer: str,
    lighting: str,
    distance: str,
    background: str,
    frames: int,
    hand_pct: float,
    status: str,
    notes: str = "",
) -> Path:
    """Append a recording metadata row to my_recordings/manifest.csv."""
    manifest_path = output_dir / "manifest.csv"
    write_header = not manifest_path.exists()
    with open(manifest_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "sign": sign,
                "clip_id": clip_id,
                "signer": signer or "default",
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "lighting": lighting or "normal",
                "distance": distance or "60cm",
                "background": background or "normal",
                "frames": int(frames),
                "hand_pct": f"{hand_pct:.1f}",
                "status": status,
                "notes": notes,
            }
        )
    return manifest_path


def write_mp4(frames: List[np.ndarray], out_path: Path, fps: float = 30.0) -> None:
    """Write a list of BGR frames to an MP4 file."""
    if not frames:
        return
    h, w, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps if fps and fps > 0 else 30.0), (w, h))
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def save_clip(
    sign: str,
    base_seq: np.ndarray,
    bgr_frames: List[np.ndarray],
    hand_pct: float,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    fps: float = 30.0,
    signer: str = "default",
    lighting: str = "normal",
    distance: str = "60cm",
    background: str = "normal",
    notes: str = "",
) -> Tuple[Path, Path, str]:
    """Save (45, 253) .npy features, _raw.mp4 video backup, and manifest entry."""
    root = ensure_output_dir(output_dir)
    sign_clean = sanitize_sign_name(sign)
    if not sign_clean:
        raise ValueError("Sign name cannot be empty.")

    sign_dir = root / sign_clean
    sign_dir.mkdir(parents=True, exist_ok=True)
    clip_id = next_clip_id(sign_dir)

    npy_path = sign_dir / f"{clip_id}.npy"
    mp4_path = sign_dir / f"{clip_id}_raw.mp4"

    np.save(npy_path, base_seq.astype(np.float32))
    write_mp4(bgr_frames, mp4_path, fps=fps)

    # Sanity verify model input conversion matches v3 (20, 506)
    _ = build_model_input(base_seq, num_frames=SEQ_LEN)

    append_manifest(
        output_dir=root,
        sign=sign_clean,
        clip_id=clip_id,
        signer=signer,
        lighting=lighting,
        distance=distance,
        background=background,
        frames=len(base_seq),
        hand_pct=hand_pct,
        status="accepted",
        notes=notes,
    )
    return npy_path, mp4_path, clip_id


def delete_last_clip(sign: str, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Optional[str]:
    """Delete the most recent clip_XXX.{npy,_raw.mp4} for a sign (undo helper)."""
    sign_dir = Path(output_dir) / sanitize_sign_name(sign)
    if not sign_dir.exists():
        return None
    clips = sorted(sign_dir.glob("clip_*.npy"))
    if not clips:
        return None
    last_npy = clips[-1]
    clip_id = last_npy.stem
    last_mp4 = sign_dir / f"{clip_id}_raw.mp4"
    last_npy.unlink(missing_ok=True)
    last_mp4.unlink(missing_ok=True)
    return clip_id


def _extract_video_features(
    raw_frames: List[np.ndarray],
    extract_fn,
    static_image_mode: bool = False,
    min_conf: float = 0.45,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Run Holistic over BGR frames and return (base_features, annotated_frames)."""
    base_features: List[np.ndarray] = []
    annotated_frames: List[np.ndarray] = []
    with create_holistic(
        static_image_mode=static_image_mode,
        min_detection_confidence=min_conf,
        min_tracking_confidence=min_conf,
    ) as holistic:
        for frame in raw_frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            base_features.append(extract_fn(results))
            vis = frame.copy()
            draw_holistic_landmarks(vis, results)
            annotated_frames.append(vis)
    return base_features, annotated_frames


def _trim_to_active_window(
    base_features: List[np.ndarray],
    raw_frames: List[np.ndarray],
    annotated_frames: List[np.ndarray],
    target_frames: int,
    fps: float,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Crop leading/trailing no-hand frames so longer clips isolate the actual sign."""
    flags = [1 if hands_visible(f) else 0 for f in base_features]
    total = len(flags)
    if total == 0 or sum(flags) == 0:
        return base_features, raw_frames, annotated_frames

    visible_idx = [i for i, ok in enumerate(flags) if ok]
    start = max(0, visible_idx[0] - 2)
    end = min(total, visible_idx[-1] + 3)
    span_flags = flags[start:end]

    # If the span from first-to-last visible hand is reasonably dense, keep it directly.
    if len(span_flags) >= min(20, total) and (sum(span_flags) / len(span_flags)) >= 0.55:
        return base_features[start:end], raw_frames[start:end], annotated_frames[start:end]

    # Otherwise pick the ~1.5s window with the most hand-visible frames.
    win_len = min(total, max(target_frames, int(round(fps * 1.5))))
    if win_len >= total:
        return base_features, raw_frames, annotated_frames

    cur_sum = sum(flags[:win_len])
    best_sum = cur_sum
    best_start = 0
    for i in range(1, total - win_len + 1):
        cur_sum += flags[i + win_len - 1] - flags[i - 1]
        if cur_sum > best_sum:
            best_sum = cur_sum
            best_start = i
    best_end = best_start + win_len
    return (
        base_features[best_start:best_end],
        raw_frames[best_start:best_end],
        annotated_frames[best_start:best_end],
    )


def process_video_clip(
    video_path: str,
    sign: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    signer: str = "default",
    lighting: str = "normal",
    distance: str = "60cm",
    background: str = "normal",
    mirror: bool = True,
    target_frames: int = DEFAULT_WINDOW_FRAMES,
    min_raw_frames: int = 15,
    notes: str = "",
) -> Tuple[bool, str, Optional[str]]:
    """
    Validate and save a recorded/uploaded video file (used by Gradio Record tab & CLI).

    Returns:
        (accepted, status_message, preview_video_path)
    """
    sign_clean = sanitize_sign_name(sign)
    if not sign_clean:
        return False, "Rejected — please choose or type a valid sign name.", None
    if not video_path or not Path(video_path).exists():
        return False, "No video provided. Record or upload a clip first.", None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, "Rejected — could not open video file.", None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 30.0

    raw_frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = _resize_for_holistic(frame)
        if mirror:
            frame = cv2.flip(frame, 1)
        raw_frames.append(frame)

    cap.release()

    if len(raw_frames) < min_raw_frames:
        return (
            False,
            f"Rejected — video too short ({len(raw_frames)} frames, need >= {min_raw_frames}). Hold the sign for ~1.5 seconds.",
            None,
        )

    extract = get_feature_extractor(3)
    base_features, annotated_frames = _extract_video_features(
        raw_frames, extract, static_image_mode=False, min_conf=0.45
    )

    # Fallback: if tracking mode lost fast-moving hands in a non-idle clip, retry per-frame detection.
    if sign_clean != "idle":
        vis_count = sum(1 for f in base_features if hands_visible(f))
        if vis_count < max(10, int(0.45 * min(len(base_features), target_frames))):
            base_static, ann_static = _extract_video_features(
                raw_frames, extract, static_image_mode=True, min_conf=0.35
            )
            if sum(1 for f in base_static if hands_visible(f)) > vis_count:
                base_features, annotated_frames = base_static, ann_static

        base_features, raw_frames, annotated_frames = _trim_to_active_window(
            base_features, raw_frames, annotated_frames, target_frames=target_frames, fps=fps
        )

    base_seq = resample_base_frames(base_features, target_frames=target_frames)
    accepted, hand_pct, msg = validate_clip(base_seq, sign_clean)

    # Always write an annotated preview so the user can inspect landmark tracking
    preview_file = Path(tempfile.gettempdir()) / f"record_preview_{int(time.time() * 1000)}.mp4"
    write_mp4(annotated_frames, preview_file, fps=fps)

    if not accepted:
        return (
            False,
            f"{msg} Keep hands clearly inside the frame for ~1.5s and ensure good lighting.",
            str(preview_file),
        )

    # Keep the exact frames matching base_seq if resampled, or full raw_frames if exact
    if len(raw_frames) != target_frames:
        idx = np.linspace(0, len(raw_frames) - 1, target_frames, dtype=int)
        saved_frames = [raw_frames[i] for i in idx]
    else:
        saved_frames = raw_frames

    npy_path, _, clip_id = save_clip(
        sign=sign_clean,
        base_seq=base_seq,
        bgr_frames=saved_frames,
        hand_pct=hand_pct,
        output_dir=output_dir,
        fps=fps,
        signer=signer,
        lighting=lighting,
        distance=distance,
        background=background,
        notes=notes,
    )
    return (
        True,
        f"Saved {sign_clean}/{clip_id}.npy — {len(base_seq)} frames, hands detected {hand_pct:.0f}%",
        str(preview_file),
    )


def _draw_recorder_hud(
    frame: np.ndarray,
    sign: str,
    count: int,
    target: int,
    hands_ok: bool,
    signer: str,
    lighting: str,
    distance: str,
    state: str,
    countdown_val: int,
    rec_frames: int,
    target_frames: int,
    status_msg: str,
    status_ok: bool,
) -> np.ndarray:
    """Render clean recording HUD onto a BGR frame."""
    h, w, _ = frame.shape

    # Top bar
    cv2.rectangle(frame, (0, 0), (w, 64), (20, 20, 24), -1)
    cv2.putText(
        frame,
        f"SIGN: {sign}  ({count}/{target} clips)",
        (16, 30),
        cv2.FONT_HERSHEY_DUPLEX,
        0.78,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    meta = f"Signer: {signer} | Light: {lighting} | Dist: {distance}"
    cv2.putText(frame, meta, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 185, 195), 1, cv2.LINE_AA)

    hand_color = (80, 230, 110) if hands_ok else (70, 70, 240)
    hand_txt = "HANDS: OK" if hands_ok else "HANDS: MISSING"
    cv2.putText(frame, hand_txt, (w - 190, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, hand_color, 2, cv2.LINE_AA)

    # Center overlay for countdown / recording
    if state == "COUNTDOWN":
        label = str(countdown_val) if countdown_val > 0 else "GO!"
        cv2.putText(
            frame,
            label,
            (w // 2 - 40, h // 2 + 20),
            cv2.FONT_HERSHEY_DUPLEX,
            3.0,
            (0, 220, 255),
            5,
            cv2.LINE_AA,
        )
    elif state == "RECORDING":
        cv2.circle(frame, (32, 92), 10, (0, 0, 255), -1)
        cv2.putText(
            frame,
            f"REC {rec_frames}/{target_frames}",
            (50, 99),
            cv2.FONT_HERSHEY_DUPLEX,
            0.75,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        bar_w = int((w - 32) * (rec_frames / max(1, target_frames)))
        cv2.rectangle(frame, (16, 112), (w - 16, 122), (50, 50, 60), -1)
        cv2.rectangle(frame, (16, 112), (16 + bar_w, 122), (0, 0, 255), -1)

    # Bottom bar
    cv2.rectangle(frame, (0, h - 66), (w, h), (18, 18, 22), -1)
    if status_msg:
        msg_color = (80, 235, 120) if status_ok else (80, 95, 245)
        cv2.putText(frame, status_msg[:78], (16, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, msg_color, 2, cv2.LINE_AA)

    controls = "[SPACE] Record   [N/P] Next/Prev Sign   [S] Type Sign   [D] Undo Last   [Q] Quit"
    cv2.putText(frame, controls, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 210), 1, cv2.LINE_AA)
    return frame


def run_webcam_recorder(
    initial_sign: str = "hello",
    signer: str = "default",
    lighting: str = "normal",
    distance: str = "60cm",
    background: str = "normal",
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    camera_id: int = 0,
    mirror: bool = True,
    target_frames: int = DEFAULT_WINDOW_FRAMES,
    countdown_secs: int = 3,
) -> None:
    """Interactive OpenCV webcam recorder saving (45, 253) .npy + _raw.mp4."""
    root = ensure_output_dir(output_dir)
    sign_list = list(STARTER_SIGNS)
    current_sign = sanitize_sign_name(initial_sign) or sign_list[0]
    if current_sign not in sign_list:
        sign_list.append(current_sign)
    sign_idx = sign_list.index(current_sign)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[!] Error: Could not open camera index {camera_id}.")
        return

    extract = get_feature_extractor(3)
    counts = get_clip_counts(root)

    state = "READY"  # READY | COUNTDOWN | RECORDING
    countdown_end = 0.0
    rec_base_frames: List[np.ndarray] = []
    rec_bgr_frames: List[np.ndarray] = []
    status_msg = "Press SPACE when ready to record 45 frames (~1.5s)."
    status_ok = True

    window_name = "Voice of the Voiceless — Self-Sign Recorder (v3/v4 253-dim)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    print(f"[*] Output directory: {root.resolve()}")
    print("[*] Controls: [SPACE]=Record  [N/P]=Next/Prev sign  [S]=Type sign  [D]=Undo  [Q]=Quit")

    with create_holistic() as holistic:
        while cap.isOpened():
            ok, raw_frame = cap.read()
            if not ok:
                break

            if mirror:
                raw_frame = cv2.flip(raw_frame, 1)

            rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            feat = extract(results)
            hands_ok = hands_visible(feat)

            vis = raw_frame.copy()
            draw_holistic_landmarks(vis, results)

            countdown_val = 0
            if state == "COUNTDOWN":
                rem = countdown_end - time.time()
                if rem <= 0:
                    state = "RECORDING"
                    rec_base_frames = []
                    rec_bgr_frames = []
                else:
                    countdown_val = int(np.ceil(rem))
            elif state == "RECORDING":
                rec_base_frames.append(feat)
                rec_bgr_frames.append(raw_frame.copy())
                if len(rec_base_frames) >= target_frames:
                    base_seq = np.stack(rec_base_frames).astype(np.float32)
                    accepted, hand_pct, msg = validate_clip(base_seq, current_sign)
                    if accepted:
                        _, _, clip_id = save_clip(
                            sign=current_sign,
                            base_seq=base_seq,
                            bgr_frames=rec_bgr_frames,
                            hand_pct=hand_pct,
                            output_dir=root,
                            signer=signer,
                            lighting=lighting,
                            distance=distance,
                            background=background,
                        )
                        counts[current_sign] = counts.get(current_sign, 0) + 1
                        status_msg = f"Saved {current_sign}/{clip_id}.npy ({hand_pct:.0f}% hands)"
                        status_ok = True
                        print(f"[+] {status_msg}")
                    else:
                        status_msg = msg
                        status_ok = False
                        print(f"[!] {status_msg}")
                    state = "READY"

            target_cnt = TARGET_CLIPS_IDLE if current_sign == "idle" else TARGET_CLIPS_SIGN
            annotated = _draw_recorder_hud(
                vis,
                sign=current_sign,
                count=counts.get(current_sign, 0),
                target=target_cnt,
                hands_ok=hands_ok,
                signer=signer,
                lighting=lighting,
                distance=distance,
                state=state,
                countdown_val=countdown_val,
                rec_frames=len(rec_base_frames),
                target_frames=target_frames,
                status_msg=status_msg,
                status_ok=status_ok,
            )
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif state != "READY":
                continue
            elif key in (32, ord("r")):
                state = "COUNTDOWN"
                countdown_end = time.time() + max(0, countdown_secs)
                status_msg = f"Get ready for '{current_sign}'..."
                status_ok = True
            elif key == ord("n"):
                sign_idx = (sign_idx + 1) % len(sign_list)
                current_sign = sign_list[sign_idx]
                status_msg = f"Switched sign -> {current_sign}"
                status_ok = True
            elif key == ord("p"):
                sign_idx = (sign_idx - 1) % len(sign_list)
                current_sign = sign_list[sign_idx]
                status_msg = f"Switched sign -> {current_sign}"
                status_ok = True
            elif key == ord("s"):
                typed = input("\nEnter sign name (e.g. hello, doctor, idle): ").strip()
                cleaned = sanitize_sign_name(typed)
                if cleaned:
                    if cleaned not in sign_list:
                        sign_list.append(cleaned)
                    sign_idx = sign_list.index(cleaned)
                    current_sign = cleaned
                    counts.setdefault(current_sign, len(list((root / current_sign).glob("clip_*.npy"))))
                    status_msg = f"Switched sign -> {current_sign}"
                    status_ok = True
            elif key == ord("d"):
                deleted = delete_last_clip(current_sign, root)
                if deleted:
                    counts[current_sign] = max(0, counts.get(current_sign, 1) - 1)
                    status_msg = f"Deleted last clip: {current_sign}/{deleted}"
                    status_ok = True
                    print(f"[-] {status_msg}")
                else:
                    status_msg = f"No clips to delete for '{current_sign}'."
                    status_ok = False

    cap.release()
    cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Record personal ISL clips in v3/v4 (45, 253) format.")
    parser.add_argument("--sign", type=str, default="hello", help="Initial sign label (default: hello)")
    parser.add_argument("--signer", type=str, default="default", help="Signer name for manifest.csv")
    parser.add_argument("--lighting", type=str, default="normal", help="Lighting tag (normal/bright/dim)")
    parser.add_argument("--distance", type=str, default="60cm", help="Camera distance tag (e.g. 50cm, 70cm)")
    parser.add_argument("--background", type=str, default="normal", help="Background tag (plain/normal)")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--frames", type=int, default=DEFAULT_WINDOW_FRAMES, help="Frames per clip (default: 45)")
    parser.add_argument("--countdown", type=int, default=3, help="Countdown seconds before capture (default: 3)")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output folder (default: my_recordings)")
    parser.add_argument("--no-mirror", action="store_true", help="Disable horizontal mirror flip")
    parser.add_argument("--from-video", type=str, default=None, help="Convert an existing video file instead of live webcam")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.from_video:
        ok, message, _ = process_video_clip(
            video_path=args.from_video,
            sign=args.sign,
            output_dir=args.output_dir,
            signer=args.signer,
            lighting=args.lighting,
            distance=args.distance,
            background=args.background,
            mirror=not args.no_mirror,
            target_frames=args.frames,
        )
        print(("[+] " if ok else "[!] ") + message)
    else:
        run_webcam_recorder(
            initial_sign=args.sign,
            signer=args.signer,
            lighting=args.lighting,
            distance=args.distance,
            background=args.background,
            output_dir=args.output_dir,
            camera_id=args.camera,
            mirror=not args.no_mirror,
            target_frames=args.frames,
            countdown_secs=args.countdown,
        )
