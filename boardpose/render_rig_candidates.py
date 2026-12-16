#!/usr/bin/env python3
"""Compare candidate fixed-rig transforms against independent image fits.

The reference-camera fit is deliberately kept local to each capture.  Every
candidate transform predicts the secondary-camera board pose from that one
reference fit; it is then drawn next to the independently refined secondary
fit.  This makes a bad rig transform visible without a globally fused pose
masking the disagreement.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import board_model  # noqa: E402
from bundle_rims import project  # noqa: E402
from handeye_board import board_corners, corner_spread_mm  # noqa: E402


# OpenCV BGR colours.  Magenta is always the independent image fit.
CANDIDATE_COLOURS = [(0, 255, 255), (255, 255, 0), (0, 128, 255),
                     (255, 128, 0), (0, 255, 128)]


def _load_rows(path):
    """Load independent fits from a stationary result or rim-fit cache."""
    fitted = json.loads(path.read_text())
    rows = fitted.get("view_fits", fitted.get("rows"))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected 'view_fits' or 'rows'")
    usable = [row for row in rows if {"capture", "camera", "T_cam_board"} <= row.keys()]
    if not usable:
        raise ValueError(f"{path}: contains no complete independent image fits")
    return usable


def _parse_candidate(value):
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must be LABEL=calibration.json")
    label, filename = value.split("=", 1)
    if not label or not filename:
        raise argparse.ArgumentTypeError("candidate must be LABEL=calibration.json")
    calibration = json.loads(Path(filename).read_text())
    transforms = calibration.get("camera_poses_in_reference")
    if not isinstance(transforms, dict):
        raise argparse.ArgumentTypeError(
            f"{filename}: expected camera_poses_in_reference")
    return label, Path(filename), transforms


def _camera_intrinsics(data_root, capture, camera):
    info_path = data_root / capture / camera / "camera_info.json"
    info = json.loads(info_path.read_text())
    K = np.asarray(info["k"], float).reshape(3, 3)
    D = np.asarray(info["d"], float)[:5]
    if len(D) != 5:
        raise ValueError(f"{info_path}: expected at least five distortion terms")
    return np.r_[K[0, 0], K[1, 1], K[0, 2], K[1, 2], D]


def _draw_pose(image, T_cam_board, intrinsics, colour, line_width=2):
    rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0].ravel()
    tvec = T_cam_board[:3, 3]
    points, normals, level, loop = board_model.build_levels()
    projected = project(points, rvec, tvec, intrinsics)
    visible_floor = board_model.visible(points, normals, level, loop,
                                        T_cam_board[:3, :3], tvec)
    outline = project(board_model.outline(), rvec, tvec, intrinsics)
    cv2.polylines(image, [outline.astype(np.int32)], True, colour, line_width,
                  cv2.LINE_AA)
    for x, y in projected[level == 0].astype(int):
        cv2.circle(image, (x, y), 2, colour, -1, cv2.LINE_AA)
    for x, y in projected[(level == 1) & visible_floor].astype(int):
        cv2.circle(image, (x, y), 2, colour, -1, cv2.LINE_AA)


def _label(image, text, y, colour=(255, 255, 255), scale=0.75):
    cv2.putText(image, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                2, cv2.LINE_AA)


def _reference_overlay(image_path, row, intrinsics):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"could not read {image_path}")
    _draw_pose(image, np.asarray(row["T_cam_board"], float), intrinsics,
               (255, 0, 255))
    _label(image, f"{row['camera']} independent local fit  MAD {row.get('mad_px', float('nan')):.2f}px",
           44)
    _label(image, "magenta: local image refinement (anchor for all candidates)", 82)
    return image


def _candidate_overlay(image_path, local_row, intrinsics, reference_pose,
                       candidate_poses, secondary_camera):
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"could not read {image_path}")
    local_pose = np.asarray(local_row["T_cam_board"], float)
    _draw_pose(image, local_pose, intrinsics, (255, 0, 255))
    _label(image, f"{secondary_camera} independent local fit  MAD {local_row.get('mad_px', float('nan')):.2f}px",
           44)
    _label(image, "magenta: independent local fit", 82, (255, 0, 255))
    for index, (label, transform) in enumerate(candidate_poses):
        predicted = np.linalg.inv(transform) @ reference_pose
        colour = CANDIDATE_COLOURS[index % len(CANDIDATE_COLOURS)]
        _draw_pose(image, predicted, intrinsics, colour)
        rms_mm, max_mm = corner_spread_mm(
            board_corners(predicted) - board_corners(local_pose))
        _label(image, f"{label}: predicted from reference; local disagreement "
                      f"{rms_mm:.2f} mm RMS, {max_mm:.2f} mm max",
               120 + 34 * index, colour, 0.65)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--reference-camera", required=True)
    parser.add_argument("--fits", type=Path, required=True,
                        help="stationary result JSON or independent rim-fit cache")
    parser.add_argument("--candidate", action="append", required=True,
                        type=_parse_candidate, metavar="LABEL=CALIBRATION.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = _load_rows(args.fits)
    row_by_view = {(row["capture"], row["camera"]): row for row in rows}
    secondary_cameras = sorted({row["camera"] for row in rows}
                               - {args.reference_camera})
    if not secondary_cameras:
        raise SystemExit("fits contain no secondary-camera rows")
    for label, filename, transforms in args.candidate:
        if args.reference_camera not in transforms:
            raise SystemExit(f"{filename}: missing reference camera {args.reference_camera!r}")
        for camera in secondary_cameras:
            if camera not in transforms:
                raise SystemExit(f"{filename}: missing transform for {camera!r}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    captures = sorted({row["capture"] for row in rows})
    generated = 0
    for capture in captures:
        reference_row = row_by_view.get((capture, args.reference_camera))
        if reference_row is None:
            continue
        reference_intrinsics = _camera_intrinsics(args.data, capture,
                                                  args.reference_camera)
        reference_image = _reference_overlay(
            args.data / capture / args.reference_camera / "color.png",
            reference_row, reference_intrinsics)
        cv2.imwrite(str(args.out_dir / f"{capture}_{args.reference_camera}_local_4k.png"),
                    reference_image)
        panels = [cv2.resize(reference_image, (960, 540))]
        reference_pose = np.asarray(reference_row["T_cam_board"], float)
        for camera in secondary_cameras:
            local_row = row_by_view.get((capture, camera))
            if local_row is None:
                continue
            candidates = [(label, np.asarray(transforms[camera], float))
                          for label, _, transforms in args.candidate]
            intrinsics = _camera_intrinsics(args.data, capture, camera)
            overlay = _candidate_overlay(args.data / capture / camera / "color.png",
                                         local_row, intrinsics, reference_pose,
                                         candidates, camera)
            cv2.imwrite(str(args.out_dir / f"{capture}_{camera}_candidates_4k.png"),
                        overlay)
            panels.append(cv2.resize(overlay, (960, 540)))
        if len(panels) > 1:
            sheet = np.hstack(panels)
            _label(sheet, f"{capture}: compare each coloured rig prediction to magenta local fit",
                   sheet.shape[0] - 20, (220, 220, 220), 0.65)
            cv2.imwrite(str(args.out_dir / f"{capture}_comparison.png"), sheet)
            generated += 1
    print(f"wrote {generated} comparison sheets and native-resolution overlays to {args.out_dir}")


if __name__ == "__main__":
    main()
