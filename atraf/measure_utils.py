import csv
import json

import numpy as np


def _load_json(source):
    """Return a dict from a file path (str) or pass through an already-loaded dict."""
    if isinstance(source, str):
        with open(source) as f:
            return json.load(f)
    return source


def _frames(coords_json):
    """Return (root_key, frames) from a coords_wrt_world / coords_wrt_camera doc.

    Accepts a file path or an already-loaded dict. The single top-level key
    (e.g. "coords_wrt_world" or "coords_wrt_camera") is detected automatically.
    """
    data = _load_json(coords_json)
    root_key = next(iter(data))
    return root_key, data[root_key]


# Columns written to the CSV, in order. Vector / midpoint quantities are expanded
# into their X/Y/Z components so every value is a plain scalar.
CSV_COLUMNS = [
    "frame_id",
    "LengthBody",
    "WingsSpan",
    "Mid_body_X", "Mid_body_Y", "Mid_body_Z",
    "Mid_Wings_X", "Mid_Wings_Y", "Mid_Wings_Z",
    "Mid2Mid",
    "UnitVectorBody_X", "UnitVectorBody_Y", "UnitVectorBody_Z",
    "UnitVectorWings_X", "UnitVectorWings_Y", "UnitVectorWings_Z",
    "cos_dist_body_wings",
]


def _measure_frame(frame):
    """Compute all measurements for one frame from its 4 keypoints only.

    Uses nothing but nose, tail, left_wing and right_wing (3D coordinates). No
    values are reused from any precomputed field; everything is derived here.
    """
    nose = np.asarray(frame["nose"], dtype=float)
    tail = np.asarray(frame["tail"], dtype=float)
    left = np.asarray(frame["left_wing"], dtype=float)
    right = np.asarray(frame["right_wing"], dtype=float)

    length_body = float(np.linalg.norm(nose - tail))
    wings_span = float(np.linalg.norm(left - right))

    mid_body = (nose + tail) / 2.0
    mid_wings = (left + right) / 2.0
    mid2mid = float(np.linalg.norm(mid_body - mid_wings))

    body_vec = nose - tail
    wings_vec = right - left
    body_norm = np.linalg.norm(body_vec)
    wings_norm = np.linalg.norm(wings_vec)
    unit_body = body_vec / body_norm if body_norm > 0 else np.zeros(3)
    unit_wings = wings_vec / wings_norm if wings_norm > 0 else np.zeros(3)
    cos_dist = float(np.dot(unit_body, unit_wings))

    return {
        "frame_id": frame["id"],
        "LengthBody": length_body,
        "WingsSpan": wings_span,
        "Mid_body_X": float(mid_body[0]), "Mid_body_Y": float(mid_body[1]), "Mid_body_Z": float(mid_body[2]),
        "Mid_Wings_X": float(mid_wings[0]), "Mid_Wings_Y": float(mid_wings[1]), "Mid_Wings_Z": float(mid_wings[2]),
        "Mid2Mid": mid2mid,
        "UnitVectorBody_X": float(unit_body[0]), "UnitVectorBody_Y": float(unit_body[1]), "UnitVectorBody_Z": float(unit_body[2]),
        "UnitVectorWings_X": float(unit_wings[0]), "UnitVectorWings_Y": float(unit_wings[1]), "UnitVectorWings_Z": float(unit_wings[2]),
        "cos_dist_body_wings": cos_dist,
    }


def coords_to_csv(coords_json, output_csv=None, round_to=6):
    """Read a coords_wrt_world / coords_wrt_camera JSON and write a CSV of metrics.

    One row per frame. All quantities are computed from the four keypoints
    (nose, tail, left_wing, right_wing) of each frame alone:

      - LengthBody           : L2 distance nose<->tail
      - WingsSpan            : L2 distance left_wing<->right_wing
      - Mid_body_{X,Y,Z}     : (nose + tail) / 2
      - Mid_Wings_{X,Y,Z}    : (left_wing + right_wing) / 2
      - Mid2Mid              : L2 distance between the two midpoints
      - UnitVectorBody_{...} : unit vector from tail to nose
      - UnitVectorWings_{...}: unit vector from left_wing to right_wing
      - cos_dist_body_wings  : dot product of the two unit vectors

    `coords_json` may be a path or a loaded dict. When `output_csv` is None and a
    path was given, the CSV is written next to it (same name, .csv extension).
    Returns the output CSV path.
    """
    _, frames = _frames(coords_json)

    if output_csv is None:
        if not isinstance(coords_json, str):
            raise ValueError("output_csv must be provided when coords_json is a dict")
        output_csv = coords_json.rsplit(".json", 1)[0] + ".csv"

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for frame in frames:
            row = _measure_frame(frame)
            if round_to is not None:
                row = {k: (round(v, round_to) if isinstance(v, float) else v)
                       for k, v in row.items()}
            writer.writerow(row)

    return output_csv


if __name__ == "__main__":
    for name in ("TEST4_coords_wrt_world", "TEST4_coords_wrt_camera"):
        src = f"/home/borisef/projects/ABT_RoutesGui/ABT_FlightInstructions/{name}.json"
        out = coords_to_csv(src)
        print("Wrote", out)
