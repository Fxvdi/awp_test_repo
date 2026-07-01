"""
Handball Player Tracking Pipeline
==================================
Reusable functions for post-processing YOLO tracking results.

Pipeline order:
    results  -> get_data()
    df       -> filter_ghosts()       -> df_clean
    df_clean -> interpolate_tracks()  -> df_interp
    df_interp -> detect_id_switches() -> switches_df
    df_interp + switches_df -> merge_id_switches() -> df_merged
    df_merged -> render_video()
    df_merged -> tracking_summary()
"""

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

CLASS_NAMES = {0: "goalkeeper", 1: "player", 2: "referee"}


# ---------------------------------------------------------------------------
# Data extraction
# ---------------------------------------------------------------------------

def get_data(results):
    """Convert raw YOLO tracking results to a flat DataFrame."""
    records = []
    for frame_idx, result in enumerate(results):
        boxes = result.boxes
        if boxes.id is None:
            continue
        for i in range(len(boxes)):
            records.append({
                "frame":    frame_idx,
                "track_id": int(boxes.id[i]),
                "class_id": int(boxes.cls[i]),
                "conf":     float(boxes.conf[i]),
                "x1":       float(boxes.xyxy[i][0]),
                "y1":       float(boxes.xyxy[i][1]),
                "x2":       float(boxes.xyxy[i][2]),
                "y2":       float(boxes.xyxy[i][3]),
                "cx":       float(boxes.xywh[i][0]),
                "cy":       float(boxes.xywh[i][1]),
                "w":        float(boxes.xywh[i][2]),
                "h":        float(boxes.xywh[i][3]),
            })
    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def filter_ghosts(df, ghost_threshold=10, max_reassign_dist=150):
    """
    Remove ghost tracks (< ghost_threshold frames).

    Ghost detections are reassigned to the nearest stable track if within
    max_reassign_dist px, otherwise dropped entirely.
    """
    frame_counts = df.groupby("track_id")["frame"].nunique()
    ghost_ids  = set(frame_counts[frame_counts <  ghost_threshold].index)
    stable_ids = set(frame_counts[frame_counts >= ghost_threshold].index)

    print(f"Ghost-Tracks  (<{ghost_threshold} Frames): {len(ghost_ids)} IDs")
    print(f"Stabile Tracks (>={ghost_threshold} Frames): {len(stable_ids)} IDs")

    if not ghost_ids:
        print("Keine Ghost-Tracks gefunden.")
        return df.copy()

    stable_df = df[df["track_id"].isin(stable_ids)].copy()
    ghost_df  = df[df["track_id"].isin(ghost_ids)].copy()

    stable_by_frame = {f: g for f, g in stable_df.groupby("frame")}

    reassigned = []
    dropped = 0

    for _, ghost_row in ghost_df.iterrows():
        frame = ghost_row["frame"]
        if frame not in stable_by_frame:
            dropped += 1
            continue

        stable_in_frame = stable_by_frame[frame]
        dists = np.sqrt(
            (stable_in_frame["cx"] - ghost_row["cx"]) ** 2 +
            (stable_in_frame["cy"] - ghost_row["cy"]) ** 2
        )
        min_idx  = dists.idxmin()
        min_dist = dists[min_idx]

        if min_dist <= max_reassign_dist:
            nearest_id = stable_in_frame.loc[min_idx, "track_id"]
            already_present = (
                (stable_df["frame"] == frame) &
                (stable_df["track_id"] == nearest_id)
            ).any()
            if not already_present:
                row = ghost_row.copy()
                row["track_id"] = nearest_id
                reassigned.append(row)
                continue

        dropped += 1

    if reassigned:
        result = pd.concat([stable_df, pd.DataFrame(reassigned)], ignore_index=True)
    else:
        result = stable_df.copy()

    result = result.sort_values(["frame", "track_id"]).reset_index(drop=True)

    print(f"\nReassigned: {len(reassigned)} Detektionen -> nächste stabile ID")
    print(f"Gedroppt:   {dropped} Detektionen")
    print(f"Vorher:  {df['track_id'].nunique()} IDs, {len(df)} Zeilen")
    print(f"Nachher: {result['track_id'].nunique()} IDs, {len(result)} Zeilen")
    return result


def interpolate_tracks(df):
    """Linearly interpolate missing frames within each track's lifespan."""
    parts = []
    for track_id, group in df.groupby("track_id"):
        group = group.set_index("frame").sort_index()
        full_range = pd.RangeIndex(group.index.min(), group.index.max() + 1)
        group = group.reindex(full_range)
        group["track_id"] = track_id
        group["class_id"] = group["class_id"].ffill().astype(int)
        num_cols = ["x1", "y1", "x2", "y2", "cx", "cy", "w", "h", "conf"]
        group[num_cols] = group[num_cols].interpolate(method="linear")
        group.index.name = "frame"
        parts.append(group.reset_index())

    df_interp = (
        pd.concat(parts, ignore_index=True)
        .sort_values(["frame", "track_id"])
        .reset_index(drop=True)
    )
    print(f"Vorher:  {len(df):>6} Zeilen  ({df['track_id'].nunique()} IDs)")
    print(f"Nachher: {len(df_interp):>6} Zeilen  (Lücken interpoliert)")
    return df_interp


# ---------------------------------------------------------------------------
# ID-switch detection and merging
# ---------------------------------------------------------------------------

def detect_id_switches(df, max_gap=8, max_dist=100):
    """
    Find (old_id -> new_id) pairs that likely represent an ID switch.

    Criteria: old_id ends at frame T, new_id starts at T + gap (gap <= max_gap),
    and the spatial distance between the two boundary positions <= max_dist px.
    Only the best candidate per new_id (smallest distance) is kept.
    """
    total_frames = df["frame"].max()

    track_ends = (
        df.sort_values("frame").groupby("track_id").last()[["frame", "cx", "cy"]]
        .rename(columns={"frame": "last_frame", "cx": "last_cx", "cy": "last_cy"})
    )
    track_starts = (
        df.sort_values("frame").groupby("track_id").first()[["frame", "cx", "cy"]]
        .rename(columns={"frame": "first_frame", "cx": "first_cx", "cy": "first_cy"})
    )

    candidates = []
    for old_id, end_row in track_ends.iterrows():
        if end_row["last_frame"] >= total_frames - max_gap:
            continue
        for new_id, start_row in track_starts.iterrows():
            if old_id == new_id:
                continue
            gap = start_row["first_frame"] - end_row["last_frame"]
            if gap <= 0 or gap > max_gap:
                continue
            dist = np.sqrt(
                (start_row["first_cx"] - end_row["last_cx"]) ** 2 +
                (start_row["first_cy"] - end_row["last_cy"]) ** 2
            )
            if dist <= max_dist:
                candidates.append({
                    "old_id": old_id, "new_id": new_id,
                    "gap_frames": int(gap), "dist_px": round(dist, 1),
                    "old_ends": int(end_row["last_frame"]),
                    "new_starts": int(start_row["first_frame"]),
                })

    if not candidates:
        print("Keine ID-Switches erkannt.")
        return pd.DataFrame()

    switches_df = (
        pd.DataFrame(candidates)
        .sort_values("dist_px")
        .drop_duplicates(subset="new_id", keep="first")
        .sort_values(["old_id", "new_starts"])
        .reset_index(drop=True)
    )

    print(f"{'='*55}")
    print(f"  Potenzielle ID-Switches  (max_gap={max_gap}f, max_dist={max_dist}px)")
    print(f"{'='*55}")
    print(switches_df.to_string(index=False))
    print(f"\n  -> {len(switches_df)} Switch(es). Prüfe vor dem Merge!")
    return switches_df


def merge_id_switches(df, switches_df, exclude=None):
    """
    Apply detected ID switches: rename new_id -> old_id throughout df.

    exclude: list of new_ids to skip (e.g. exclude=[23] keeps ID 23 separate).
    Chains are resolved automatically (A->B->C becomes A->C).
    """
    if switches_df.empty:
        print("Nichts zu mergen.")
        return df.copy()

    exclude = set(exclude or [])
    id_map = {}
    for _, row in switches_df.iterrows():
        new_id, old_id = int(row["new_id"]), int(row["old_id"])
        if new_id in exclude:
            continue
        while old_id in id_map:
            old_id = id_map[old_id]
        id_map[new_id] = old_id

    df_merged = df.copy()
    df_merged["track_id"] = df_merged["track_id"].map(lambda x: id_map.get(x, x))

    print(f"Gemergte Switches: {len(id_map)}")
    for new_id, old_id in id_map.items():
        print(f"  ID {new_id:>3} -> ID {old_id}")
    print(f"\nIDs vorher: {df['track_id'].nunique()}  |  IDs nachher: {df_merged['track_id'].nunique()}")
    return df_merged.sort_values(["frame", "track_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def tracking_summary(df, fps=30, ghost_threshold=10, csv_out=None):
    """Print per-track statistics and optionally save to CSV."""
    total_frames = df["frame"].nunique()
    stats = []
    for track_id, group in df.groupby("track_id"):
        frames = sorted(group["frame"].values)
        gaps = np.diff(frames)
        stats.append({
            "track_id":       track_id,
            "frames_tracked": len(frames),
            "frame_share":    round(len(frames) / total_frames * 100, 2),
            "gap_count":      int(np.sum(gaps > 1)) if len(gaps) > 0 else 0,
            "is_ghost":       len(frames) < ghost_threshold,
        })

    track_df = pd.DataFrame(stats)
    ghost_mask = track_df["frames_tracked"] < ghost_threshold

    print("=" * 40)
    print("        TRACKING SUMMARY")
    print("=" * 40)
    print(f"  Gesamte Frames:    {total_frames}")
    print(f"  Einzigartige IDs:  {track_df['track_id'].nunique()}")
    print(f"  Ø Frame-Dauer/ID:  {track_df['frames_tracked'].mean():.1f} Frames "
          f"({track_df['frames_tracked'].mean() / fps:.1f}s)")
    print(f"  Ghost Tracks:      {ghost_mask.sum()}")
    print(f"  Ø Lücken pro ID:   {track_df['gap_count'].mean():.2f}")
    print("=" * 40)

    if csv_out:
        track_df.to_csv(csv_out, index=False)
        print(f"  CSV gespeichert: {csv_out}")

    return track_df


def render_video(df, source, output, class_names=None, line_width=2, fps=None):
    """
    Render bounding boxes from df onto source video and write to output.

    Uses a deterministic color per track_id (seeded RNG — colors are stable
    across runs as long as the same set of IDs is present).
    """
    if class_names is None:
        class_names = CLASS_NAMES

    cap = cv2.VideoCapture(source)
    if fps is None:
        fps = cap.get(cv2.CAP_PROP_FPS)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output, fourcc, fps, (W, H))

    frame_groups = {f: g for f, g in df.groupby("frame")}

    rng = np.random.default_rng(42)
    color_cache = {}

    def get_color(tid):
        if tid not in color_cache:
            color_cache[tid] = tuple(int(c) for c in rng.integers(80, 230, 3))
        return color_cache[tid]

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in frame_groups:
            for _, row in frame_groups[frame_idx].iterrows():
                x1, y1, x2, y2 = int(row.x1), int(row.y1), int(row.x2), int(row.y2)
                tid, cls, conf = int(row.track_id), int(row.class_id), float(row.conf)
                color = get_color(tid)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, line_width)
                label = f"{class_names.get(cls, cls)} #{tid} {conf:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                lx, ly = x1, max(y1 - th - 6, 0)
                cv2.rectangle(frame, (lx, ly), (lx + tw + 2, ly + th + 4), color, -1)
                cv2.putText(frame, label, (lx + 1, ly + th + 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Gespeichert: {output}  ({frame_idx} Frames, {fps:.1f} fps)")


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    model_path,
    source,
    output,
    tracker="botsort_custom.yaml",
    conf=0.7,
    ghost_threshold=10,
    max_reassign_dist=150,
    max_gap=8,
    max_dist=100,
    exclude_switches=None,
    csv_out=None,
):
    """
    End-to-end pipeline: track -> clean -> interpolate -> fix switches -> render.

    Returns df_merged (the final processed DataFrame).
    """
    model = YOLO(model_path)
    results = model.track(source=source, device=0, imgsz=640,
                          tracker=tracker, conf=conf, stream=True)

    print("\n--- get_data ---")
    df = get_data(results)

    print("\n--- filter_ghosts ---")
    df_clean = filter_ghosts(df, ghost_threshold=ghost_threshold,
                             max_reassign_dist=max_reassign_dist)

    print("\n--- interpolate_tracks ---")
    df_interp = interpolate_tracks(df_clean)

    print("\n--- detect_id_switches ---")
    switches_df = detect_id_switches(df_interp, max_gap=max_gap, max_dist=max_dist)

    print("\n--- merge_id_switches ---")
    df_merged = merge_id_switches(df_interp, switches_df, exclude=exclude_switches)

    print("\n--- tracking_summary ---")
    tracking_summary(df_merged, csv_out=csv_out)

    print("\n--- render_video ---")
    render_video(df_merged, source=source, output=output)

    return df_merged


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Handball tracking pipeline")
    parser.add_argument("--model",   required=True,  help="Path to .pt model file")
    parser.add_argument("--source",  required=True,  help="Input video path")
    parser.add_argument("--output",  required=True,  help="Output video path")
    parser.add_argument("--tracker", default="botsort_custom.yaml")
    parser.add_argument("--conf",    type=float, default=0.7)
    parser.add_argument("--csv",     default=None,   help="Optional CSV output path")
    args = parser.parse_args()

    run_pipeline(
        model_path=args.model,
        source=args.source,
        output=args.output,
        tracker=args.tracker,
        conf=args.conf,
        csv_out=args.csv,
    )
