#!/usr/bin/env python3
"""
Team Classification — standalone script.

All code is inlined from packages/ingestion (no monorepo imports needed).

Dependencies:
    pip install opencv-python numpy scikit-learn pandas
    pip install umap-learn  # optional, improves clustering

Usage example at the bottom of this file.
"""

from __future__ import annotations

import logging
from collections import namedtuple
from typing import Any

import cv2
import numpy as np

try:
    from sklearn.cluster import HDBSCAN, KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import pairwise_distances, silhouette_score
    from sklearn.preprocessing import StandardScaler
except ImportError as e:
    raise ImportError("pip install scikit-learn") from e

try:
    from umap import UMAP
    _UMAP_AVAILABLE = True
except ImportError:
    _UMAP_AVAILABLE = False

logger = logging.getLogger(__name__)

# Simple bbox container — or just pass raw (x1, y1, x2, y2) tuples
BoundingBox = namedtuple("BoundingBox", ["x1", "y1", "x2", "y2"])


# ---------------------------------------------------------------------------
# Color correction (from pipeline/utils/color_correction.py)
# ---------------------------------------------------------------------------

def correct_white_balance(frame: np.ndarray) -> np.ndarray:
    """Gray-World white balance correction."""
    b, g, r = cv2.split(frame.astype(np.float32))
    avg_b, avg_g, avg_r = b.mean(), g.mean(), r.mean()
    avg_gray = (avg_b + avg_g + avg_r) / 3
    b = np.clip(b * (avg_gray / avg_b), 0, 255)
    g = np.clip(g * (avg_gray / avg_g), 0, 255)
    r = np.clip(r * (avg_gray / avg_r), 0, 255)
    return cv2.merge([b, g, r]).astype(np.uint8)


def apply_clahe(frame: np.ndarray) -> np.ndarray:
    """Local contrast enhancement (CLAHE) on the L channel."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lightness = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge([lightness, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


# ---------------------------------------------------------------------------
# Feature extractor (from pipeline/feature_extractor.py)
# ---------------------------------------------------------------------------

_SKIN_LO1 = np.array([0, 30, 60], dtype=np.uint8)
_SKIN_HI1 = np.array([18, 160, 255], dtype=np.uint8)
_SKIN_LO2 = np.array([170, 30, 60], dtype=np.uint8)
_SKIN_HI2 = np.array([180, 160, 255], dtype=np.uint8)


class FeatureExtractor:
    """
    Extract a 21-dimensional jersey-colour feature vector from a player crop.

    Dimensions:
      0-5  : LAB mean + std (3 channels × 2)
      6    : white_frac
      7    : dark_frac
      8    : colorful_frac
      9-16 : HSV hue histogram (8 bins, colourful pixels only)
      17   : mean HSV brightness (V)
      18   : mean HSV saturation (S)
      19   : normalised bbox-centre x  (0=left, 1=right)
      20   : normalised bbox-centre y  (0=top,  1=bottom)
    """

    FEATURE_DIM = 21

    def __init__(self, torso_top: float = 0.15, torso_bottom: float = 0.60) -> None:
        self._top = torso_top
        self._bot = torso_bottom

    def extract(
        self,
        frame: np.ndarray,
        bbox: tuple,          # (x1, y1, x2, y2)
        frame_w: int = 0,
        frame_h: int = 0,
    ) -> np.ndarray | None:
        """Return 21-dim feature vector or None if ROI is unusable."""
        roi = self._torso_crop(frame, bbox)
        if roi is None:
            return None

        roi_small = cv2.resize(roi, (32, 32))
        hsv = cv2.cvtColor(roi_small, cv2.COLOR_BGR2HSV)
        mask = self._jersey_mask(hsv)
        if int(np.sum(mask > 0)) < 25:
            mask = np.full((32, 32), 255, dtype=np.uint8)

        color_feats = self._compute_features(roi_small, hsv, mask)

        if frame_w > 0 and frame_h > 0:
            cx = ((bbox[0] + bbox[2]) / 2.0) / frame_w
            cy = ((bbox[1] + bbox[3]) / 2.0) / frame_h
        else:
            cx, cy = 0.5, 0.5
        pos_feats = np.array([float(cx), float(cy)], dtype=np.float32)
        return np.concatenate([color_feats, pos_feats])

    def _torso_crop(self, frame: np.ndarray, bbox: tuple) -> np.ndarray | None:
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        h = y2 - y1
        w = x2 - x1
        if h <= 0 or w <= 0:
            return None
        t1 = y1 + int(h * self._top)
        t2 = y1 + int(h * self._bot)
        if t2 - t1 < 8:
            return None
        margin_x = max(1, int(w * 0.10))
        roi = frame[t1:t2, x1 + margin_x: x2 - margin_x]
        if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
            roi = frame[t1:t2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
            return None
        return roi.copy()

    @staticmethod
    def _jersey_mask(hsv: np.ndarray) -> np.ndarray:
        skin1 = cv2.inRange(hsv, _SKIN_LO1, _SKIN_HI1)
        skin2 = cv2.inRange(hsv, _SKIN_LO2, _SKIN_HI2)
        return cv2.bitwise_not(cv2.bitwise_or(skin1, skin2))

    @staticmethod
    def _compute_features(roi: np.ndarray, hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        features: list = []
        mask_bool = mask > 0
        n_pixels = max(1, int(mask_bool.sum()))

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        for c in range(3):
            pixels = lab[:, :, c][mask_bool].astype(np.float32)
            if len(pixels) > 0:
                features.extend([float(pixels.mean()), float(pixels.std())])
            else:
                features.extend([0.0, 0.0])

        v_ch = hsv[:, :, 2][mask_bool].astype(np.float32)
        s_ch = hsv[:, :, 1][mask_bool].astype(np.float32)
        white_frac = float(np.sum((v_ch > 170) & (s_ch < 50))) / n_pixels
        dark_frac = float(np.sum(v_ch < 80)) / n_pixels
        colorful_frac = float(np.sum(s_ch > 60)) / n_pixels
        features.extend([white_frac, dark_frac, colorful_frac])

        colorful_mask = mask_bool & (hsv[:, :, 1] > 60)
        hue_pixels = hsv[:, :, 0][colorful_mask]
        if len(hue_pixels) >= 5:
            hist, _ = np.histogram(hue_pixels, bins=8, range=(0, 180))
            hist = hist.astype(np.float32) / (hist.sum() + 1e-8)
        else:
            hist = np.zeros(8, dtype=np.float32)
        features.extend(hist.tolist())

        mean_v = float(v_ch.mean()) / 255.0 if len(v_ch) > 0 else 0.0
        mean_s = float(s_ch.mean()) / 255.0 if len(s_ch) > 0 else 0.0
        features.extend([mean_v, mean_s])

        return np.array(features, dtype=np.float32)


# ---------------------------------------------------------------------------
# Clustering engine (from pipeline/clustering.py)
# ---------------------------------------------------------------------------

_IDX_WHITE = 6
_IDX_DARK = 7
_IDX_COLORFUL = 8
_IDX_HUE_START = 9
_IDX_MEAN_V = 17
_IDX_POS_X = 19
_IDX_POS_Y = 20

_HUE_NAMES = ["Rot", "Orange-Rot", "Orange", "Gelb", "Grün", "Türkis", "Blau", "Lila"]
_ROLE_NAMES = ["Team A", "Team B", "Schiedsrichter", "Torwart", "Torwart", "Torwart"]


def _infer_jersey_color(centroid: np.ndarray) -> str:
    white_frac = float(centroid[_IDX_WHITE])
    dark_frac = float(centroid[_IDX_DARK])
    colorful = float(centroid[_IDX_COLORFUL])
    if white_frac > 0.45:
        return "Weiß"
    if dark_frac > 0.50 and colorful < 0.20:
        return "Dunkel"
    if colorful < 0.15:
        return "Grau"
    hue_hist = centroid[_IDX_HUE_START: _IDX_HUE_START + 8]
    return _HUE_NAMES[int(np.argmax(hue_hist))]


class ClusterResult:
    def __init__(
        self,
        labels: np.ndarray,
        probabilities: np.ndarray,
        method: str,
        n_clusters: int,
        n_noise: int,
        silhouette: float | None = None,
        n_reassigned: int = 0,
    ):
        self.labels = labels
        self.probabilities = probabilities
        self.method = method
        self.n_clusters = n_clusters
        self.n_noise = n_noise
        self.n_reassigned = n_reassigned
        self.silhouette = silhouette
        self.role_map: dict[int, str] = {}
        self.team_colors: dict[str, str] = {}

    def map_roles(self) -> dict[int, str]:
        unique = sorted(lbl for lbl in set(self.labels) if lbl != -1)
        counts = {lbl: int(np.sum(self.labels == lbl)) for lbl in unique}
        sorted_pairs = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        self.role_map = {-1: "Noise / Unklar"}
        for i, (lbl, _) in enumerate(sorted_pairs):
            self.role_map[lbl] = _ROLE_NAMES[i] if i < len(_ROLE_NAMES) else f"Cluster {lbl}"
        return self.role_map

    def map_roles_smart(self, raw_features: np.ndarray) -> dict[int, str]:
        unique: list[int] = sorted(lbl for lbl in set(self.labels) if lbl != -1)
        self.role_map = {-1: "Noise / Unklar"}
        self.team_colors = {}

        if not unique:
            return self.role_map
        if raw_features.shape[1] <= max(_IDX_DARK, _IDX_COLORFUL):
            return self.map_roles()

        centroids = {lbl: raw_features[self.labels == lbl].mean(axis=0) for lbl in unique}
        counts = {lbl: int(np.sum(self.labels == lbl)) for lbl in unique}
        by_size = sorted(unique, key=lambda lbl: counts[lbl], reverse=True)
        remaining = list(by_size)

        has_pos = raw_features.shape[1] > _IDX_POS_X
        logger.info("=== HDBSCAN: %d Cluster gefunden ===", len(unique))
        for lbl in by_size:
            c = centroids[lbl]
            mean_x = float(raw_features[self.labels == lbl, _IDX_POS_X].mean()) if has_pos else float("nan")
            std_x = float(raw_features[self.labels == lbl, _IDX_POS_X].std()) if has_pos else float("nan")
            logger.info(
                "  Cluster %2d | n=%4d | Farbe=%-12s | colorful=%.2f | white=%.2f | dark=%.2f | mean_x=%.2f | std_x=%.2f",
                lbl, counts[lbl], _infer_jersey_color(c),
                float(c[_IDX_COLORFUL]), float(c[_IDX_WHITE]), float(c[_IDX_DARK]),
                mean_x, std_x,
            )

        # Step 1: two largest clusters → Team A / B
        for team_name in ("Team A", "Team B"):
            if not remaining:
                break
            lbl = remaining.pop(0)
            color = _infer_jersey_color(centroids[lbl])
            self.role_map[lbl] = team_name
            self.team_colors[team_name] = color
            logger.info("%s (%s) <- Cluster %d  n=%d", team_name, color, lbl, counts[lbl])

        # Step 2: goalkeeper by position (near goal, low lateral variance)
        gk_zone = 0.15
        gk_std_max = 0.12
        total_n = sum(counts[lbl] for lbl in unique)
        gk_left: list[tuple] = []
        gk_right: list[tuple] = []

        if has_pos:
            for lbl in list(remaining):
                xs = raw_features[self.labels == lbl, _IDX_POS_X]
                mean_x = float(xs.mean())
                std_x = float(xs.std())
                if std_x > gk_std_max or counts[lbl] > total_n * 0.15:
                    continue
                if mean_x <= gk_zone:
                    gk_left.append((counts[lbl], lbl))
                elif mean_x >= 1.0 - gk_zone:
                    gk_right.append((counts[lbl], lbl))

        for side in (gk_left, gk_right):
            if side:
                _, best_lbl = max(side)
                remaining.remove(best_lbl)
                self.role_map[best_lbl] = "Torwart"

        # Step 3: everything else → referee
        for lbl in remaining:
            self.role_map[lbl] = "Schiedsrichter"

        logger.info("Rollenzuweisung: %s", self.role_map)
        logger.info("Trikotfarben:    %s", self.team_colors)
        return self.role_map

    def get_role(self, label: int) -> str:
        return self.role_map.get(label, f"Cluster {label}")


class ClusteringEngine:
    """StandardScaler → (UMAP) → HDBSCAN + K-Means comparison."""

    def __init__(
        self,
        min_cluster_size: int = 50,
        min_samples: int = 5,
        kmeans_k: int = 5,
    ) -> None:
        self._min_cluster_size = min_cluster_size
        self._min_samples = min_samples
        self._kmeans_k = kmeans_k
        self._scaler = StandardScaler()
        self._features_scaled: np.ndarray | None = None

    def fit(
        self,
        features: np.ndarray,
        raw_features: np.ndarray | None = None,
    ) -> tuple[ClusterResult, ClusterResult | None]:
        _raw = raw_features if raw_features is not None else features
        logger.info("Clustering von %d Feature-Vektoren …", len(features))

        n_color = min(19, features.shape[1])
        color_scaled = self._scaler.fit_transform(features[:, :n_color])
        if features.shape[1] > n_color:
            self._features_scaled = np.concatenate([color_scaled, features[:, n_color:]], axis=1)
        else:
            self._features_scaled = color_scaled

        min_cs = min(self._min_cluster_size, max(2, len(features) // 4))
        n_color = min(19, self._features_scaled.shape[1])
        color_only = self._features_scaled[:, :n_color]

        hdb = self._fit_hdbscan(color_only, min_cs)
        hdb.map_roles_smart(_raw)

        km = self._fit_kmeans(self._features_scaled)
        if km:
            km.map_roles_smart(_raw)

        return hdb, km

    def _fit_hdbscan(self, scaled: np.ndarray, min_cs: int) -> ClusterResult:
        if _UMAP_AVAILABLE and scaled.shape[0] >= 100:
            n_comp = min(10, scaled.shape[1])
            n_nb = max(15, min(100, scaled.shape[0] // 20))
            reducer = UMAP(
                n_components=n_comp,
                n_neighbors=n_nb,
                min_dist=0.0,
                random_state=42,
                metric="euclidean",
            )
            umap_data = reducer.fit_transform(scaled)
        else:
            umap_data = scaled

        clusterer = HDBSCAN(
            min_cluster_size=min_cs,
            min_samples=self._min_samples,
            cluster_selection_epsilon=0.0,
            metric="euclidean",
            cluster_selection_method="eom",
            store_centers="centroid",
            copy=True,
        )
        labels = clusterer.fit_predict(umap_data)
        probs = clusterer.probabilities_.copy()

        unique_real = [lbl for lbl in set(labels) if lbl != -1]
        n_clusters = len(unique_real)
        n_noise_orig = int(np.sum(labels == -1))

        # Reassign noise to nearest cluster centroid
        n_reassigned = 0
        if n_noise_orig > 0 and n_clusters >= 1:
            centroids = np.array([umap_data[labels == lbl].mean(axis=0) for lbl in unique_real])
            noise_idx = np.where(labels == -1)[0]
            dists = pairwise_distances(umap_data[noise_idx], centroids, metric="euclidean")
            nearest = np.argmin(dists, axis=1)
            labels = labels.copy()
            labels[noise_idx] = np.array(unique_real)[nearest]
            min_dists = dists[np.arange(len(noise_idx)), nearest]
            ref_radius = (
                np.array([umap_data[clusterer.labels_ == lbl].std() + 1e-8 for lbl in unique_real])[nearest] * 2
            )
            probs[noise_idx] = np.clip(1.0 - min_dists / ref_radius, 0.05, 1.0)
            n_reassigned = n_noise_orig

        n_noise_final = int(np.sum(labels == -1))
        sil = None
        if n_clusters >= 2:
            try:
                non_noise = labels != -1
                sil = float(silhouette_score(umap_data[non_noise], labels[non_noise]))
            except Exception:
                pass

        tag = "UMAP+HDBSCAN" if _UMAP_AVAILABLE else "HDBSCAN"
        logger.info("%s → %d Cluster, Silhouette=%s", tag, n_clusters, f"{sil:.3f}" if sil else "n/a")
        return ClusterResult(labels, probs, tag, n_clusters, n_noise_final, sil, n_reassigned)

    def _fit_kmeans(self, scaled: np.ndarray) -> ClusterResult | None:
        try:
            km = KMeans(n_clusters=self._kmeans_k, random_state=42, n_init=10)
            labels = km.fit_predict(scaled)
            sil = None
            if len(set(labels)) >= 2:
                sil = float(silhouette_score(scaled, labels))
            probs = np.ones(len(labels), dtype=np.float32)
            return ClusterResult(labels, probs, f"K-Means (k={self._kmeans_k})", self._kmeans_k, 0, sil)
        except Exception as exc:
            logger.warning("K-Means fehlgeschlagen: %s", exc)
            return None


# ---------------------------------------------------------------------------
# Team classifier (from pipeline/team.py)
# ---------------------------------------------------------------------------

_UNKNOWN = "unknown"


class TeamClassifier:
    """
    Classify players into Team A, Team B, or unknown using jersey colour clustering.

    Interface:
        classifier = TeamClassifier(n_teams=2)

        # Warm-up: feed player crops from the first N frames
        for frame_img, (x1, y1, x2, y2) in warmup_detections:
            classifier.collect(frame_img, (x1, y1, x2, y2))

        classifier.fit()   # runs HDBSCAN on accumulated features

        # Per-frame classification
        team = classifier.classify(frame_img, (x1, y1, x2, y2))
        # returns "A", "B", or "unknown"
    """

    def __init__(self, n_teams: int = 2) -> None:
        self._n_teams = n_teams
        self._fitted = False
        self._extractor = FeatureExtractor(torso_top=0.15, torso_bottom=0.60)
        self._engine = ClusteringEngine(min_cluster_size=50, min_samples=5, kmeans_k=5)
        self._samples: list[np.ndarray] = []
        self._hdb_result: ClusterResult | None = None
        self._color_centroids: np.ndarray | None = None
        self._centroid_labels: list[int] = []
        self._label_to_team: dict[int, str] = {}

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def collect(self, frame: np.ndarray, bbox: tuple) -> None:
        """
        Extract jersey features from one detection and accumulate.

        Args:
            frame: BGR image (numpy array, as returned by cv2.imread or VideoCapture)
            bbox:  (x1, y1, x2, y2) bounding box in pixel coordinates
        """
        frame = _preprocess(frame)
        h, w = frame.shape[:2]
        feat = self._extractor.extract(frame, bbox, frame_w=w, frame_h=h)
        if feat is not None:
            self._samples.append(feat)

    def fit(self) -> None:
        """
        Cluster all accumulated samples with HDBSCAN.

        Raises RuntimeError if fewer than 2 × n_teams samples were collected.
        Call after the warm-up phase is complete.
        """
        if len(self._samples) < 2 * self._n_teams:
            raise RuntimeError(
                f"Need at least {2 * self._n_teams} samples, got {len(self._samples)}"
            )
        features = np.stack(self._samples)  # (N, 21)
        hdb, _ = self._engine.fit(features, raw_features=features)
        self._hdb_result = hdb

        color_scaled = self._engine._features_scaled[:, :19]
        unique_labels = sorted(lbl for lbl in set(hdb.labels) if lbl != -1)
        self._centroid_labels = unique_labels
        self._color_centroids = np.array(
            [color_scaled[hdb.labels == lbl].mean(axis=0) for lbl in unique_labels]
        )

        self._label_to_team = {}
        for lbl in unique_labels:
            role = hdb.role_map.get(lbl, _UNKNOWN)
            if role == "Team A":
                self._label_to_team[lbl] = "A"
            elif role == "Team B":
                self._label_to_team[lbl] = "B"
            else:
                self._label_to_team[lbl] = _UNKNOWN

        logger.info(
            "TeamClassifier fitted: %d clusters, jersey colours: %s",
            hdb.n_clusters,
            hdb.team_colors,
        )
        self._fitted = True

    def classify(self, frame: np.ndarray, bbox: tuple) -> str:
        """
        Classify one player as 'A', 'B', or 'unknown'.

        Args:
            frame: BGR image
            bbox:  (x1, y1, x2, y2) bounding box

        Returns:
            "A", "B", or "unknown"
        """
        if not self._fitted or self._color_centroids is None:
            return _UNKNOWN

        frame = _preprocess(frame)
        h, w = frame.shape[:2]
        feat = self._extractor.extract(frame, bbox, frame_w=w, frame_h=h)
        if feat is None:
            return _UNKNOWN

        color_feat = feat[:19].reshape(1, -1)
        color_scaled = self._engine._scaler.transform(color_feat)[0]
        dists = np.linalg.norm(self._color_centroids - color_scaled, axis=1)
        nearest_lbl = self._centroid_labels[int(np.argmin(dists))]
        return self._label_to_team.get(nearest_lbl, _UNKNOWN)


def _preprocess(frame: np.ndarray) -> np.ndarray:
    frame = correct_white_balance(frame)
    return apply_clahe(frame)


# ---------------------------------------------------------------------------
# Usage example
# ---------------------------------------------------------------------------

def run_example(video_path: str, warmup_frames: int = 60) -> None:
    """
    Minimal end-to-end example.

    Expects tracking results as a list of (frame_idx, track_id, x1, y1, x2, y2).
    In practice, replace `detections` with your tracker output (e.g. a DataFrame).

    Args:
        video_path:    path to an MP4 video file
        warmup_frames: number of frames used to collect samples before fitting
    """
    import pandas as pd  # noqa: F401 — only needed for DataFrame variant below

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    classifier = TeamClassifier(n_teams=2)

    frame_idx = 0
    results: list[dict] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Replace this block with your own tracker output ───────────────
        # Here we fake single-person detections for demonstration.
        # Your tracking DataFrame should have columns: frame_id, track_id, x1, y1, x2, y2
        # (or bbox_x1 / bbox_x2 / bbox_y1 / bbox_y2 from the WELS schema)
        fake_detections: list[tuple] = [
            # (track_id, x1, y1, x2, y2)
            # e.g. from your tracker: (row.track_id, row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2)
        ]
        # ──────────────────────────────────────────────────────────────────

        if frame_idx < warmup_frames:
            for tid, x1, y1, x2, y2 in fake_detections:
                classifier.collect(frame, (x1, y1, x2, y2))

            if frame_idx == warmup_frames - 1:
                print(f"[frame {frame_idx}] Warm-up complete, fitting classifier …")
                classifier.fit()
        else:
            for tid, x1, y1, x2, y2 in fake_detections:
                team = classifier.classify(frame, (x1, y1, x2, y2))
                results.append({"frame": frame_idx, "track_id": tid, "team": team})

        frame_idx += 1

    cap.release()
    print(f"Processed {frame_idx} frames. Example results:")
    for r in results[:10]:
        print(f"  frame={r['frame']}  track={r['track_id']}  team={r['team']}")


# ---------------------------------------------------------------------------
# DataFrame integration — plug directly into WELS / BoT-SORT tracking output
# ---------------------------------------------------------------------------

def classify_from_dataframe(
    video_path: str,
    tracking_df,           # pandas DataFrame
    warmup_frame_count: int = 60,
    bbox_cols: tuple = ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"),
    frame_col: str = "frame_id",
    track_col: str = "track_id",
) -> "dict[tuple[int, int], str]":
    """
    Classify all player detections in a tracking DataFrame.

    Args:
        video_path:         path to the original MP4
        tracking_df:        DataFrame with at least: frame_id, track_id, bbox_x1/y1/x2/y2
        warmup_frame_count: frames used to collect samples before fitting
        bbox_cols:          column names for (x1, y1, x2, y2)
        frame_col:          column with frame index
        track_col:          column with track ID

    Returns:
        dict mapping (frame_id, track_id) → "A" | "B" | "unknown"
    """
    x1c, y1c, x2c, y2c = bbox_cols

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)

    classifier = TeamClassifier(n_teams=2)
    warmup_frame_ids = sorted(tracking_df[frame_col].unique())[:warmup_frame_count]
    warmup_set = set(warmup_frame_ids)

    teams: dict[tuple[int, int], str] = {}
    prev_frame = -1
    frame_img: np.ndarray | None = None

    df_sorted = tracking_df.sort_values(frame_col).reset_index(drop=True)

    for _, row in df_sorted.iterrows():
        fid = int(row[frame_col])
        tid = int(row[track_col])
        bbox = (float(row[x1c]), float(row[y1c]), float(row[x2c]), float(row[y2c]))

        # Seek frame only when frame index changes
        if fid != prev_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ret, frame_img = cap.read()
            if not ret:
                continue
            prev_frame = fid

        if frame_img is None:
            continue

        if fid in warmup_set:
            classifier.collect(frame_img, bbox)
        else:
            if not classifier.is_fitted:
                try:
                    classifier.fit()
                    print(f"Classifier fitted after frame {fid}.")
                except RuntimeError as e:
                    print(f"Warning: {e}")
                    continue
            teams[(fid, tid)] = classifier.classify(frame_img, bbox)

    cap.release()

    if not classifier.is_fitted:
        try:
            classifier.fit()
        except RuntimeError:
            pass

    return teams


if __name__ == "__main__":
    # Quick smoke-test without a real video
    logging.basicConfig(level=logging.INFO)
    print("TeamClassifier loaded. Pass a video path to run_example() or classify_from_dataframe().")
    print(f"UMAP available: {_UMAP_AVAILABLE}")
    print("FeatureExtractor FEATURE_DIM:", FeatureExtractor.FEATURE_DIM)
