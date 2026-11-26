"""PCA model trained only on approved tape-transfer reference segments.

A :class:`SpeedBaseline` bundles the fitted PCA model with the holdout boundary
so the same baseline can be serialised into a run and reused verbatim when a
pending segment is rejudged after supplementary measurements arrive.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Calibration:
    centers: np.ndarray
    scales: np.ndarray
    axes: np.ndarray
    axis_variances: np.ndarray
    average_residual: float
    explained_share: float

    @classmethod
    def fit(cls, reference: np.ndarray, speed: str) -> "Calibration":
        center = reference.mean(axis=0)
        scales = reference.std(axis=0)
        if np.any(scales <= 1e-8):
            raise ValueError(f"{speed} cm/s 参考段中存在固定读数，请补测后重试。")
        normalized = (reference - center) / scales
        _, singular_values, feature_axes = np.linalg.svd(normalized, full_matrices=False)
        axes = feature_axes[:2]
        projected = normalized @ axes.T
        reconstructed = projected @ axes
        average_residual = float(np.square(normalized - reconstructed).sum(axis=1).mean())
        axis_variances = np.square(singular_values[:2]) / (len(reference) - 1)
        if average_residual <= 1e-8 or np.min(axis_variances) <= 1e-8:
            raise ValueError(f"{speed} cm/s 参考段变化过少，无法识别重构偏离。")
        explained_share = float(np.square(singular_values[:2]).sum() / np.square(singular_values).sum())
        return cls(center, scales, axes, axis_variances, average_residual, explained_share)

    def measure(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        normalized = (samples - self.centers) / self.scales
        projected = normalized @ self.axes.T
        reconstructed = projected @ self.axes
        return projected / np.sqrt(self.axis_variances), normalized - reconstructed, reconstructed

    def scores(self, coordinates: np.ndarray, residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        reconstruction_scores = np.square(residuals).sum(axis=1) / self.average_residual
        location_scores = np.square(coordinates).mean(axis=1)
        return reconstruction_scores, location_scores

    def as_dict(self) -> dict:
        return {
            "centers": self.centers.tolist(),
            "scales": self.scales.tolist(),
            "axes": self.axes.tolist(),
            "axis_variances": self.axis_variances.tolist(),
            "average_residual": self.average_residual,
            "explained_share": self.explained_share,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Calibration":
        return cls(
            centers=np.asarray(data["centers"], dtype=float),
            scales=np.asarray(data["scales"], dtype=float),
            axes=np.asarray(data["axes"], dtype=float),
            axis_variances=np.asarray(data["axis_variances"], dtype=float),
            average_residual=float(data["average_residual"]),
            explained_share=float(data["explained_share"]),
        )


@dataclass(frozen=True)
class SpeedBaseline:
    """A speed's fitted model, holdout threshold and reference anchors."""

    speed: str
    model: Calibration
    threshold: float
    reference_ids: tuple[str, ...]
    reference_positions: np.ndarray

    @classmethod
    def fit(
        cls,
        speed: str,
        reference_rows: list[dict],
        reference: np.ndarray,
        holdout: np.ndarray,
        quantile: float,
    ) -> "SpeedBaseline":
        model = Calibration.fit(reference, speed)
        reference_positions, _, _ = model.measure(reference)
        holdout_positions, holdout_residual, _ = model.measure(holdout)
        threshold = float(
            np.quantile(np.maximum(*model.scores(holdout_positions, holdout_residual)), quantile)
        )
        if threshold <= 1e-8:
            raise ValueError(f"{speed} cm/s 留出段边界接近零，请补测合格段。")
        return cls(
            speed=speed,
            model=model,
            threshold=threshold,
            reference_ids=tuple(row["sample_id"] for row in reference_rows),
            reference_positions=reference_positions,
        )

    def nearest(self, position: np.ndarray) -> int:
        return int(np.square(self.reference_positions - position).sum(axis=1).argmin())

    def as_dict(self) -> dict:
        return {
            "speed": self.speed,
            **self.model.as_dict(),
            "threshold": self.threshold,
            "reference_ids": list(self.reference_ids),
            "reference_positions": self.reference_positions.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SpeedBaseline":
        return cls(
            speed=data["speed"],
            model=Calibration.from_dict(data),
            threshold=float(data["threshold"]),
            reference_ids=tuple(data["reference_ids"]),
            reference_positions=np.asarray(data["reference_positions"], dtype=float),
        )
