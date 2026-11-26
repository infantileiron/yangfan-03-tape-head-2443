"""Point and interval readings for trial segments.

A measurement is normally a single number, but the analyser occasionally reports
only a range for high-frequency loss and inter-track phase.  Readings are stored
in dataset rows as either a float (a point) or ``{"low": …, "high": …}`` (an
interval).  The helpers here normalise both shapes and merge them by
intersection so supplementary measurements can only narrow a range.
"""

from dataclasses import dataclass
from math import isfinite

# Only these two quantities may arrive as ranges; the rest need a single value
# to fit the same-speed baseline.
RANGE_KEYS = ("phase", "treble_loss")
SEPARATORS = ("~", "～", "..")
TOLERANCE = 1e-9


class ReadingError(ValueError):
    """Raised when a reading cannot be interpreted."""


@dataclass(frozen=True)
class Reading:
    low: float
    high: float

    @property
    def point(self) -> bool:
        return abs(self.high - self.low) <= TOLERANCE

    @property
    def value(self) -> float:
        return (self.low + self.high) / 2

    def intersect(self, other: "Reading") -> "Reading | None":
        low = max(self.low, other.low)
        high = min(self.high, other.high)
        if low > high + TOLERANCE:
            return None
        if low > high:
            low = high = (low + high) / 2
        return Reading(low, high)

    def clamped(self) -> "Reading":
        return Reading(min(self.low, self.high), max(self.low, self.high))


def as_reading(value) -> Reading:
    """Return a Reading for a stored point or interval."""
    if isinstance(value, Reading):
        return value
    if isinstance(value, dict):
        if set(value) != {"low", "high"}:
            raise ReadingError("读数范围应包含 low 与 high 两个端点。")
        try:
            low = float(value["low"])
            high = float(value["high"])
        except (TypeError, ValueError) as exc:
            raise ReadingError("读数范围必须是数字。") from exc
    else:
        try:
            low = high = float(value)
        except (TypeError, ValueError) as exc:
            raise ReadingError("读数必须是数字。") from exc
    if not (isfinite(low) and isfinite(high)):
        raise ReadingError("读数必须是有限数字。")
    if low > high + TOLERANCE:
        raise ReadingError("读数范围的下限不能高于上限。")
    return Reading(low, max(low, high))


def stored(reading: Reading):
    """Serialise a Reading for a dataset row: points stay plain numbers."""
    if reading.point:
        return float(reading.value)
    return {"low": float(reading.low), "high": float(reading.high)}


def parse_text(text: str) -> tuple[Reading, bool]:
    """Parse a CSV cell; the second value says whether it was written as a range."""
    for separator in SEPARATORS:
        if separator in text:
            low, _, high = text.partition(separator)
            try:
                reading = Reading(float(low.strip()), float(high.strip()))
            except ValueError as exc:
                raise ReadingError("读数范围应写成「下限~上限」。") from exc
            if reading.low > reading.high + TOLERANCE:
                raise ReadingError("读数范围的下限不能高于上限。")
            return reading.clamped(), True
    try:
        return Reading(float(text), float(text)), False
    except ValueError as exc:
        raise ReadingError("应为数字或「下限~上限」范围。") from exc


def format_text(value) -> str:
    reading = as_reading(value)
    if reading.point:
        return f"{reading.value:g}"
    return f"{reading.low:g}~{reading.high:g}"


def bounds(value) -> tuple[float, float]:
    reading = as_reading(value)
    return reading.low, reading.high
