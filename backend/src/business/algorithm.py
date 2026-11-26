"""Route each trial segment to a same-speed comparison and retransfer decision.

Reference and holdout segments are single readings used to fit the same-speed
baseline.  A trial segment may instead arrive with a range for high-frequency
loss and/or inter-track phase.  Such a segment is judged against the same-speed
baseline by scanning every reading combination the range allows: pass when all
combinations stay inside the boundary, retransfer when all of them exceed it,
and pending supplementary measurement when the range straddles it.

The fitted baselines and the trial readings are stored with the run so a later
supplementary measurement can be rejudged against the very same baseline.
"""

from itertools import product
from math import isfinite

import numpy as np

from src.utils.readings import RANGE_KEYS, ReadingError, as_reading, format_text, stored

from .calibration import SpeedBaseline

ACTION_BY_SIGNAL = {
    "left_gain": "检查左轨校准增益",
    "right_gain": "检查右轨校准增益",
    "phase": "校正双轨磁头方位角",
    "treble_loss": "清洁磁头并核对高频测试音",
    "flutter": "复测压带轮与带速稳定性",
    "noise": "检查接地与前级底噪",
}
LABELS_BY_SIGNAL = {
    "left_gain": "左轨电平差",
    "right_gain": "右轨电平差",
    "phase": "双轨相位差",
    "treble_loss": "高频相对损失",
    "flutter": "抖晃率",
    "noise": "静音底噪",
}
SIGNALS = tuple(ACTION_BY_SIGNAL)
SPEEDS = ("9.5", "19")
COHORTS = ("参考", "留出", "待检")
BASELINE_VERSION = 1


def _matrix(rows: list[dict]) -> np.ndarray:
    return np.asarray(
        [[as_reading(row[key]).value for key in SIGNALS] for row in rows], dtype=float
    )


def _corner_vectors(row: dict) -> list[list[float]]:
    """Every endpoint combination a ranged trial reading can take."""
    readings = [as_reading(row[key]) for key in SIGNALS]
    ranged = [index for index, reading in enumerate(readings) if not reading.point]
    vectors = []
    for sides in product((0, 1), repeat=len(ranged)):
        vector = [reading.value for reading in readings]
        for index, side in zip(ranged, sides):
            vector[index] = readings[index].low if side == 0 else readings[index].high
        vectors.append(vector)
    return vectors


def _ranged_axes(row: dict) -> list[tuple[int, float, float]]:
    """The free reading dimensions a range allows, with their bounds."""
    axes = []
    for index, key in enumerate(SIGNALS):
        reading = as_reading(row[key])
        if not reading.point:
            axes.append((index, reading.low, reading.high))
    return axes


def _ternary(function, low: float, high: float) -> float:
    """Location of the minimum of a convex one-dimensional function."""
    for _ in range(40):
        if high - low <= 1e-9:
            break
        first = low + (high - low) / 3
        second = high - (high - low) / 3
        if function(first) < function(second):
            high = second
        else:
            low = first
    return (low + high) / 2


def _minimum_score(baseline: SpeedBaseline, row: dict) -> float:
    """Smallest raw composite score reachable anywhere in the reading range.

    The composite score is convex, so its maximum over the range is at a corner
    but its minimum may sit inside.  Only the ranged quantities are free, and as
    the point moves affinely with them the score stays convex, so ternary search
    over the free values is exact.  At most two quantities (phase and
    high-frequency loss) can be ranged, so at most two nested searches run.
    """
    model = baseline.model
    axes = _ranged_axes(row)
    base = np.asarray(
        [(as_reading(row[key]).value - model.centers[index]) / model.scales[index]
         for index, key in enumerate(SIGNALS)],
        dtype=float,
    )
    projection = model.axes.T @ model.axes
    residual_form = (np.eye(len(SIGNALS)) - projection) / model.average_residual
    location_form = 0.5 * (model.axes.T @ np.diag(1.0 / model.axis_variances) @ model.axes)
    directions = np.zeros((len(axes), len(SIGNALS)))
    for slot, (index, _, _) in enumerate(axes):
        directions[slot, index] = 1.0 / model.scales[index]
    origin = base - (np.asarray([as_reading(row[SIGNALS[index]]).value for index, _, _ in axes]) @ directions
                     if axes else 0.0)

    def score(values):
        z = origin + np.asarray(values, dtype=float) @ directions
        return max(float(z @ residual_form @ z), float(z @ location_form @ z))

    if not axes:
        return score([])
    if len(axes) == 1:
        _, low, high = axes[0]
        return score([_ternary(lambda value: score([value]), low, high)])
    (_, low_a, high_a), (_, low_b, high_b) = axes[0], axes[1]

    def inner(outer):
        return _ternary(lambda value: score([value, outer]), low_a, high_a)

    best = _ternary(lambda outer: score([inner(outer), outer]), low_b, high_b)
    return score([inner(best), best])


def _range_note(row: dict) -> str:
    parts = [
        f"{LABELS_BY_SIGNAL[key]} {format_text(row[key])}"
        for key in SIGNALS
        if not as_reading(row[key]).point
    ]
    return "；".join(parts) if parts else "—"


def _validate(rows: list[dict], parameter: float) -> None:
    if not isfinite(parameter) or not 0.8 <= parameter <= 0.99:
        raise ValueError("留出合格分位必须在 0.80 到 0.99 之间。")
    identifiers = set()
    for row in rows:
        identifier = row["sample_id"]
        if identifier in identifiers:
            raise ValueError(f"试录段号 {identifier} 重复。")
        identifiers.add(identifier)
        if row["speed"] not in SPEEDS or row["cohort"] not in COHORTS:
            raise ValueError(f"{identifier} 的带速或样本用途无法识别。")
        if row["end_s"] <= row["start_s"]:
            raise ValueError(f"{identifier} 的结束时间必须晚于起始时间。")
        for key in SIGNALS:
            try:
                reading = as_reading(row[key])
            except ReadingError as exc:
                raise ValueError(f"{identifier} 的{LABELS_BY_SIGNAL[key]}{exc}") from exc
            if not reading.point:
                if key not in RANGE_KEYS:
                    raise ValueError(f"{identifier} 的{LABELS_BY_SIGNAL[key]}只能填写单个读数。")
                if row["cohort"] != "待检":
                    raise ValueError(f"{identifier} 为{row['cohort']}段，{LABELS_BY_SIGNAL[key]}需填写单个读数。")


def _state(row: dict) -> str:
    """Reading state for a result row, tolerating results from older runs."""
    state = row.get("state")
    if state in ("pass", "retransfer", "pending"):
        return state
    return "retransfer" if row.get("score", 0) > 1 else "pass"


def summarize(rows: list[dict], baseline_count: int) -> dict:
    ordered = sorted(rows, key=lambda row: (-row["score"], row["sample_id"]))
    retransfer_total = sum(_state(row) == "retransfer" for row in ordered)
    pending_total = sum(_state(row) == "pending" for row in ordered)
    passed = len(ordered) - retransfer_total - pending_total
    summary = f"已比对 {len(ordered)} 条试录段，其中 {retransfer_total} 条进入复录交班"
    summary += f"，{pending_total} 条待补测。" if pending_total else "。"
    return {
        "summary": summary,
        "metrics": [
            {"label": "待检段", "value": len(ordered)},
            {"label": "建议复录", "value": retransfer_total},
            {"label": "待补测", "value": pending_total},
            {"label": "通过校准", "value": passed},
            {"label": "带速基线", "value": baseline_count},
        ],
        "rows": ordered,
    }


def _fit_baselines(rows: list[dict], parameter: float, speeds) -> tuple[dict[str, SpeedBaseline], list[str]]:
    baselines: dict[str, SpeedBaseline] = {}
    notes = []
    for speed in speeds:
        samples = [row for row in rows if row["speed"] == speed and row["cohort"] != "待检"]
        reference = [row for row in samples if row["cohort"] == "参考"]
        holdout = [row for row in samples if row["cohort"] == "留出"]
        if len(reference) < 12 or len(holdout) < 8:
            raise ValueError(f"{speed} cm/s 带速需要至少 12 条参考段和 8 条留出段。")
        baseline = SpeedBaseline.fit(speed, reference, _matrix(reference), _matrix(holdout), parameter)
        baselines[speed] = baseline
        notes.append(
            f"{speed} cm/s 使用 {len(reference)} 条参考段与 {len(holdout)} 条留出段。"
            f"前两主成分保留 {baseline.model.explained_share:.1%} 的参考方差，"
            f"综合分门槛 {baseline.threshold:.3f}。"
        )
    return baselines, notes


def judge(baseline: SpeedBaseline, row: dict) -> dict:
    """Judge one trial segment against a fitted same-speed baseline."""
    corners = np.asarray(_corner_vectors(row), dtype=float)
    positions, residual, projected = baseline.model.measure(corners)
    by_residual, by_location = baseline.model.scores(positions, residual)
    ratios = np.maximum(by_residual, by_location) / baseline.threshold

    worst = int(ratios.argmax())
    highest = float(ratios[worst])
    corner_low = float(ratios.min())
    if highest <= 1:
        state = "pass"
    elif corner_low <= 1:
        state = "pending"
    elif _ranged_axes(row) and _minimum_score(baseline, row) / baseline.threshold <= 1:
        # Every corner exceeds the boundary, but the score is convex and may dip
        # back under it inside the range, so a supplementary reading is needed.
        state = "pending"
    else:
        state = "retransfer"

    midpoint = baseline.model.measure(corners.mean(axis=0, keepdims=True))[0][0]
    nearest = baseline.nearest(midpoint)
    if by_residual[worst] >= by_location[worst]:
        deviations = residual[worst]
        interpretation = "重构残差"
    else:
        deviations = projected[worst]
        interpretation = "主成分偏移"
    signal = SIGNALS[int(np.abs(deviations).argmax())]
    ranged = [LABELS_BY_SIGNAL[key] for key in SIGNALS if not as_reading(row[key]).point]
    if state == "pass":
        evidence = "未越同速边界"
        decision = "通过校准"
    elif state == "pending":
        evidence = f"{LABELS_BY_SIGNAL[signal]} · {interpretation} · 范围横跨边界"
        decision = "待补测 · 补测" + "与".join(ranged) + "读数"
    else:
        evidence = f"{LABELS_BY_SIGNAL[signal]} · {interpretation}"
        decision = f"建议复录 · {ACTION_BY_SIGNAL[signal]}"
    return {
        "sample_id": row["sample_id"],
        "reel": row["reel"],
        "start_s": row["start_s"],
        "end_s": row["end_s"],
        "interval": f'{row["start_s"]:g}–{row["end_s"]:g} 秒',
        "speed": f"{baseline.speed} cm/s",
        "score": round(highest, 5),
        "state": state,
        "range_note": _range_note(row),
        "readings": {key: format_text(row[key]) for key in RANGE_KEYS},
        "evidence": evidence,
        "ref_segment": baseline.reference_ids[nearest],
        "decision": decision,
        "rejudged": bool(row.get("rejudged")),
    }


def _result(rows: list[dict], baselines: dict[str, SpeedBaseline], notes: list[str], trial: list[dict]) -> dict:
    summary = summarize(rows, len(baselines))
    segments = {}
    for row in trial:
        segments[row["sample_id"]] = {
            "reel": row["reel"],
            "start_s": row["start_s"],
            "end_s": row["end_s"],
            "speed": row["speed"],
            "readings": {key: stored(as_reading(row[key])) for key in SIGNALS},
        }
    return {
        **summary,
        "segments": segments,
        "baselines": {speed: baseline.as_dict() for speed, baseline in baselines.items()},
        "baseline_version": BASELINE_VERSION,
        "notes": notes + [
            "相对分越过 1 时建议复录。高频与相位允许填写区间读数，范围内取到的最小与最大相对分沿用同速基线判读："
            "全部低于门槛放行、全部高于门槛复录、横跨门槛则待补测。参考段用于定位机台差异，复录后需复测同一时间区间。"
        ],
    }


def analyze(rows: list[dict], parameter: float) -> dict:
    _validate(rows, parameter)
    trial = [row for row in rows if row["cohort"] == "待检"]
    if not trial:
        raise ValueError("测量表中至少需要一个待检段。")
    speeds = [speed for speed in SPEEDS if any(row["speed"] == speed for row in trial)]
    baselines, notes = _fit_baselines(rows, parameter, speeds)
    results = [judge(baselines[row["speed"]], row) for row in trial]
    return _result(results, baselines, notes, trial)


def load_baselines(result: dict) -> dict[str, SpeedBaseline]:
    if result.get("baseline_version") != BASELINE_VERSION:
        raise ValueError("计算单的基线版本无法识别，请重新提交计算。")
    return {
        speed: SpeedBaseline.from_dict(data)
        for speed, data in result["baselines"].items()
    }
