"""Supplementary measurements for ranged trial segments.

Operators on either machine may submit refined readings for the same reel at the
same time.  Each submission is merged into the stored readings by intersection,
so the recorded range can only narrow.  If any reading contradicts what is
already recorded the whole submission is rejected.  The merged readings and the
rejudged rows are written in one transaction, and retrying an identical
submission is recognised by its digest so it is not recorded twice.

The lock is per ``(run, reel)`` row, so a reel that is busy rejudging never
blocks supplements for a different reel.
"""

import hashlib
import json

from fastapi import HTTPException
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from src.business.algorithm import LABELS_BY_SIGNAL, SIGNALS, judge, load_baselines, summarize
from src.business.profile import PROFILE
from src.config.settings import Session
from src.constants.workflow import Stage
from src.models.base import utcnow
from src.models.supplement import Supplement
from src.schemas.resources import supplement_view
from src.services import runs
from src.services.audit import record
from src.utils.readings import (
    RANGE_KEYS,
    Reading,
    ReadingError,
    as_reading,
    format_text,
    parse_text,
    stored,
)

BOUNDS = {field["key"]: (field.get("min"), field.get("max")) for field in PROFILE["columns"]}


def _reading(key, value) -> Reading:
    try:
        reading = as_reading(value) if not isinstance(value, str) else _text(value)
    except ReadingError as exc:
        raise HTTPException(422, f"{LABELS_BY_SIGNAL[key]}{exc}") from exc
    low, high = BOUNDS.get(key, (None, None))
    if low is not None and reading.low < low:
        raise HTTPException(422, f"{LABELS_BY_SIGNAL[key]}超出允许范围。")
    if high is not None and reading.high > high:
        raise HTTPException(422, f"{LABELS_BY_SIGNAL[key]}超出允许范围。")
    return reading


def _text(value: str) -> Reading:
    reading, _ = parse_text(value)
    return reading


def _submission(body, segments):
    """Parse and validate a whole submission before touching stored state."""
    if body.reel not in {segment["reel"] for segment in segments.values()}:
        raise HTTPException(422, "补测卷号与试录段不属于同一卷。")
    submitted: dict[str, dict[str, Reading]] = {}
    for item in body.segments:
        segment = segments.get(item.sample_id)
        if segment is None:
            raise HTTPException(422, f"试录段 {item.sample_id} 不属于这次计算。")
        if segment["reel"] != body.reel:
            raise HTTPException(422, f"试录段 {item.sample_id} 不属于 {body.reel}。")
        if all(as_reading(segment["readings"][key]).point for key in RANGE_KEYS):
            raise HTTPException(422, f"试录段 {item.sample_id} 没有区间读数，无需补测。")
        readings = {}
        for key in RANGE_KEYS:
            value = getattr(item, key)
            if value is not None:
                readings[key] = _reading(key, value)
        if not readings:
            raise HTTPException(422, f"试录段 {item.sample_id} 没有填写补测读数。")
        if item.sample_id in submitted:
            raise HTTPException(422, f"试录段 {item.sample_id} 重复提交。")
        submitted[item.sample_id] = readings
    return submitted


def _digest(submitted: dict[str, dict[str, Reading]]) -> str:
    payload = {
        sample: {key: format_text(reading) for key, reading in sorted(readings.items())}
        for sample, readings in sorted(submitted.items())
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _current(segment, merged, sample_id, key) -> Reading:
    if key in merged.get(sample_id, {}):
        return as_reading(merged[sample_id][key])
    return as_reading(segment["readings"][key])


def _merge(segments, merged, submitted):
    """Intersect every submitted reading with what is already recorded.

    Conflicts raise before anything is written, so the whole submission is
    rejected as a unit.
    """
    result = {sample: dict(values) for sample, values in merged.items()}
    for sample_id, readings in submitted.items():
        segment = segments[sample_id]
        for key, reading in readings.items():
            combined = _current(segment, result, sample_id, key).intersect(reading)
            if combined is None:
                raise HTTPException(
                    409,
                    f"试录段 {sample_id} 的{LABELS_BY_SIGNAL[key]}与已收录读数冲突，整份补测退回。",
                )
            result.setdefault(sample_id, {})[key] = stored(combined)
    return result


def _rejudge(run, reel, segments, merged):
    baselines = load_baselines(run.result)
    rows = {}
    for sample_id, segment in segments.items():
        if segment["reel"] != reel:
            continue
        readings = {key: _current(segment, merged, sample_id, key) for key in SIGNALS}
        row = {
            "sample_id": sample_id,
            "reel": reel,
            "start_s": segment["start_s"],
            "end_s": segment["end_s"],
            "speed": segment["speed"],
            **readings,
            "rejudged": True,
        }
        rows[sample_id] = judge(baselines[segment["speed"]], row)
    return rows


def _ensure(db, run_id, reel):
    supplement = db.scalar(select(Supplement).where(Supplement.run_id == run_id, Supplement.reel == reel))
    if supplement is None:
        try:
            with db.begin_nested():
                supplement = Supplement(run_id=run_id, reel=reel, readings={}, rows={}, digests=[], revision=0)
                db.add(supplement)
                db.flush()
        except IntegrityError:
            # Another machine created the reel row first; lock and continue.
            pass
    locked = db.scalar(
        select(Supplement)
        .where(Supplement.run_id == run_id, Supplement.reel == reel)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if locked is None:
        raise HTTPException(409, "这一卷的补测正在入库，请稍后重试。")
    return locked


RETRIES = 5


def submit(run_id, body, actor):
    for attempt in range(RETRIES):
        try:
            return _submit_once(run_id, body, actor)
        except _StaleSubmission:
            if attempt == RETRIES - 1:
                raise HTTPException(409, "这一卷的补测接连被另一台机更新，请重新提交。") from None


class _StaleSubmission(Exception):
    """Another machine merged this reel first; re-read and retry the merge."""


def _submit_once(run_id, body, actor):
    with Session.begin() as db:
        run = runs.require(db, run_id)
        if run.status != Stage.SUCCEEDED.value or not run.result:
            raise HTTPException(409, "计算成功后才能提交补测。")
        segments = run.result.get("segments")
        if not segments:
            raise HTTPException(409, "计算单缺少试录段读数，请重新提交计算。")
        submitted = _submission(body, segments)
        supplement = _ensure(db, run_id, body.reel)
        digest = _digest(submitted)
        if digest in (supplement.digests or []):
            return supplement_view(supplement, include_rows=True, duplicate=True)
        seen = supplement.revision
        merged = _merge(segments, supplement.readings or {}, submitted)
        rows = _rejudge(run, body.reel, segments, merged)
        digests = (supplement.digests or [])[-199:] + [digest]
        # A compare-and-swap on the revision counter keeps the merge safe even
        # where the row lock above is advisory (e.g. SQLite): if another machine
        # wrote first the revision has moved, this update matches no row, and the
        # merge is retried against the newer readings instead of dropping this
        # machine's narrowing.
        change = db.execute(
            update(Supplement)
            .where(Supplement.id == supplement.id, Supplement.revision == seen)
            .values(readings=merged, rows=rows, digests=digests, revision=seen + 1, updated_at=utcnow())
        )
        if not change.rowcount:
            raise _StaleSubmission
        record(db, actor, "supplement_recorded", f"{run_id}:{body.reel}")
        db.refresh(supplement)
        return supplement_view(supplement, include_rows=True)


def list_for_run(db, run_id):
    return list(
        db.scalars(
            select(Supplement).where(Supplement.run_id == run_id).order_by(Supplement.updated_at, Supplement.reel)
        )
    )


def effective_rows(db, run):
    """Base judgment overlaid with the latest rejudged rows per reel."""
    if not run.result:
        return []
    overlay = {}
    for supplement in list_for_run(db, run.id):
        overlay.update(supplement.rows or {})
    return [overlay.get(row["sample_id"], row) for row in run.result["rows"]]


def effective_result(db, run):
    """The run result with every recorded supplement applied."""
    rows = effective_rows(db, run)
    base = run.result or {}
    summary = summarize(rows, len(base.get("baselines", {})))
    segments = {}
    for sample_id, segment in (base.get("segments") or {}).items():
        segments[sample_id] = {**segment, "readings": dict(segment["readings"])}
    supplements = list_for_run(db, run.id)
    for supplement in supplements:
        for sample_id, readings in (supplement.readings or {}).items():
            if sample_id in segments:
                segments[sample_id]["readings"].update(readings)
    return {
        **base,
        **summary,
        "segments": segments,
        "supplements": [supplement_view(item) for item in supplements],
    }
