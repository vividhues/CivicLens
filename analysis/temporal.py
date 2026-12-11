"""Temporal sentiment volume"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from .sentiment import SENTIMENT_LABELS


_MIN_PERIOD_COMMENTS = 10


@dataclass
class TemporalResult:
    series: pd.DataFrame
    change_points: list[dict]
    frequency: str
    span_days: float
    summary: dict
    warnings: list[str] = field(default_factory=list)


def _choose_frequency(dates: pd.Series, requested: str) -> str:
    requested = (requested or "auto").lower()
    if requested in {"day", "daily", "d"}:
        return "D"
    if requested in {"week", "weekly", "w"}:
        return "W-MON"
    if requested in {"month", "monthly", "m"}:
        return "MS"
    span_days = (dates.max() - dates.min()).total_seconds() / 86400 if len(dates) else 0
    if span_days <= 21:
        return "D"
    if span_days <= 200:
        return "W-MON"
    return "MS"


def _frequency_label(freq: str) -> str:
    return {"D": "Daily", "W-MON": "Weekly", "MS": "Monthly"}.get(freq, freq)


def analyze_temporal(
    dates: Sequence | pd.Series,
    sentiment_labels: Sequence[str],
    sentiment_scores: Sequence[float] | None = None,
    emotion_labels: Sequence[str] | None = None,
    frequency: str = "auto",
    z_threshold: float = 1.6,
) -> TemporalResult:
    parsed = pd.to_datetime(pd.Series(dates), errors="coerce")
    frame = pd.DataFrame(
        {
            "date": parsed,
            "sentiment": list(sentiment_labels),
        }
    )
    if sentiment_scores is not None:
        frame["sentiment_score"] = list(sentiment_scores)
    if emotion_labels is not None:
        frame["emotion"] = list(emotion_labels)
    frame = frame.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    warnings: list[str] = []
    if frame.empty:
        return TemporalResult(
            series=pd.DataFrame(),
            change_points=[],
            frequency=frequency,
            span_days=0.0,
            summary={"n_with_dates": 0},
            warnings=["No parseable dates were found, so temporal analysis is unavailable."],
        )
    if len(frame) < 5:
        warnings.append("Fewer than five dated records: temporal patterns are only illustrative.")
    span_days = float((frame["date"].max() - frame["date"].min()).total_seconds() / 86400)
    if span_days < 1:
        warnings.append("All records fall on one date; trend analysis is not meaningful.")
    warnings.append("Temporal association is not causation. A shift is reported, not explained.")

    freq = _choose_frequency(frame["date"], frequency)
    grouped = frame.set_index("date").groupby(pd.Grouper(freq=freq))
    rows: list[dict] = []
    for period, group in grouped:
        if len(group) == 0:
            rows.append(
                {
                    "period": period,
                    "comments": 0,
                    "mean_score": np.nan,
                    **{label: 0.0 for label in SENTIMENT_LABELS},
                    "dominant_emotion": None,
                }
            )
            continue
        counts = group["sentiment"].value_counts()
        total = len(group)
        row = {
            "period": period,
            "comments": int(total),
            "mean_score": round(float(group["sentiment_score"].mean()), 3) if "sentiment_score" in group else np.nan,
        }
        for label in SENTIMENT_LABELS:
            row[label] = round(float(counts.get(label, 0) / total * 100), 2)
        if "emotion" in group and group["emotion"].notna().any():
            row["dominant_emotion"] = str(group["emotion"].mode().iloc[0])
        else:
            row["dominant_emotion"] = None
        rows.append(row)

    series = pd.DataFrame(rows)
    series["period_label"] = series["period"].dt.strftime("%d %b %Y")
    series["negative_rolling"] = series["negative"].rolling(3, min_periods=1).mean()
    series["volume_rolling"] = series["comments"].rolling(3, min_periods=1).mean()

    change_points: list[dict] = []
    if len(series) >= 3:
        differences = series["negative"].diff()
        std = float(differences.std(skipna=True))
        threshold = max(4.0, (std if np.isfinite(std) else 0.0) * z_threshold)
        for idx in range(1, len(series)):
            delta = differences.iloc[idx]
            if not np.isfinite(delta) or abs(delta) < threshold:
                continue
            if (
                int(series["comments"].iloc[idx]) < _MIN_PERIOD_COMMENTS
                or int(series["comments"].iloc[idx - 1]) < _MIN_PERIOD_COMMENTS
            ):
                continue
            change_points.append(
                {
                    "period": series["period_label"].iloc[idx],
                    "previous_period": series["period_label"].iloc[idx - 1],
                    "delta_negative_points": round(float(delta), 1),
                    "negative_share": float(series["negative"].iloc[idx]),
                    "previous_negative_share": float(series["negative"].iloc[idx - 1]),
                    "comments": int(series["comments"].iloc[idx]),
                    "direction": "more negative" if delta > 0 else "less negative",
                    "z_like_score": round(float(delta / std), 2) if std > 0 else None,
                }
            )
        change_points = sorted(change_points, key=lambda item: abs(item["delta_negative_points"]), reverse=True)[:5]

    non_empty = series[series["comments"] > 0]
    peak_negative = non_empty.loc[non_empty["negative"].idxmax()] if not non_empty.empty else None
    peak_volume = non_empty.loc[non_empty["comments"].idxmax()] if not non_empty.empty else None

    trend = "stable"
    if len(non_empty) >= 4:
        third = max(1, len(non_empty) // 3)
        first_mean = float(non_empty["negative"].head(third).mean())
        last_mean = float(non_empty["negative"].tail(third).mean())
        if last_mean - first_mean >= 8:
            trend = "more negative"
        elif first_mean - last_mean >= 8:
            trend = "less negative"

    summary = {
        "n_with_dates": int(len(frame)),
        "date_start": str(frame["date"].min()),
        "date_end": str(frame["date"].max()),
        "span_days": round(span_days, 1),
        "frequency": _frequency_label(freq),
        "periods": int(len(series)),
        "peak_negative_period": str(peak_negative["period_label"]) if peak_negative is not None else None,
        "peak_negative_share": round(float(peak_negative["negative"]), 1) if peak_negative is not None else 0.0,
        "peak_volume_period": str(peak_volume["period_label"]) if peak_volume is not None else None,
        "peak_volume": int(peak_volume["comments"]) if peak_volume is not None else 0,
        "trend": trend,
        "n_change_points": len(change_points),
        "warnings": warnings,
    }
    return TemporalResult(
        series=series,
        change_points=change_points,
        frequency=_frequency_label(freq),
        span_days=span_days,
        summary=summary,
        warnings=warnings,
    )
