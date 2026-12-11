"""Automatic dataset profiling"""

from __future__ import annotations

import copy
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

TEXT_HINTS = (
    "comment",
    "feedback",
    "review",
    "response",
    "text",
    "message",
    "description",
    "content",
    "opinion",
    "suggestion",
    "complaint",
    "grievance",
    "remark",
    "narrative",
    "body",
    "answer",
    "quote",
    "statement",
    "submission",
    "concern",
    "review_text",
)
DATE_HINTS = ("date", "time", "timestamp", "created", "submitted", "published", "day", "month", "year")
AUTHOR_HINTS = (
    "author",
    "user",
    "username",
    "account",
    "handle",
    "respondent",
    "submitter",
    "citizen",
    "email",
    "participant",
    "commenter",
)
CATEGORY_HINTS = (
    "category",
    "group",
    "segment",
    "type",
    "stakeholder",
    "department",
    "topic",
    "theme",
    "channel",
    "source",
    "cohort",
    "role",
    "sector",
)
LOCATION_HINTS = (
    "location",
    "region",
    "state",
    "district",
    "city",
    "area",
    "zone",
    "country",
    "pincode",
    "pin",
    "address",
    "village",
    "block",
    "ward",
)
CLAUSE_HINTS = ("clause", "section", "article", "provision", "policy_section", "rule", "paragraph")
SENTIMENT_HINTS = ("sentiment", "polarity", "sentiment_label", "target", "label")
EMOTION_HINTS = ("emotion", "feeling", "affect")
CONSTRUCTIVE_HINTS = ("constructive", "constructiveness", "useful", "quality", "informative")
RATING_HINTS = ("rating", "score", "stars", "satisfaction", "grade")

SENTIMENT_VALUE_MAP = {
    "positive": "positive",
    "pos": "positive",
    "p": "positive",
    "negative": "negative",
    "neg": "negative",
    "n": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "mixed": "neutral",
    "somewhat positive": "positive",
    "somewhat negative": "negative",
    "very positive": "positive",
    "very negative": "negative",
    "support": "positive",
    "oppose": "negative",
    "supportive": "positive",
    "critical": "negative",
}


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def _has_hint(name: str, hints: Iterable[str]) -> bool:
    normalised = _norm_name(name)
    return any(hint in normalised for hint in hints)


def is_clause_column(name: str) -> bool:
    """True column name"""
    return _has_hint(name, CLAUSE_HINTS)


def _string_values(series: pd.Series) -> pd.Series:
    return series.dropna().astype(str).str.strip().replace({"": np.nan}).dropna()


def _avg_length(values: pd.Series) -> float:
    if values.empty:
        return 0.0
    return float(values.str.len().mean())


def _unique_ratio(values: pd.Series, total: int) -> float:
    if total <= 0:
        return 0.0
    return float(values.nunique() / total)


def _is_numeric_dtype(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series)) and not bool(pd.api.types.is_bool_dtype(series))


def _parse_date_ratio(values: pd.Series) -> tuple[float, int]:
    sample = values.head(120)
    if sample.empty:
        return 0.0, 0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            except (TypeError, ValueError):
                parsed = pd.to_datetime(sample, errors="coerce")
    except Exception:
        return 0.0, 0
    valid = parsed.dropna()
    if valid.empty:
        return 0.0, 0
    ratio = len(valid) / len(sample)
    return float(ratio), int(valid.nunique())


def _label_match_ratio(values: pd.Series, allowed: Iterable[str]) -> float:
    if values.empty:
        return 0.0
    allowed_set = {str(item).lower() for item in allowed}
    normalised = values.astype(str).str.strip().str.lower()
    return float(normalised.isin(allowed_set).mean())


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    non_null: int
    missing: int
    missing_pct: float
    unique: int
    unique_ratio: float
    avg_length: float
    sample_values: list[str]
    role: str = "other"
    confidence: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "Column": self.name,
            "Type": self.dtype,
            "Non-null": self.non_null,
            "Missing %": round(self.missing_pct * 100, 1),
            "Unique": self.unique,
            "Avg length": round(self.avg_length, 1),
            "Detected role": self.role.replace("_", " ").title(),
            "Confidence": f"{self.confidence:.0%}",
        }


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    columns: list[ColumnProfile]
    text_col: str | None = None
    date_col: str | None = None
    author_col: str | None = None
    category_col: str | None = None
    location_col: str | None = None
    clause_col: str | None = None
    sentiment_label_col: str | None = None
    emotion_label_col: str | None = None
    constructiveness_label_col: str | None = None
    rating_col: str | None = None
    capabilities: dict[str, dict[str, Any]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    duplicate_rows: int = 0
    missing_cells: int = 0
    source_name: str = ""

    @property
    def column_names(self) -> list[str]:
        return [column.name for column in self.columns]

    def role_map(self) -> dict[str, str | None]:
        return {
            "text": self.text_col,
            "date": self.date_col,
            "author": self.author_col,
            "category": self.category_col,
            "location": self.location_col,
            "clause": self.clause_col,
            "sentiment_label": self.sentiment_label_col,
            "emotion_label": self.emotion_label_col,
            "constructiveness_label": self.constructiveness_label_col,
            "rating": self.rating_col,
        }

    def column_options(self, role: str) -> list[str]:
        role_to_field = {
            "text": self.text_col,
            "date": self.date_col,
            "author": self.author_col,
            "category": self.category_col,
            "location": self.location_col,
            "clause": self.clause_col,
            "sentiment_label": self.sentiment_label_col,
            "emotion_label": self.emotion_label_col,
            "constructiveness_label": self.constructiveness_label_col,
            "rating": self.rating_col,
        }
        detected = role_to_field.get(role)
        return [detected] if detected else []

    def display_frame(self) -> pd.DataFrame:
        return pd.DataFrame([column.to_dict() for column in self.columns])

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows": self.n_rows,
            "n_cols": self.n_cols,
            "text_col": self.text_col,
            "date_col": self.date_col,
            "author_col": self.author_col,
            "category_col": self.category_col,
            "location_col": self.location_col,
            "clause_col": self.clause_col,
            "sentiment_label_col": self.sentiment_label_col,
            "emotion_label_col": self.emotion_label_col,
            "constructiveness_label_col": self.constructiveness_label_col,
            "rating_col": self.rating_col,
            "capabilities": self.capabilities,
            "warnings": self.warnings,
            "duplicate_rows": self.duplicate_rows,
            "missing_cells": self.missing_cells,
            "source_name": self.source_name,
            "columns": [column.to_dict() for column in self.columns],
        }


def _detect_sentiment_scale(numbers: list[float]) -> str | None:
    """detect sentiment scale"""
    if not numbers:
        return None
    low, high = min(numbers), max(numbers)
    if low >= 0.0 and high <= 1.0:
        return "binary" if set(round(value, 6) for value in numbers) <= {0.0, 1.0} else "probability"
    if low >= 1.0 and high <= 5.0:
        return "1-5"
    if low >= 1.0 and high <= 10.0:
        return "1-10"
    if low >= -1.0 and high <= 1.0:
        return "polarity"
    if low >= 0.0 and high <= 100.0:
        return "percentage"
    return None


def _map_sentiment_number(value: float, scale: str) -> Any:
    if scale == "binary":
        return "positive" if value >= 0.5 else "negative"
    if scale == "probability":
        return "positive" if value > 0.55 else ("negative" if value < 0.45 else "neutral")
    if scale == "percentage":
        return "positive" if value >= 50.0 else "negative"
    if scale == "polarity":
        return "negative" if value < -0.2 else ("positive" if value > 0.2 else "neutral")
    if scale == "1-5":
        return "negative" if value <= 2 else ("neutral" if value < 4 else "positive")
    if scale == "1-10":
        return "negative" if value <= 3 else ("neutral" if value <= 6 else "positive")
    return pd.NA


def normalize_sentiment_labels(values: pd.Series) -> pd.Series:
    """normalize sentiment labels"""
    texts: list[str | None] = []
    numbers: list[float] = []
    for value in values:
        if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
            texts.append(None)
            continue
        text = str(value).strip().lower()
        if text in SENTIMENT_VALUE_MAP:
            texts.append(SENTIMENT_VALUE_MAP[text])
            continue
        texts.append(None)
        try:
            numeric = float(text.rstrip("%"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric):
            numbers.append(numeric)

    scale = _detect_sentiment_scale(numbers)
    result: list[Any] = []
    for text, value in zip(texts, values):
        if text is not None:
            result.append(text)
            continue
        if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
            result.append(pd.NA)
            continue
        try:
            numeric = float(str(value).strip().lower().rstrip("%"))
        except (TypeError, ValueError):
            result.append(pd.NA)
            continue
        if scale is None or not np.isfinite(numeric):
            result.append(pd.NA)
        else:
            result.append(_map_sentiment_number(numeric, scale))
    return pd.Series(result, index=values.index, dtype="object")


def _detect_role(series: pd.Series, name: str, total: int) -> tuple[str, float, str]:
    values = _string_values(series)
    if not values.empty:
        avg_len = _avg_length(values)
        unique = int(values.nunique())
        unique_ratio = _unique_ratio(values, total)
        sample = values.head(60)
    else:
        avg_len, unique, unique_ratio, sample = 0.0, 0, 0.0, values

    # Dates first before
    date_ratio, date_unique = _parse_date_ratio(values)
    if _has_hint(name, DATE_HINTS) and date_ratio >= 0.45 and date_unique >= 2:
        return "date", min(0.99, 0.7 + date_ratio * 0.3), "Column name and parsed date values indicate time data."
    if date_ratio >= 0.85 and date_unique >= 3 and avg_len >= 6:
        return "date", min(0.95, 0.6 + date_ratio * 0.35), "Most sampled values parse as dates."

    # Sentiment emotion constructiveness
    if _has_hint(name, SENTIMENT_HINTS):
        normalised = normalize_sentiment_labels(sample)
        match = float(normalised.notna().mean()) if len(normalised) else 0.0
        if match >= 0.6:
            return "sentiment_label", 0.65 + match * 0.35, "Column name and label values match a sentiment target."
    if _has_hint(name, EMOTION_HINTS):
        match = _label_match_ratio(sample, {"anger", "fear", "frustration", "hope", "joy", "sadness", "surprise", "neutral", "other"})
        if match >= 0.6:
            return "emotion_label", 0.65 + match * 0.35, "Column name and values match emotion labels."
    if _has_hint(name, CONSTRUCTIVE_HINTS):
        match = _label_match_ratio(sample, {"constructive", "low_information", "destructive", "useful", "not_useful", "1", "0", "true", "false"})
        if match >= 0.6:
            return "constructiveness_label", 0.65 + match * 0.35, "Column name and values match constructiveness labels."

    # Clause fields
    if _has_hint(name, CLAUSE_HINTS):
        if unique <= max(40, total * 0.4) or _label_match_ratio(sample, {"clause", "section"}) > 0:
            return "clause", 0.82, "Column name indicates a policy clause/section field."

    if _has_hint(name, RATING_HINTS) and unique <= 20:
        return "rating", 0.8, "Column name indicates a rating or score."
    if _is_numeric_dtype(series) and 2 <= unique <= 10:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if not numeric.empty and numeric.min() >= 0 and numeric.max() <= 10:
            return "rating", 0.55, "Numeric column with a small ordinal range."

    if _has_hint(name, LOCATION_HINTS) and unique <= max(50, total * 0.35):
        return "location", 0.82, "Column name indicates geographic information."
    if _has_hint(name, CATEGORY_HINTS) and unique <= max(60, total * 0.4):
        return "category", 0.78, "Column name indicates a category or grouping field."

    # Author user IDs
    if _has_hint(name, AUTHOR_HINTS) and avg_len <= 60:
        return "author", 0.85, "Column name indicates an author or respondent identifier."
    id_like = bool(
        _has_hint(name, ("id", "code", "number", "reference"))
        and not _has_hint(name, TEXT_HINTS)
        and unique_ratio >= 0.8
    )
    if id_like:
        return "id", 0.8, "High-cardinality identifier column."
    if (
        not _has_hint(name, TEXT_HINTS)
        and avg_len <= 32
        and 0.08 <= unique_ratio <= 0.98
        and total >= 20
        and values.nunique() <= max(10, total * 0.9)
    ):
        return "author", 0.42, "Short, repeating values look like respondent identifiers."

    text_hint = _has_hint(name, TEXT_HINTS)
    if text_hint and avg_len >= 10:
        return "text", min(0.99, 0.65 + min(avg_len, 120) / 300), "Column name and free-text length indicate feedback text."
    if avg_len >= 35 and unique_ratio >= 0.35 and len(values) >= 2:
        return "text", 0.65, "Long, mostly unique values look like free-text feedback."
    if avg_len >= 18 and unique_ratio >= 0.6 and len(values) >= 2:
        return "text", 0.5, "Moderately long, mostly unique text values."

    if avg_len < 50 and unique <= max(30, total * 0.12) and unique_ratio < 0.45 and len(values) >= 2:
        return "category", 0.4, "Low-cardinality text values look like a grouping field."

    return "other", 0.0, "No specialised role detected."


def _build_capabilities(profile: DatasetProfile, policy_text: str | None, has_historical: bool) -> dict[str, dict[str, Any]]:
    text_ok = bool(profile.text_col)
    n = profile.n_rows
    capabilities: dict[str, dict[str, Any]] = {
        "sentiment": {
            "available": text_ok and n >= 3,
            "reason": "Requires a feedback text column." if not text_ok else ("Needs at least 3 rows." if n < 3 else "Available for all text feedback."),
        },
        "emotion": {
            "available": text_ok and n >= 3,
            "reason": "Requires a feedback text column." if not text_ok else "Lexicon-based emotion detection is available.",
        },
        "topics": {
            "available": text_ok and n >= 8,
            "reason": "Requires at least 8 text records for meaningful topic discovery." if n < 8 else "Available.",
        },
        "constructiveness": {
            "available": text_ok and n >= 3,
            "reason": "Requires a feedback text column." if not text_ok else "Heuristic + calibrated classifier.",
        },
        "arguments": {
            "available": text_ok and n >= 3,
            "reason": "Requires a feedback text column." if not text_ok else "Lightweight claim/reason extraction.",
        },
        "coordination": {
            "available": text_ok and n >= 8,
            "reason": "Requires at least 8 text records for similarity comparison." if n < 8 else "Similarity and time-window analysis available.",
        },
        "temporal": {
            "available": bool(profile.date_col) and n >= 5,
            "reason": "No date/time column detected. Select one manually if available."
            if not profile.date_col
            else "Date column detected.",
        },
        "clause_mapping": {
            "available": bool(policy_text and str(policy_text).strip()) or bool(profile.clause_col),
            "reason": "Upload a policy document or map a clause column to enable clause-level analysis.",
        },
        "category_breakdown": {
            "available": bool(profile.category_col),
            "reason": "No category/group column detected." if not profile.category_col else "Category breakdown available.",
        },
        "author_patterns": {
            "available": bool(profile.author_col),
            "reason": "No author/respondent column detected." if not profile.author_col else "Author-level grouping available.",
        },
        "blindspots": {
            "available": text_ok and n >= 15,
            "reason": "Requires at least 15 text records for rare-theme comparison." if n < 15 else "Available.",
        },
        "historical": {
            "available": bool(has_historical),
            "reason": "Upload a historical feedback dataset to enable cross-consultation matching." if not has_historical else "Historical comparison available.",
        },
    }
    return capabilities


def profile_dataframe(
    df: pd.DataFrame,
    source_name: str = "",
    policy_text: str | None = None,
    has_historical: bool = False,
) -> DatasetProfile:
    if df is None or len(df) == 0:
        raise ValueError("Cannot profile an empty dataset.")

    columns: list[ColumnProfile] = []
    for name in df.columns:
        series = df[name]
        values = _string_values(series)
        non_null = int(series.notna().sum())
        role, confidence, reason = _detect_role(series, str(name), len(df))
        columns.append(
            ColumnProfile(
                name=str(name),
                dtype=str(series.dtype),
                non_null=non_null,
                missing=int(len(df) - non_null),
                missing_pct=float((len(df) - non_null) / max(1, len(df))),
                unique=int(series.nunique(dropna=True)),
                unique_ratio=_unique_ratio(values, len(df)),
                avg_length=_avg_length(values),
                sample_values=[str(v)[:90] for v in values.head(3).tolist()],
                role=role,
                confidence=confidence,
                reason=reason,
            )
        )

    profile = DatasetProfile(
        n_rows=len(df),
        n_cols=len(df.columns),
        columns=columns,
        duplicate_rows=int(df.duplicated().sum()),
        missing_cells=int(df.isna().sum().sum()),
        source_name=source_name,
    )

    # Resolve duplicate detections
    def best(role: str) -> ColumnProfile | None:
        candidates = [column for column in columns if column.role == role]
        return max(candidates, key=lambda column: column.confidence) if candidates else None

    text_column = best("text")
    profile.text_col = text_column.name if text_column else None
    profile.date_col = getattr(best("date"), "name", None)
    profile.author_col = getattr(best("author"), "name", None)
    profile.category_col = getattr(best("category"), "name", None)
    profile.location_col = getattr(best("location"), "name", None)
    profile.clause_col = getattr(best("clause"), "name", None)
    profile.sentiment_label_col = getattr(best("sentiment_label"), "name", None)
    profile.emotion_label_col = getattr(best("emotion_label"), "name", None)
    profile.constructiveness_label_col = getattr(best("constructiveness_label"), "name", None)
    profile.rating_col = getattr(best("rating"), "name", None)

    # Prevent column used
    used: dict[str, str] = {}
    for role in (
        "text_col",
        "date_col",
        "author_col",
        "category_col",
        "location_col",
        "clause_col",
        "sentiment_label_col",
        "emotion_label_col",
        "constructiveness_label_col",
        "rating_col",
    ):
        value = getattr(profile, role)
        if value:
            if value in used:
                setattr(profile, role, None)
                profile.warnings.append(
                    f"Column '{value}' was detected for both {used[value].replace('_', ' ')} and {role.replace('_', ' ')}; kept the first."
                )
            else:
                used[value] = role

    if not profile.text_col:
        profile.warnings.append("No reliable feedback text column was detected. Select one manually on the Data page.")
    if len(df) < 15:
        profile.warnings.append("Very small dataset: statistical and clustering results will be unstable.")
    if profile.n_rows > 20_000:
        profile.warnings.append("Large dataset: the pipeline may take a while. Use the row cap in Analysis settings.")

    profile.capabilities = _build_capabilities(
        profile,
        policy_text=policy_text,
        has_historical=has_historical,
    )
    return profile


def apply_overrides(
    profile: DatasetProfile,
    overrides: dict[str, str | None],
    policy_text: str | None = None,
    has_historical: bool = False,
) -> DatasetProfile:
    """apply overrides"""
    updated = copy.deepcopy(profile)
    field_map = {
        "text": "text_col",
        "date": "date_col",
        "author": "author_col",
        "category": "category_col",
        "location": "location_col",
        "clause": "clause_col",
        "sentiment_label": "sentiment_label_col",
        "emotion_label": "emotion_label_col",
        "constructiveness_label": "constructiveness_label_col",
        "rating": "rating_col",
    }
    for role, field_name in field_map.items():
        if role in overrides:
            setattr(updated, field_name, overrides[role] or None)
    updated.capabilities = _build_capabilities(updated, policy_text=policy_text, has_historical=has_historical)
    return updated


def validate_schema(df: pd.DataFrame, profile: DatasetProfile) -> list[tuple[str, str]]:
    """Level message checks"""
    issues: list[tuple[str, str]] = []
    if not profile.text_col or profile.text_col not in df.columns:
        issues.append(("error", "No feedback text column was detected. Map one under Column mapping."))
    else:
        text = df[profile.text_col].astype("string").str.strip()
        empty = int((text.isna() | text.eq("")).sum())
        if empty:
            ratio = empty / max(1, len(df))
            level = "error" if ratio > 0.5 else "warn"
            issues.append((level, f"{empty:,} rows have empty feedback text in '{profile.text_col}'."))
    if len(df.columns) < 2:
        issues.append(("warn", "Only one column is present; grouping and trend analyses need more."))
    if profile.duplicate_rows:
        issues.append(("warn", f"{profile.duplicate_rows:,} completely duplicated rows."))
    cells = max(1, df.shape[0] * df.shape[1])
    if profile.missing_cells / cells > 0.25:
        issues.append(("warn", f"{profile.missing_cells / cells * 100:.0f}% of cells are empty."))
    if profile.date_col and profile.date_col in df.columns:
        parsed = pd.to_datetime(df[profile.date_col], errors="coerce", format="mixed")
        bad = int(parsed.isna().sum() - df[profile.date_col].isna().sum())
        if bad > 0:
            issues.append(("warn", f"{bad:,} values in '{profile.date_col}' are not parseable dates."))
    if profile.sentiment_label_col and profile.sentiment_label_col in df.columns:
        normalized = normalize_sentiment_labels(df[profile.sentiment_label_col])
        bad = int(normalized.isna().sum() - df[profile.sentiment_label_col].isna().sum())
        if bad > 0:
            issues.append(("warn", f"{bad:,} values in '{profile.sentiment_label_col}' are not recognisable sentiment labels."))
    for column in df.attrs.get("numeric_clause_columns", []):
        issues.append(
            (
                "warn",
                f"Clause column '{column}' was stored as numbers, so IDs like 3.10 cannot be "
                "distinguished from 3.1. Store the column as text and re-upload.",
            )
        )
    if not issues:
        issues.append(("ok", "Required fields are present and usable."))
    return issues


def describe_availability(profile: DatasetProfile) -> list[tuple[str, bool, str]]:
    labels = {
        "sentiment": "Sentiment",
        "emotion": "Emotion",
        "topics": "Topic discovery",
        "constructiveness": "Constructiveness",
        "arguments": "Argument mining",
        "coordination": "Coordination risk",
        "temporal": "Temporal analysis",
        "clause_mapping": "Clause mapping",
        "category_breakdown": "Category breakdown",
        "author_patterns": "Author patterns",
        "blindspots": "Blind-spot detection",
        "historical": "Historical comparison",
    }
    return [
        (labels.get(key, key), bool(value.get("available")), str(value.get("reason", "")))
        for key, value in profile.capabilities.items()
    ]


def infer_text_column(df: pd.DataFrame) -> str | None:
    return profile_dataframe(df).text_col
