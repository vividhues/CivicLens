"""module notes"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from analysis.preprocess import split_paragraphs
from utils.profiler import is_clause_column

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = PROJECT_ROOT / "data" / "sample"

SUPPORTED_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".md",
    ".markdown",
    ".json",
    ".jsonl",
    ".ndjson",
    ".xlsx",
    ".xlsm",
    ".xls",
    ".pdf",
}


class DataLoadError(Exception):
    """Data Load Error"""


def _decode_bytes(data: bytes) -> str:
    if not data:
        raise DataLoadError("The uploaded file is empty.")
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:30])
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except Exception:
        counts = {delim: sample.count(delim) for delim in [",", ";", "\t", "|"]}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _clause_dtypes(columns) -> dict[str, type]:
    """clause dtypes"""
    return {str(column): str for column in columns if is_clause_column(str(column))}


def _stringify_clause_columns(frame: pd.DataFrame) -> pd.DataFrame:
    numeric: list[str] = []
    for column in frame.columns:
        if is_clause_column(str(column)):
            if pd.api.types.is_numeric_dtype(frame[column]):
                numeric.append(str(column))
            frame[column] = frame[column].map(
                lambda value: value if pd.isna(value) else str(value).strip()
            )
    if numeric:
        # Numeric cells have
        frame.attrs["numeric_clause_columns"] = numeric
    return frame


def _read_csv_bytes(data: bytes, filename: str = "") -> pd.DataFrame:
    text = _decode_bytes(data)
    delimiter = "\t" if filename.lower().endswith(".tsv") else _detect_delimiter(text)
    header = None
    try:
        header = pd.read_csv(io.StringIO(text), sep=delimiter, nrows=0)
        clause_dtypes = _clause_dtypes(header.columns)
    except Exception:
        clause_dtypes = {}
    if header is not None and len(header.columns) == 1:
        lines = [line for line in text.splitlines() if line.strip()]
        if lines:
            name = str(header.columns[0]).strip() or "text"
            frame = pd.DataFrame({name: [line.strip() for line in lines[1:]]})
            frame.attrs["skipped_rows"] = 0
            return frame

    attempts = [
        {"sep": delimiter},
        {"sep": delimiter, "engine": "python"},
        {"sep": None, "engine": "python"},
    ]
    last_error: Exception | None = None
    for kwargs in attempts:
        skipped = {"count": 0}

        def _count_bad(_line: str) -> None:
            skipped["count"] += 1
            return None

        try:
            df = pd.read_csv(
                io.StringIO(text),
                on_bad_lines=_count_bad,
                skip_blank_lines=True,
                dtype=clause_dtypes or None,
                **kwargs,
            )
            if df.shape[1] >= 1 and len(df) > 0:
                df.attrs["skipped_rows"] = int(skipped["count"])
                return df
        except Exception as exc:  # pragma: no cover
            last_error = exc
    raise DataLoadError(f"Could not parse the CSV file. {last_error or ''}".strip())


def _read_excel_bytes(data: bytes, legacy: bool = False) -> pd.DataFrame:
    engine = "xlrd" if legacy else "openpyxl"
    try:
        workbook = pd.ExcelFile(io.BytesIO(data), engine=engine)
    except ImportError as exc:
        package = "xlrd" if legacy else "openpyxl"
        raise DataLoadError(f"Reading this Excel file needs {package}. Run: pip install {package}") from exc
    except Exception as exc:
        raise DataLoadError(f"Could not open the Excel workbook: {exc}") from exc

    best: pd.DataFrame | None = None
    best_score = -1
    best_sheet = ""
    for sheet in workbook.sheet_names:
        try:
            candidate = workbook.parse(sheet)
        except Exception:
            continue
        if len(candidate) == 0:
            continue
        score = len(candidate) * max(1, candidate.shape[1])
        if score > best_score:
            best, best_score, best_sheet = candidate, score, sheet
    if best is None:
        raise DataLoadError("The workbook does not contain a readable sheet with rows.")
    best.attrs["source_sheet"] = best_sheet
    return best


def _coerce_json_payload(payload: Any) -> pd.DataFrame:
    if isinstance(payload, list):
        if not payload:
            raise DataLoadError("The JSON array is empty.")
        if all(isinstance(item, dict) for item in payload):
            return pd.json_normalize(payload)
        if all(isinstance(item, (str, int, float)) for item in payload):
            return pd.DataFrame({"text": [str(item) for item in payload]})
        try:
            return pd.DataFrame(payload)
        except Exception as exc:
            raise DataLoadError(f"Unsupported JSON array structure: {exc}") from exc

    if isinstance(payload, dict):
        for key in ("records", "data", "results", "comments", "feedback", "items", "rows", "responses"):
            value = payload.get(key)
            if isinstance(value, list) and value:
                return _coerce_json_payload(value)
        # Dict records keyed
        if payload and all(isinstance(value, dict) for value in payload.values()):
            frame = pd.DataFrame.from_dict(payload, orient="index")
            frame.insert(0, "record_id", list(payload.keys()))
            return frame
        return pd.json_normalize([payload])

    if isinstance(payload, (str, int, float)):
        return pd.DataFrame({"text": [str(payload)]})
    raise DataLoadError("Unsupported JSON structure.")


def _read_json_bytes(data: bytes) -> pd.DataFrame:
    text = _decode_bytes(data).strip()
    if not text:
        raise DataLoadError("The JSON file is empty.")
    try:
        payload = json.loads(text)
        return _coerce_json_payload(payload)
    except json.JSONDecodeError:
        # Try JSON Lines
        rows: list[Any] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise DataLoadError(f"Invalid JSON near: {line[:80]}…") from exc
        if not rows:
            raise DataLoadError("The JSON file does not contain any records.")
        return _coerce_json_payload(rows)


def _read_text_bytes(data: bytes) -> pd.DataFrame:
    text = _decode_bytes(data)
    if not text.strip():
        raise DataLoadError("The text file is empty.")
    parts = split_paragraphs(text, min_chars=20)
    if not parts:
        raise DataLoadError("No readable text was found in the file.")
    return pd.DataFrame({"text": parts})


def _read_pdf_bytes(data: bytes) -> pd.DataFrame:
    pages: list[dict[str, Any]] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except Exception:
                page_text = ""
            for paragraph in split_paragraphs(page_text, min_chars=25):
                pages.append({"text": paragraph, "page": page_number})
    except ImportError:
        try:
            import fitz  # type: ignore

            document = fitz.open(stream=data, filetype="pdf")
            for page_number, page in enumerate(document, start=1):
                for paragraph in split_paragraphs(page.get_text(), min_chars=25):
                    pages.append({"text": paragraph, "page": page_number})
        except ImportError as exc:
            raise DataLoadError("Reading PDFs needs pypdf. Run: pip install pypdf") from exc
    except Exception as exc:
        raise DataLoadError(f"Could not read the PDF: {exc}") from exc

    if not pages:
        raise DataLoadError("No selectable text was found in the PDF (it may be a scanned image).")
    return pd.DataFrame(pages)


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names"""
    frame = df.copy()
    # Drop pandas index
    for col in list(frame.columns):
        name = str(col).strip().lower()
        if name in {"unnamed: 0", "index", "unnamed: 0.1"}:
            series = frame[col]
            if series.isna().all() or (series.astype(str).str.fullmatch(r"\d+").mean() > 0.95):
                frame = frame.drop(columns=[col])

    seen: dict[str, int] = {}
    new_columns: list[str] = []
    for idx, col in enumerate(frame.columns):
        name = str(col).replace("\n", " ").strip()
        name = re.sub(r"\s+", " ", name)
        if not name or name.lower().startswith("unnamed"):
            name = f"column_{idx + 1}"
        base = name
        if name in seen:
            seen[name] += 1
            name = f"{base} ({seen[name]})"
        else:
            seen[name] = 0
        new_columns.append(name)
    frame.columns = new_columns

    for col in frame.select_dtypes(include=["object"]).columns:
        frame[col] = frame[col].map(
            lambda value: ", ".join(map(str, value))
            if isinstance(value, (list, tuple))
            else (json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value)
        )
    return frame


def load_dataframe(file_bytes: bytes, filename: str = "") -> pd.DataFrame:
    """Load supported upload"""
    if not file_bytes:
        raise DataLoadError("No file data received.")
    suffix = Path(filename or "").suffix.lower()
    if suffix in {".csv", ".tsv"}:
        frame = _read_csv_bytes(file_bytes, filename)
    elif suffix in {".xlsx", ".xlsm", ".xls"}:
        frame = _read_excel_bytes(file_bytes, legacy=suffix == ".xls")
    elif suffix in {".json", ".jsonl", ".ndjson"}:
        frame = _read_json_bytes(file_bytes)
    elif suffix == ".pdf":
        frame = _read_pdf_bytes(file_bytes)
    elif suffix in {".txt", ".md", ".markdown"}:
        frame = _read_text_bytes(file_bytes)
    else:
        # Best effort JSON
        try:
            frame = _read_json_bytes(file_bytes)
        except Exception:
            try:
                frame = _read_csv_bytes(file_bytes, filename)
            except Exception:
                frame = _read_text_bytes(file_bytes)

    if frame is None or len(frame) == 0:
        raise DataLoadError("The file contains no rows.")
    skipped_rows = int(frame.attrs.get("skipped_rows", 0) or 0)
    frame = _stringify_clause_columns(clean_columns(frame))
    frame.attrs["source_file"] = filename
    frame.attrs["skipped_rows"] = skipped_rows
    return frame


def load_sample_frame(name: str = "civic_feedback") -> pd.DataFrame:
    """Load bundled demo"""
    filenames = {
        "civic_feedback": "civic_feedback.csv",
        "historical_feedback": "historical_feedback.csv",
        "constructiveness_seed": "constructiveness_seed.csv",
    }
    if name not in filenames:
        raise DataLoadError(f"Unknown sample dataset: {name}")
    path = SAMPLE_DIR / filenames[name]
    if not path.exists():
        raise DataLoadError(f"Sample file missing: {path}")
    header = pd.read_csv(path, nrows=0)
    frame = pd.read_csv(path, dtype=_clause_dtypes(header.columns) or None)
    frame = _stringify_clause_columns(clean_columns(frame))
    frame.attrs["source_file"] = filenames[name]
    return frame


def load_sample_policy() -> str:
    path = SAMPLE_DIR / "civic_policy.txt"
    if not path.exists():
        raise DataLoadError(f"Sample policy missing: {path}")
    return path.read_text(encoding="utf-8")


def list_supported_extensions() -> list[str]:
    return sorted(SUPPORTED_EXTENSIONS)


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read Streamlit UploadedFile"""
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    return load_dataframe(data, getattr(uploaded_file, "name", ""))
