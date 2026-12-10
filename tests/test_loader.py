from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from utils.data_loader import (
    DataLoadError,
    clean_columns,
    list_supported_extensions,
    load_dataframe,
    load_sample_frame,
    load_sample_policy,
    read_uploaded_file,
)


def test_load_csv_handles_bom_and_semicolon_delimiter():
    raw = "\ufeffcomment;region;rating\n\"Good, clear process\";Bihar;4\n\"Too slow\";Kerala;1\n".encode("utf-8")
    frame = load_dataframe(raw, "feedback.csv")

    assert list(frame.columns) == ["comment", "region", "rating"]
    assert len(frame) == 2
    assert frame.loc[0, "comment"] == "Good, clear process"


def test_load_csv_preserves_clause_ids_as_text():
    raw = b"comment,policy_clause,rating\nfirst comment,3.10,4\nsecond comment,3.1,5\n"
    frame = load_dataframe(raw, "feedback.csv")

    assert frame["policy_clause"].tolist() == ["3.10", "3.1"]
    assert frame["rating"].tolist() == [4, 5]


def test_numeric_clause_cells_are_flagged_as_lossy(tmp_path):
    path = tmp_path / "numeric_clauses.xlsx"
    pd.DataFrame({
        "comment": ["first comment", "second comment"],
        "policy_clause": [3.10, 3.1],
    }).to_excel(path, index=False)

    frame = load_dataframe(path.read_bytes(), path.name)

    assert frame.attrs["numeric_clause_columns"] == ["policy_clause"]
    from utils.profiler import profile_dataframe, validate_schema

    issues = validate_schema(frame, profile_dataframe(frame))
    assert any("stored as numbers" in message for _, message in issues)


def test_load_csv_drops_exported_index_column():
    raw = b",text,group\n0,First comment here,A\n1,Second comment here,B\n"
    frame = load_dataframe(raw, "export.csv")

    assert "Unnamed: 0" not in frame.columns
    assert list(frame.columns) == ["text", "group"]


def test_load_json_array_and_wrapped_payloads():
    array = json.dumps([{"text": "one comment", "score": 1}, {"text": "two comment", "score": 2}]).encode()
    wrapped = json.dumps({"records": [{"text": "wrapped comment"}]}).encode()
    scalar = json.dumps(["first", "second"]).encode()

    assert list(load_dataframe(array, "rows.json").columns) == ["text", "score"]
    assert load_dataframe(wrapped, "wrapped.json").loc[0, "text"] == "wrapped comment"
    assert list(load_dataframe(scalar, "strings.json").columns) == ["text"]


def test_load_json_lines():
    raw = b'{"text": "first line"}\n{"text": "second line"}\n'
    frame = load_dataframe(raw, "rows.jsonl")
    assert frame["text"].tolist() == ["first line", "second line"]


def test_load_text_file_splits_paragraphs():
    raw = (
        "This is the first sufficiently long feedback paragraph.\n\n"
        "This is the second sufficiently long feedback paragraph.\n"
    ).encode()
    frame = load_dataframe(raw, "notes.txt")
    assert list(frame.columns) == ["text"]
    assert len(frame) == 2


def test_load_markdown_as_text():
    raw = b"# Heading\n\nA long enough paragraph about a civic service problem.\n"
    frame = load_dataframe(raw, "notes.md")
    assert len(frame) == 1
    assert "civic service" in frame.loc[0, "text"]


def test_load_excel_roundtrip():
    buffer = io.BytesIO()
    pd.DataFrame({"comment": ["alpha feedback", "beta feedback"], "region": ["A", "B"]}).to_excel(
        buffer, index=False, engine="openpyxl"
    )
    frame = load_dataframe(buffer.getvalue(), "feedback.xlsx")

    assert len(frame) == 2
    assert list(frame.columns) == ["comment", "region"]


def test_empty_file_raises_user_facing_error():
    with pytest.raises(DataLoadError):
        load_dataframe(b"", "empty.csv")


def test_clean_columns_normalises_duplicates_and_cell_types():
    frame = pd.DataFrame(
        {
            " Comment\nText ": ["hello", "world"],
            "region": [["A", "B"], {"kind": "urban"}],
            "region.1": ["x", "y"],
        }
    )
    cleaned = clean_columns(frame)

    assert list(cleaned.columns) == ["Comment Text", "region", "region.1"]
    assert cleaned.loc[0, "region"] == "A, B"
    assert cleaned.loc[1, "region"] == '{"kind": "urban"}'


def test_sample_data_is_available():
    frame = load_sample_frame("civic_feedback")
    assert len(frame) >= 100
    assert "comment" in frame.columns
    assert "sentiment_label" in frame.columns
    assert load_sample_policy().strip()


def test_read_uploaded_file_uses_getvalue():
    class Uploaded:
        name = "rows.json"

        def getvalue(self) -> bytes:
            return b'[{"text": "uploaded text"}]'

    frame = read_uploaded_file(Uploaded())
    assert frame.loc[0, "text"] == "uploaded text"


def test_supported_extensions_are_lowercase():
    extensions = list_supported_extensions()
    assert ".csv" in extensions
    assert ".pdf" in extensions
    assert all(extension == extension.lower() for extension in extensions)
