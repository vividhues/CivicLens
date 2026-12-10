"""Shared fixtures CivicLens."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session", autouse=True)
def _isolate_pid_file():
    """Stop AppTest runs."""
    os.environ["CIVICLENS_DISABLE_PID_FILE"] = "1"
    yield
    os.environ.pop("CIVICLENS_DISABLE_PID_FILE", None)

from analysis.pipeline import run_pipeline  # noqa: E402
from utils.data_loader import load_sample_frame, load_sample_policy  # noqa: E402
from utils.profiler import profile_dataframe  # noqa: E402


@pytest.fixture(scope="session")
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_df() -> pd.DataFrame:
    return load_sample_frame("civic_feedback")


@pytest.fixture(scope="session")
def policy_text() -> str:
    return load_sample_policy()


@pytest.fixture(scope="session")
def toy_df(sample_df: pd.DataFrame) -> pd.DataFrame:
    """Small complete dataset."""
    return sample_df.head(40).reset_index(drop=True)


@pytest.fixture(scope="session")
def toy_profile(toy_df: pd.DataFrame, policy_text: str):
    return profile_dataframe(toy_df, source_name="toy.csv", policy_text=policy_text)


@pytest.fixture(scope="session")
def toy_results(toy_df: pd.DataFrame, toy_profile, policy_text: str) -> dict:
    """One real pipeline."""
    return run_pipeline(
        toy_df,
        toy_profile.text_col or "comment",
        toy_profile,
        policy_text=policy_text,
        config={
            "n_topics": 6,
            "max_rows": 100,
            "max_argument_comments": 40,
            "coordination_threshold": 0.88,
            "clause_min_similarity": 0.18,
        },
    )
