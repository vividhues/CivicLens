"""Tests pid-file recording."""

from __future__ import annotations

import os

from utils import app_control


def _point_pid_file_at(tmp_path, monkeypatch):
    pid_file = tmp_path / ".civiclens.pid"
    monkeypatch.setattr(app_control, "PID_FILE", str(pid_file))
    return pid_file


def test_ensure_pid_file_records_current_process(tmp_path, monkeypatch):
    pid_file = _point_pid_file_at(tmp_path, monkeypatch)
    monkeypatch.delenv("CIVICLENS_DISABLE_PID_FILE", raising=False)

    app_control.ensure_pid_file()

    assert pid_file.read_text(encoding="utf-8") == str(os.getpid())


def test_ensure_pid_file_repairs_unreadable_content(tmp_path, monkeypatch):
    pid_file = _point_pid_file_at(tmp_path, monkeypatch)
    monkeypatch.delenv("CIVICLENS_DISABLE_PID_FILE", raising=False)
    pid_file.write_bytes(b"\xef\xbb\xbfnot-a-pid")

    app_control.ensure_pid_file()

    assert pid_file.read_text(encoding="utf-8") == str(os.getpid())


def test_ensure_pid_file_can_be_disabled(tmp_path, monkeypatch):
    pid_file = _point_pid_file_at(tmp_path, monkeypatch)
    monkeypatch.setenv("CIVICLENS_DISABLE_PID_FILE", "1")

    app_control.ensure_pid_file()

    assert not pid_file.exists()


def test_write_pid_is_silent_when_directory_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(app_control, "PID_FILE", str(tmp_path / "missing" / ".civiclens.pid"))

    app_control._write_pid()  # Must not raise


def test_clear_pid_file_removes_only_own_record(tmp_path, monkeypatch):
    pid_file = _point_pid_file_at(tmp_path, monkeypatch)

    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    app_control._clear_pid_file()
    assert not pid_file.exists()

    pid_file.write_text("123456", encoding="utf-8")
    app_control._clear_pid_file()
    assert pid_file.read_text(encoding="utf-8") == "123456"


def test_app_startup_records_the_server_pid(tmp_path, monkeypatch, project_root):
    """Wired app shell."""
    from streamlit.testing.v1 import AppTest

    pid_file = _point_pid_file_at(tmp_path, monkeypatch)
    monkeypatch.delenv("CIVICLENS_DISABLE_PID_FILE", raising=False)

    app = AppTest.from_file(str(project_root / "app.py"), default_timeout=60)
    app.run()

    assert not app.exception
    assert pid_file.read_text(encoding="utf-8") == str(os.getpid())
