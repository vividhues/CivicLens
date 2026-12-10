"""Focused Emotion view."""

from ui.pages import overview


def render() -> None:
    overview.render(focus="emotion")
