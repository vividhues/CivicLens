"""Focused model-comparison view."""

from ui.pages import overview


def render() -> None:
    overview.render(focus="models")
