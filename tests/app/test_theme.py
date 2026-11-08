"""Keep dashboard text and interactive controls readable on their declared surfaces."""
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from app import theme  # noqa: E402

CONFIG = Path(__file__).resolve().parents[2] / ".streamlit" / "config.toml"


def _luminance(color: str) -> float:
    channels = [int(color[offset:offset + 2], 16) / 255 for offset in (1, 3, 5)]
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
              for channel in channels]
    return sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


def _contrast(foreground: str, background: str) -> float:
    low, high = sorted((_luminance(foreground), _luminance(background)))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("foreground,background", [
    (theme.INK, theme.SURFACE),
    (theme.INK, theme.BACKGROUND),
    (theme.MUTED, theme.SURFACE),
    (theme.MUTED, theme.BACKGROUND),
    (theme.SURFACE, theme.TEAL),
    (theme.NAVY, theme.MINT),
    ("#cbd5e1", theme.NAVY),
    (theme.CODE_TEXT, theme.NAVY),
    ("#fde68a", "#4a3a12"),
])
def test_text_palette_meets_normal_text_contrast(foreground, background):
    assert _contrast(foreground, background) >= 4.5


@pytest.mark.parametrize("background", [theme.SURFACE, theme.BACKGROUND])
def test_widget_outline_is_visible_against_its_surfaces(background):
    assert _contrast(theme.WIDGET_LINE, background) >= 3.0


def test_native_theme_has_explicit_light_base_and_matches_html_palette():
    native = tomllib.loads(CONFIG.read_text())["theme"]
    assert native["base"] == "light"
    assert native["backgroundColor"] == theme.BACKGROUND
    assert native["secondaryBackgroundColor"] == theme.SURFACE
    assert native["textColor"] == theme.INK
    assert native["primaryColor"] == theme.TEAL
    assert native["borderColor"] == theme.WIDGET_LINE
    assert _contrast(native["dataframeHeaderTextColor"], native["dataframeHeaderBackgroundColor"]) >= 4.5
    assert _contrast(native["codeTextColor"], native["codeBackgroundColor"]) >= 4.5
    assert _contrast(native["linkColor"], native["backgroundColor"]) >= 4.5


@pytest.mark.parametrize("semantic", ["blue", "green", "yellow", "red", "gray"])
def test_native_semantic_text_is_readable_on_its_tinted_background(semantic):
    native = tomllib.loads(CONFIG.read_text())["theme"]
    assert _contrast(native[f"{semantic}TextColor"], native[f"{semantic}BackgroundColor"]) >= 4.5
