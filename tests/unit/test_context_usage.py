from src.schemas.engineering import ContextSettings
from src.ui.visualizations.context_window import short
from src.ui.visualizations.system_map import map_data


def test_short_numbers():
    assert [short(n) for n in (114, 1_250, 16_000)] == ["114", "1.2K", "16K"]


def test_an_empty_window_is_all_free_space():
    data = map_data([], 8_000)
    free = next(box for box in data["boxes"] if box["id"] == "window_free")
    assert free["note"] == "8K · 100%"
    assert data["usage"]["text"] == "0% used · 0 / 8K"
    assert data["usage"]["parts"] == []
    assert map_data([])["usage"]["text"].endswith(f"/ {short(ContextSettings().working_limit)}")
