from PIL import Image

from src.reporting import grid, markdown_table


def test_markdown_table():
    t = markdown_table(["a", "b"], [[1, 0.5], ["x", "y"]])
    assert t.splitlines() == ["| a | b |", "|---|---|", "| 1 | 0.500 |", "| x | y |"]


def test_grid_size_with_crop():
    imgs = [Image.new("RGB", (96, 96)), Image.new("RGB", (384, 384))]
    g = grid([imgs], ["lr", "sr"], cell=100, crop=(0, 0, 384, 192))
    assert g.size == (200, 30 + 50)
