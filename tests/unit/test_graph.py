"""Graph source: ring/grid layouts, edges, arrowheads and schema validation."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from vicp.core.graph import render_graph
from vicp.core.schemas import GraphSource


def _ink(img: object) -> int:
    return int(np.asarray(img)[..., 3].astype(int).sum())


def test_render_graph_ring_with_edges_and_self_loop() -> None:
    spec = GraphSource(nodes=["a", "b", "c"], edges=[("a", "b"), ("b", "c"), ("a", "a")])
    img = render_graph(spec, 320, 180)
    assert img.size == (320, 180) and img.mode == "RGBA"
    # A self-loop is drawn (it used to be silently dropped).
    plain = GraphSource(nodes=["a", "b", "c"], edges=[("a", "b"), ("b", "c")])
    assert _ink(img) > _ink(render_graph(plain, 320, 180))
    directed = GraphSource(nodes=["a"], edges=[("a", "a")], directed=True)
    undirected = GraphSource(nodes=["a"], edges=[("a", "a")])
    assert _ink(render_graph(directed, 200, 100)) > _ink(render_graph(undirected, 200, 100))


def test_render_graph_grid_directed_differs_from_ring() -> None:
    nodes, edges = ["a", "b", "c", "d"], [("a", "d")]
    grid = np.asarray(render_graph(GraphSource(nodes=nodes, edges=edges, directed=True, layout="grid"), 320, 180))
    ring = np.asarray(render_graph(GraphSource(nodes=nodes, edges=edges, directed=True), 320, 180))
    assert grid[..., 3].any() and grid.tobytes() != ring.tobytes()
    # A directed edge adds the arrowhead.
    plain = render_graph(GraphSource(nodes=["a", "b"], edges=[("a", "b")]), 200, 100)
    arrow = render_graph(GraphSource(nodes=["a", "b"], edges=[("a", "b")], directed=True), 200, 100)
    assert _ink(arrow) > _ink(plain)


def test_render_graph_single_node_grid() -> None:
    # One node exercises the single-column/single-row layout branches.
    assert _ink(render_graph(GraphSource(nodes=["only"], layout="grid"), 200, 100)) > 0


def test_dense_grid_keeps_edges_visible() -> None:
    nodes = [f"n{index}" for index in range(64)]
    with_edge = GraphSource(nodes=nodes, edges=[("n0", "n8")], layout="grid")
    without = GraphSource(nodes=nodes, layout="grid")
    # Nodes shrink to the cell spacing instead of swallowing the short edge.
    assert _ink(render_graph(with_edge, 320, 180)) > _ink(render_graph(without, 320, 180))


def test_label_color_contrasts_with_the_node() -> None:
    from vicp.core.graph import label_color

    assert label_color((255, 255, 255, 255)) == (20, 20, 28, 255)  # dark text on a light node
    assert label_color((0, 0, 0, 255)) == (245, 245, 250, 255)  # light text on a dark node


def test_fit_label_truncates_to_the_node() -> None:
    from vicp.core.graph import fit_label
    from vicp.core.media.text import find_font, load_font

    font = load_font(find_font("node"), 20)
    assert fit_label("ab", font, 200) == "ab"  # fits: unchanged
    long = fit_label("a-very-long-node-name", font, 40)
    assert long.endswith("\u2026") and font.getlength(long) <= 40
    assert fit_label("abc", font, 1) == ""  # not even the ellipsis fits
    # A long label in a tiny node renders (the node does) instead of overflowing.
    tiny = GraphSource(nodes=["a-very-long-node-name"], node_size=0.01)
    assert _ink(render_graph(tiny, 100, 60)) > 0


def test_ring_layout_is_symmetric() -> None:
    from vicp.core.graph import _positions

    positions, spacing = _positions(GraphSource(nodes=["a", "b"], width=1.0, height=1.0), 200, 100)
    (ax, ay), (bx, by) = positions["a"], positions["b"]
    assert ax == pytest.approx(100.0) and bx == pytest.approx(100.0)
    assert ay + by == pytest.approx(100.0)  # symmetric about the centre
    assert spacing == pytest.approx(by - ay)  # chord between neighbours


def test_graph_source_validates() -> None:
    with pytest.raises(ValidationError, match="unique"):
        GraphSource(nodes=["a", "a"])
    with pytest.raises(ValidationError, match="unknown nodes"):
        GraphSource(nodes=["a"], edges=[("a", "b")])
    with pytest.raises(ValidationError):
        GraphSource(nodes=[])
