"""MCP server exposing the reference pipeline's results as tools (stdio transport).

    uv run python -m orion_agent.mcp_server

Each tool is a thin wrapper over `orion_agent.tools.Tools`; the logic and its tests live there.
Results are JSON text. A bad argument comes back as a tool error whose message says what is
valid, so the agent can correct the call.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from pydantic import Field

from orion_agent.tools import ReferenceData, ToolError, Tools

server = MCPServer(
    "orion-spatial",
    instructions="Spatial single-cell analysis of 3 Orion-CRC colorectal cancer slides "
                 "(CRC01-CRC03). Call dataset_info first to see what is loaded and its limits.",
)


@cache
def _tools() -> Tools:
    return Tools(ReferenceData.load())


def _call(method: str, *args) -> str:
    """Run one tool method; an anticipated argument error goes back to the agent verbatim."""
    try:
        result = getattr(_tools(), method)(*args)
    except ToolError as e:
        raise MCPToolError(str(e)) from e
    return json.dumps(result, separators=(",", ":"))


Slide = Annotated[str, Field(description="Slide ID: CRC01, CRC02 or CRC03")]
CellType = Annotated[str, Field(description="Cell type name as listed by dataset_info, e.g. "
                                            "'CD8 T cell', 'Epithelial', 'Macrophage'")]


@server.tool(structured_output=False)
def dataset_info() -> str:
    """What data are loaded: slides with cell counts and coordinate ranges (µm), cell types,
    gated markers, analysis parameters, and known limitations of the data. Call this first."""
    return _call("dataset_info")


@server.tool(structured_output=False)
def cell_type_composition(
    slide: Annotated[str, Field(description="Slide ID (CRC01, CRC02, CRC03) or 'all'")],
    x_min_um: float | None = None, x_max_um: float | None = None,
    y_min_um: float | None = None, y_max_um: float | None = None,
) -> str:
    """Number and fraction of cells of each type on a slide (fractions of all cells after QC).
    Optionally restrict to a rectangle given by all four bounds, in µm."""
    return _call("cell_type_composition", slide, x_min_um, x_max_um, y_min_um, y_max_um)


@server.tool(structured_output=False)
def distance_to_epithelium(
    slide: Slide, cell_type: CellType,
    within_um: Annotated[float, Field(description="Threshold for 'fraction_within', µm")] = 20.0,
) -> str:
    """Distance from each cell of a type to its nearest epithelial cell: n, median and
    quartiles (µm), and the fraction of those cells within `within_um` of an epithelial cell."""
    return _call("distance_to_epithelium", slide, cell_type, within_um)


@server.tool(structured_output=False)
def neighborhood_enrichment(slide: Slide, cell_type: CellType, neighbor_type: CellType) -> str:
    """Whether cells of `neighbor_type` are found within 20 µm of `cell_type` cells more or less
    often than if cell labels were randomly permuted (200 seeded permutations, precomputed).
    Returns observed and expected pair counts, log2(observed/expected), z-score and p-value."""
    return _call("neighborhood_enrichment", slide, cell_type, neighbor_type)


@server.tool(structured_output=False)
def enrichment_ranking(slide: Slide, cell_type: CellType) -> str:
    """Every neighbor type of `cell_type` on a slide, ranked by log2 enrichment ratio at 20 µm
    (most enriched first)."""
    return _call("enrichment_ranking", slide, cell_type)


@server.tool(structured_output=False)
def cellular_niches(slide: Slide) -> str:
    """Cellular niches (k-means clusters of each cell's neighborhood composition within 30 µm):
    the fraction of the slide's cells in each niche and the cell types dominating it."""
    return _call("cellular_niches", slide)


@server.tool(structured_output=False)
def marker_positivity(
    slide: Slide,
    marker: Annotated[str, Field(description="Gated marker name, e.g. 'PD-L1', 'Ki67'")],
) -> str:
    """Fraction of all cells on a slide above the gate for one marker, under the gating rule
    used and each alternative rule."""
    return _call("marker_positivity", slide, marker)


@server.tool(structured_output=False)
def gating_sensitivity(slide: Slide, cell_type: CellType) -> str:
    """How a cell type's fraction, and its distance to epithelium, change when the slide is
    re-gated with alternative automatic gating rules. Use it to judge whether a result depends
    on the gating choice."""
    return _call("gating_sensitivity", slide, cell_type)


@server.tool(structured_output=False)
def calculate(
    expression: Annotated[str, Field(description="Arithmetic, e.g. '0.0233 / 0.0333'")],
) -> str:
    """Evaluate an arithmetic expression (+ - * / ** parentheses, abs, round, min, max, log2,
    log10, sqrt). Use it for every derived number, such as a ratio or difference."""
    return _call("calculate", expression)


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
