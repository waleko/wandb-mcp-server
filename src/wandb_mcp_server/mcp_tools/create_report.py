#!/usr/bin/env python
"""
SAFE VERSION - W&B Report creation with markdown and panel support.
This version eliminates the singleton contamination vulnerability.
Supports both markdown content and embedded visualization panels.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import re

import wandb_workspaces.reports.v2 as wr
import wandb_workspaces.reports.v2.interface as wr_interface
from dotenv import load_dotenv

import wandb
from wandb_mcp_server.utils import get_rich_logger
from wandb_mcp_server.config import WANDB_BASE_URL
from wandb_mcp_server.mcp_tools.tools_utils import log_tool_call

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).parent.parent.parent / ".env")

# Configure logging
logger = get_rich_logger(__name__)


# Patch wandb_workspaces._get_api once at module import to read from contextvar
# This is SAFE for concurrent requests - each request has its own contextvar value
def _get_api_from_context():
    """Patched _get_api that reads API key from request context."""
    from wandb_mcp_server.api_client import WandBApiManager
    api_key = WandBApiManager.get_api_key()

    if not api_key:
        raise Exception("No W&B API key available in context")

    try:
        # Uses explicit api_key from contextvar, not singleton
        # and points to the configured base URL
        return wandb.Api(api_key=api_key, overrides={"base_url": WANDB_BASE_URL})
    except wandb.errors.UsageError as e:
        raise Exception("Not logged in to W&B, check API key") from e


# Patch once at import - concurrent-safe because it reads from contextvar
wr_interface._get_api = _get_api_from_context


CREATE_WANDB_REPORT_TOOL_DESCRIPTION = """Create a W&B Report with markdown content and optional metric visualization panels.

Only call this tool if the user explicitly asks to create a report or save to wandb/weights & biases.
Always provide the returned report link to the user.

<content_guide>
The markdown_report_text parameter supports standard markdown AND embedded panel blocks for metric visualizations.

MARKDOWN SYNTAX:
- # H1, ## H2, ### H3 for headers
- [TOC] on its own line for auto-generated table of contents
- **bold**, *italic*, `code`, [links](url)
- Bullet lists (- or *), numbered lists (1. 2. 3.)
- ```language ... ``` for code blocks
- Standard paragraphs separated by blank lines

PANEL SYNTAX - embed metric visualizations anywhere in markdown:
{{panel:
  {
    "plots": [
      {"type": "PLOT_TYPE", ...plot params...}
    ],
    ...run selection options...
  }
}}

Each {{panel: ...}} block becomes a panel grid. Multiple plots in one block are auto-arranged side by side.

PLOT TYPES:

1. line_plot - Time series line chart (most common)
   Required: y (list of metric names)
   Optional: title, x (default "Step"), smoothing (0-1), x_title, y_title, log_x, log_y, groupby, groupby_aggfunc (mean/min/max/median), max_runs_to_show (int), font_size (small/medium/large/auto), legend_position (north/south/east/west), metric_regex (pattern to match y metrics)

2. bar_plot - Bar chart comparing runs on summary metrics
   Required: metrics (list of metric names)
   Optional: title, orientation ("h" or "v", default "h"), groupby, groupby_aggfunc, max_runs_to_show, max_bars_to_show, font_size

3. scatter_plot - Scatter plot of summary metrics across runs
   Required: x (metric name), y (metric name)
   Optional: title, z (3rd metric for 3D), regression (bool), log_x, log_y, font_size

4. scalar_chart - Single metric scalar display
   Required: metric (metric name)
   Optional: title, groupby_aggfunc, font_size

5. parallel_coordinates - Parallel coordinates for hyperparameter exploration
   Required: columns (list of {"metric": "name"} or just "metric_name" strings)
   Optional: title, columns can also have: display_name, log (bool), inverted (bool)

6. parameter_importance - Feature importance relative to a target metric
   Required: with_respect_to (target metric name)

7. code_comparer - Compare code between runs
   Optional: diff ("split" or "unified")

8. run_comparer - Compare run configs/summaries
   Optional: diff_only ("split" or true)

9. media_browser - Browse logged media (images, audio, etc.)
   Required: media_keys (list of media key names)
   Optional: title, num_columns (int), mode ("gallery" or "grid")

10. markdown - Markdown text panel inside a panel grid
    Required: markdown (text content)

RUN SELECTION OPTIONS (all optional, placed at the top level of the panel JSON):
- "runs": ["run_id_1", "run_id_2"] - Select specific runs by their W&B run ID. This is the recommended way to limit which runs appear. Get run IDs from the query_wandb_tool.
- "query": "search string" - Filter runs by name substring match. Good for selecting runs whose display names contain a keyword.
- "entity": "entity-name" - Override entity (defaults to the report's entity)
- "project": "project-name" - Override project (defaults to the report's project)
- "groupby": ["config.key"] or "config.key" - Group runs by a config/metric key
</content_guide>

Args:
    entity_name: str, The W&B entity (team or username) - required
    project_name: str, The W&B project name - required
    title: str, Title of the W&B Report - required
    description: str, Optional brief description of the report
    markdown_report_text: str, Markdown content with optional embedded {{panel: ...}} blocks

Returns:
    The URL to the created report

EXAMPLE - Report with panels showing specific runs:
```
# Training Analysis

[TOC]

## Overview
Analysis of our latest training runs.

## Loss Curves

{{panel:
  {
    "runs": ["abc123", "def456"],
    "plots": [
      {"type": "line_plot", "title": "Training Loss", "y": ["train/loss", "val/loss"], "smoothing": 0.6},
      {"type": "line_plot", "title": "Learning Rate", "y": ["lr"], "log_y": true}
    ]
  }
}}

## Summary Metrics

{{panel:
  {
    "plots": [
      {"type": "bar_plot", "title": "Final Accuracy", "metrics": ["val/accuracy"]},
      {"type": "scatter_plot", "title": "Loss vs Accuracy", "x": "val/loss", "y": "val/accuracy", "regression": true}
    ]
  }
}}

## Conclusions
Summary of findings.
```

EXAMPLE - Report with all runs (no filtering):
```
# Experiment Overview

{{panel:
  {
    "plots": [
      {"type": "line_plot", "title": "All Runs - Loss", "y": ["loss"], "smoothing": 0.5}
    ]
  }
}}
```

EXAMPLE - Report filtering runs by name search:
```
# Baseline Comparison

{{panel:
  {
    "query": "baseline",
    "plots": [
      {"type": "line_plot", "title": "Baseline Runs", "y": ["eval/loss"]}
    ]
  }
}}
```
"""


def create_report(
    entity_name: str,
    project_name: str,
    title: str,
    description: Optional[str] = None,
    markdown_report_text: Optional[str] = None,
    plots_html: Optional[Union[Dict[str, str], str]] = None,
) -> Dict[str, str]:
    """
    SAFE VERSION - Create W&B Report with markdown and panel content.

    Security improvements:
    - No singleton contamination (no wandb.login)
    - No wandb.init() that could use contaminated state
    - Reads API key from contextvar (concurrent-safe)
    - Ignores plots_html parameter (for backwards compatibility)

    Thread Safety:
    - Uses patched _get_api (set at module import) that reads from contextvar
    - Each request has its own contextvar value - no cross-contamination
    - Safe for async/concurrent report creation
    """

    # Note if plots_html was provided (for backwards compatibility)
    if plots_html:
        logger.info("Note: plots_html parameter provided but ignored in safe markdown-only mode")

    # Get the current API key from context
    from wandb_mcp_server.api_client import WandBApiManager
    api_key = WandBApiManager.get_api_key()

    if not api_key:
        logger.warning("No API key available for W&B")
        raise Exception("No W&B API key available")

    # Obtain viewer once and log tool call after API context is established
    try:
        api = WandBApiManager.get_api()
        log_tool_call(
            "create_report",
            api.viewer,
            {
                "entity_name": entity_name,
                "project_name": project_name,
                "title": title,
                "description": description,
            },
        )
    except Exception:
        pass

    try:
        # Create the report using wandb_workspaces
        # The patched _get_api will automatically read API key from contextvar
        # This is SAFE for concurrent requests - no shared state
        report = wr.Report(
            entity=entity_name,
            project=project_name,
            title=title,
            description=description or "",
            width="fluid",
        )

        # Parse markdown (with embedded panels) to blocks
        blocks, selections_map = parse_markdown_to_blocks(
            markdown_report_text or "",
            default_entity=entity_name,
            default_project=project_name,
        )

        report.blocks = blocks

        logger.info(f"Creating report without wandb.init/login")

        # Save the report (with run selections patched if needed)
        # Uses patched _get_api which reads from contextvar (concurrent-safe)
        if selections_map:
            _apply_run_selections(report, selections_map)
        else:
            report.save()

        logger.info(f"Created report: {title}")

        return {
            "url": report.url
        }

    except Exception as e:
        logger.error(f"Error creating report: {e}")
        raise Exception(f"Error creating report: {e}")


# ---------------------------------------------------------------------------
# Panel parsing helpers
# ---------------------------------------------------------------------------

# Regex to find {{panel: ... }} blocks. Uses a brace-counting approach via
# the _extract_panel_blocks function below for robustness with nested JSON.
_PANEL_START_RE = re.compile(r"\{\{panel\s*:", re.IGNORECASE)


def _extract_panel_blocks(text: str):
    """Split *text* into an ordered list of (kind, content) tuples.

    Each tuple is either:
        ("text", <markdown string>)
        ("panel", <json string>)

    The JSON string is the raw content between ``{{panel:`` and the matching
    ``}}``.  Brace nesting inside the JSON body is tracked so that inner ``}}``
    sequences (e.g. from nested objects) do not prematurely close the block.
    """
    segments = []
    pos = 0

    for m in _PANEL_START_RE.finditer(text):
        start = m.start()
        # Flush preceding markdown
        if start > pos:
            segments.append(("text", text[pos:start]))

        # Find the matching closing }} by tracking brace depth.
        # We start *after* the ``{{panel:`` prefix.  The two opening braces of
        # ``{{`` have already been consumed – they are *delimiters*, not JSON
        # braces, so we start depth at 0.
        body_start = m.end()
        depth = 0
        i = body_start
        found_end = False
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    # We expect the closing delimiter to be ``}}``
                    if i + 1 < len(text) and text[i + 1] == "}":
                        segments.append(("panel", text[body_start:i].strip()))
                        pos = i + 2  # skip past ``}}``
                        found_end = True
                        break
                    # Single } at depth 0 – not our delimiter; ignore.
                else:
                    depth -= 1
            i += 1

        if not found_end:
            # Malformed – treat the rest as plain text
            segments.append(("text", text[pos:]))
            pos = len(text)
            break

    # Trailing text after the last panel block
    if pos < len(text):
        segments.append(("text", text[pos:]))

    return segments


def _build_runset(
    panel_cfg: Dict[str, Any],
    default_entity: str,
    default_project: str,
) -> tuple:
    """Build a ``wr.Runset`` and optional selected run IDs from the panel config.

    Returns:
        (runset, selected_run_ids) where selected_run_ids is a list of run ID
        strings to pin via selections, or None if no explicit run selection.
    """
    entity = panel_cfg.get("entity", default_entity)
    project = panel_cfg.get("project", default_project)
    name = panel_cfg.get("title", "Run set")

    # Run IDs for selection (uses wandb's selections.tree mechanism)
    selected_run_ids: Optional[List[str]] = panel_cfg.get("runs")

    # Build filter expression parts (for non-ID-based filtering)
    filter_parts: List[str] = []

    # Filter by display names
    run_names = panel_cfg.get("run_names")
    if run_names:
        filter_parts.append(f"DisplayName in {json.dumps(run_names)}")

    # User-supplied free-form filter expression
    run_filters = panel_cfg.get("run_filters")
    if run_filters:
        filter_parts.append(run_filters)

    filters_str = " and ".join(filter_parts) if filter_parts else ""

    kwargs: Dict[str, Any] = dict(
        entity=entity,
        project=project,
        name=name,
    )
    if filters_str:
        kwargs["filters"] = filters_str

    # Search query string (simpler than filters, good for name matching)
    query = panel_cfg.get("query")
    if query:
        kwargs["query"] = query

    groupby = panel_cfg.get("groupby")
    if groupby:
        kwargs["groupby"] = groupby if isinstance(groupby, list) else [groupby]

    return wr.Runset(**kwargs), selected_run_ids


def _auto_layout(n_panels: int) -> List[wr.Layout]:
    """Return a list of ``wr.Layout`` for *n_panels*, filling a 24-col grid."""
    if n_panels == 0:
        return []
    if n_panels == 1:
        return [wr.Layout(x=0, y=0, w=24, h=8)]
    if n_panels == 2:
        return [
            wr.Layout(x=0, y=0, w=12, h=8),
            wr.Layout(x=12, y=0, w=12, h=8),
        ]
    if n_panels == 3:
        return [
            wr.Layout(x=0, y=0, w=8, h=8),
            wr.Layout(x=8, y=0, w=8, h=8),
            wr.Layout(x=16, y=0, w=8, h=8),
        ]
    # 4+ panels: 2 per row, 12-wide each
    layouts = []
    for idx in range(n_panels):
        col = idx % 2
        row = idx // 2
        layouts.append(wr.Layout(x=col * 12, y=row * 8, w=12, h=8))
    return layouts


def _build_panel(plot_cfg: Dict[str, Any], layout: wr.Layout):
    """Convert a single plot config dict into a ``wr`` panel object."""
    plot_type = plot_cfg.get("type", "line_plot")
    title = plot_cfg.get("title")

    if plot_type == "line_plot":
        y = plot_cfg.get("y") or plot_cfg.get("metrics") or []
        if isinstance(y, str):
            y = [y]
        kwargs: Dict[str, Any] = dict(y=y, layout=layout)
        if title:
            kwargs["title"] = title
        if "x" in plot_cfg:
            kwargs["x"] = plot_cfg["x"]
        if "smoothing" in plot_cfg:
            kwargs["smoothing_factor"] = plot_cfg["smoothing"]
        if "x_title" in plot_cfg:
            kwargs["title_x"] = plot_cfg["x_title"]
        if "y_title" in plot_cfg:
            kwargs["title_y"] = plot_cfg["y_title"]
        if "log_x" in plot_cfg:
            kwargs["log_x"] = plot_cfg["log_x"]
        if "log_y" in plot_cfg:
            kwargs["log_y"] = plot_cfg["log_y"]
        if "range_x" in plot_cfg:
            kwargs["range_x"] = tuple(plot_cfg["range_x"])
        if "range_y" in plot_cfg:
            kwargs["range_y"] = tuple(plot_cfg["range_y"])
        if "groupby" in plot_cfg:
            kwargs["groupby"] = plot_cfg["groupby"]
        if "groupby_aggfunc" in plot_cfg:
            kwargs["groupby_aggfunc"] = plot_cfg["groupby_aggfunc"]
        if "max_runs_to_show" in plot_cfg:
            kwargs["max_runs_to_show"] = plot_cfg["max_runs_to_show"]
        if "font_size" in plot_cfg:
            kwargs["font_size"] = plot_cfg["font_size"]
        if "legend_position" in plot_cfg:
            kwargs["legend_position"] = plot_cfg["legend_position"]
        if "smoothing_type" in plot_cfg:
            kwargs["smoothing_type"] = plot_cfg["smoothing_type"]
        if "metric_regex" in plot_cfg:
            kwargs["metric_regex"] = plot_cfg["metric_regex"]
        return wr.LinePlot(**kwargs)

    if plot_type == "bar_plot":
        metrics = plot_cfg.get("metrics") or plot_cfg.get("y") or []
        if isinstance(metrics, str):
            metrics = [metrics]
        kwargs = dict(metrics=metrics, layout=layout)
        if title:
            kwargs["title"] = title
        if "orientation" in plot_cfg:
            kwargs["orientation"] = plot_cfg["orientation"]
        if "groupby" in plot_cfg:
            kwargs["groupby"] = plot_cfg["groupby"]
        if "groupby_aggfunc" in plot_cfg:
            kwargs["groupby_aggfunc"] = plot_cfg["groupby_aggfunc"]
        if "max_runs_to_show" in plot_cfg:
            kwargs["max_runs_to_show"] = plot_cfg["max_runs_to_show"]
        if "max_bars_to_show" in plot_cfg:
            kwargs["max_bars_to_show"] = plot_cfg["max_bars_to_show"]
        if "font_size" in plot_cfg:
            kwargs["font_size"] = plot_cfg["font_size"]
        if "title_x" in plot_cfg:
            kwargs["title_x"] = plot_cfg["title_x"]
        if "title_y" in plot_cfg:
            kwargs["title_y"] = plot_cfg["title_y"]
        return wr.BarPlot(**kwargs)

    if plot_type == "scatter_plot":
        kwargs = dict(layout=layout)
        if title:
            kwargs["title"] = title
        if "x" in plot_cfg:
            kwargs["x"] = plot_cfg["x"]
        if "y" in plot_cfg:
            y_val = plot_cfg["y"]
            # scatter_plot y is a single metric, not a list
            kwargs["y"] = y_val[0] if isinstance(y_val, list) else y_val
        if "z" in plot_cfg:
            kwargs["z"] = plot_cfg["z"]
        if "regression" in plot_cfg:
            kwargs["regression"] = plot_cfg["regression"]
        if "log_x" in plot_cfg:
            kwargs["log_x"] = plot_cfg["log_x"]
        if "log_y" in plot_cfg:
            kwargs["log_y"] = plot_cfg["log_y"]
        if "font_size" in plot_cfg:
            kwargs["font_size"] = plot_cfg["font_size"]
        return wr.ScatterPlot(**kwargs)

    if plot_type == "scalar_chart":
        metric = plot_cfg.get("metric", "")
        kwargs = dict(metric=metric, layout=layout)
        if title:
            kwargs["title"] = title
        if "groupby_aggfunc" in plot_cfg:
            kwargs["groupby_aggfunc"] = plot_cfg["groupby_aggfunc"]
        if "font_size" in plot_cfg:
            kwargs["font_size"] = plot_cfg["font_size"]
        return wr.ScalarChart(**kwargs)

    if plot_type == "parallel_coordinates":
        columns_cfg = plot_cfg.get("columns", [])
        columns = []
        for col in columns_cfg:
            if isinstance(col, str):
                columns.append(wr.ParallelCoordinatesPlotColumn(metric=col))
            elif isinstance(col, dict):
                metric = col.get("metric", "")
                col_kwargs: Dict[str, Any] = dict(metric=metric)
                if "display_name" in col:
                    col_kwargs["display_name"] = col["display_name"]
                if "log" in col:
                    col_kwargs["log"] = col["log"]
                if "inverted" in col:
                    col_kwargs["inverted"] = col["inverted"]
                columns.append(wr.ParallelCoordinatesPlotColumn(**col_kwargs))
        kwargs = dict(columns=columns, layout=layout)
        if title:
            kwargs["title"] = title
        if "font_size" in plot_cfg:
            kwargs["font_size"] = plot_cfg["font_size"]
        return wr.ParallelCoordinatesPlot(**kwargs)

    if plot_type == "parameter_importance":
        wrt = plot_cfg.get("with_respect_to", "")
        return wr.ParameterImportancePlot(with_respect_to=wrt, layout=layout)

    if plot_type == "code_comparer":
        diff = plot_cfg.get("diff", "split")
        return wr.CodeComparer(diff=diff, layout=layout)

    if plot_type == "run_comparer":
        diff_only = plot_cfg.get("diff_only")
        kwargs = dict(layout=layout)
        if diff_only is not None:
            kwargs["diff_only"] = diff_only
        return wr.RunComparer(**kwargs)

    if plot_type == "media_browser":
        media_keys = plot_cfg.get("media_keys", [])
        kwargs = dict(media_keys=media_keys, layout=layout)
        if title:
            kwargs["title"] = title
        if "num_columns" in plot_cfg:
            kwargs["num_columns"] = plot_cfg["num_columns"]
        if "mode" in plot_cfg:
            kwargs["mode"] = plot_cfg["mode"]
        return wr.MediaBrowser(**kwargs)

    if plot_type == "markdown":
        md = plot_cfg.get("markdown", "")
        return wr.MarkdownPanel(markdown=md, layout=layout)

    # Fallback: treat unknown type as a markdown panel with a warning
    logger.warning(f"Unknown panel type '{plot_type}', falling back to MarkdownPanel")
    return wr.MarkdownPanel(
        markdown=f"*Unknown panel type: {plot_type}*",
        layout=layout,
    )


def _build_panel_grid(
    panel_json: str,
    default_entity: str,
    default_project: str,
) -> tuple:
    """Parse panel JSON string and return ``(wr.PanelGrid, selected_run_ids)``.

    ``selected_run_ids`` is a list of run ID strings when the user specified
    ``"runs": [...]``, or ``None`` otherwise.  The caller must apply the
    selections to the internal model before saving (see
    ``_apply_run_selections``).
    """
    # The JSON may or may not be wrapped in {}.  Normalise.
    body = panel_json.strip()
    if not body.startswith("{"):
        body = "{" + body + "}"

    cfg: Dict[str, Any] = json.loads(body)

    runset, selected_run_ids = _build_runset(cfg, default_entity, default_project)
    plots_cfg = cfg.get("plots", cfg.get("panels", []))

    layouts = _auto_layout(len(plots_cfg))
    panels = [
        _build_panel(p, layouts[i]) for i, p in enumerate(plots_cfg)
    ]

    kwargs: Dict[str, Any] = dict(
        runsets=[runset],
        panels=panels,
    )

    custom_colors = cfg.get("custom_run_colors")
    if custom_colors:
        kwargs["custom_run_colors"] = custom_colors

    return wr.PanelGrid(**kwargs), selected_run_ids


def _apply_run_selections(report: wr.Report, selections_map: Dict[int, List[str]]):
    """Patch the report's internal model to use selections for run filtering.

    The wandb UI selects specific runs via ``runSets[].selections`` rather than
    filters.  This function sets ``selections.root = 0`` (show only selected)
    and ``selections.tree = [run_id, ...]`` for each PanelGrid block that has
    explicit run selections.

    Args:
        report: The report object (will be mutated).
        selections_map: Maps block index (in report.blocks) to list of run IDs.
    """
    if not selections_map:
        return

    # Monkey-patch the Runset._to_model to inject selections after creation.
    # We wrap the original method so it still does project lookup etc.
    import wandb_workspaces.reports.v2.internal as wr_internal

    original_to_model = wr.Runset._to_model

    # Build a lookup: runset id -> run IDs to select
    _runset_selections: Dict[str, List[str]] = {}
    for block_idx, run_ids in selections_map.items():
        block = report.blocks[block_idx]
        if isinstance(block, wr.PanelGrid) and block.runsets:
            _runset_selections[block.runsets[0]._id] = run_ids

    def _patched_to_model(self):
        obj = original_to_model(self)
        if self._id in _runset_selections:
            obj.selections = wr_internal.RunsetSelections(
                root=0,
                tree=_runset_selections[self._id],
            )
        return obj

    # Apply patch, save, restore
    wr.Runset._to_model = _patched_to_model
    try:
        report.save()
    finally:
        wr.Runset._to_model = original_to_model


# ---------------------------------------------------------------------------
# Markdown parsing (with panel support)
# ---------------------------------------------------------------------------

def parse_markdown_to_blocks(
    text: str,
    default_entity: str = "",
    default_project: str = "",
) -> tuple:
    """
    Parse markdown text into W&B report blocks.

    Returns:
        (blocks, selections_map) where selections_map maps block indices
        to lists of run IDs for panels that use ``"runs": [...]``.
    """
    if not text or not text.strip():
        return [wr.P("*Empty report*")], {}

    segments = _extract_panel_blocks(text)
    all_blocks: list = []
    selections_map: Dict[int, List[str]] = {}

    for kind, content in segments:
        if kind == "panel":
            try:
                pg, selected_runs = _build_panel_grid(
                    content, default_entity, default_project,
                )
                block_idx = len(all_blocks)
                all_blocks.append(pg)
                if selected_runs:
                    selections_map[block_idx] = selected_runs
            except Exception as e:
                logger.error(f"Failed to parse panel block: {e}")
                all_blocks.append(
                    wr.MarkdownBlock(f"*Error parsing panel: {e}*")
                )
        else:
            all_blocks.extend(_parse_markdown_segment(content))

    if not all_blocks:
        all_blocks.append(wr.P("*Empty report*"))

    return all_blocks, selections_map


def _parse_markdown_segment(
    text: str,
) -> List[Union[wr.H1, wr.H2, wr.H3, wr.P, wr.TableOfContents, wr.MarkdownBlock, wr.CodeBlock]]:
    """Parse a pure-markdown segment (no panel blocks) into W&B blocks."""
    blocks: list = []
    lines = text.split("\n") if text else []

    current_content: List[str] = []
    in_code_block = False
    code_language: Optional[str] = None
    code_block_content: List[str] = []

    def flush_content():
        """Helper to flush accumulated content as MarkdownBlock or P"""
        if not current_content:
            return

        content_text = "\n".join(current_content).strip()
        if not content_text:
            return

        # Check if content has complex markdown (tables, lists, etc.)
        has_table = "|" in content_text and "---" in content_text
        has_list = re.search(r"^\s*[-*+]\s", content_text, re.MULTILINE)
        has_ordered_list = re.search(r"^\s*\d+\.\s", content_text, re.MULTILINE)
        has_blockquote = re.search(r"^\s*>\s", content_text, re.MULTILINE)
        has_inline_code = "`" in content_text
        has_bold_italic = re.search(r"[*_]{1,2}\w", content_text)

        # Use MarkdownBlock for rich content, P for simple paragraphs
        if has_table or has_list or has_ordered_list or has_blockquote:
            blocks.append(wr.MarkdownBlock(content_text))
        elif has_inline_code or has_bold_italic or len(content_text) > 200:
            blocks.append(wr.MarkdownBlock(content_text))
        else:
            blocks.append(wr.P(content_text))

        current_content.clear()

    i = 0
    while i < len(lines):
        line = lines[i]

        # Handle code blocks
        if line.startswith("```"):
            if in_code_block:
                # End of code block
                flush_content()
                code_content = "\n".join(code_block_content)
                if code_language and code_language in ["python", "javascript", "typescript", "css", "json", "html", "markdown", "yaml", "bash", "shell"]:
                    blocks.append(wr.CodeBlock(code=code_content, language=code_language))
                else:
                    blocks.append(wr.CodeBlock(code=code_content))
                code_block_content = []
                in_code_block = False
                code_language = None
            else:
                # Start of code block
                flush_content()
                in_code_block = True
                lang_match = re.match(r"```(\w+)", line)
                if lang_match:
                    code_language = lang_match.group(1).lower()
            i += 1
            continue

        # If in code block, accumulate lines
        if in_code_block:
            code_block_content.append(line)
            i += 1
            continue

        # Check for top-level headers (extract for TOC support)
        h1_match = re.match(r"^# (.+)$", line)
        h2_match = re.match(r"^## (.+)$", line)
        h3_match = re.match(r"^### (.+)$", line)

        # Check for Table of Contents marker
        is_toc = line.strip().lower() == "[toc]"

        if h1_match or h2_match or h3_match or is_toc:
            flush_content()

            if h1_match:
                blocks.append(wr.H1(h1_match.group(1)))
            elif h2_match:
                blocks.append(wr.H2(h2_match.group(1)))
            elif h3_match:
                blocks.append(wr.H3(h3_match.group(1)))
            elif is_toc:
                blocks.append(wr.TableOfContents())
        else:
            current_content.append(line)

        i += 1

    # Flush any remaining content
    flush_content()

    return blocks
