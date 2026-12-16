"""Plotly chart that pans on drag and never scrolls past the forecast history.

``st.plotly_chart`` cannot run custom JavaScript, and Plotly's own
``minallowed``/``maxallowed`` shrink the visible window when a drag hits a
limit. This small Streamlit component draws the same figure with the
plotly.js bundled in the ``plotly`` package and, after each pan or zoom,
slides the window back inside ``layout.meta.x_bounds`` while keeping its width.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import plotly
import plotly.graph_objects as go
import streamlit.components.v1 as components

_HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&display=swap" rel="stylesheet">
<style>
  html, body { margin: 0; padding: 0; background: transparent; overflow: hidden; }
  #chart { width: 100%; }
</style>
<script src="plotly.min.js"></script>
</head>
<body>
<div id="chart"></div>
<script>
// Minimal Streamlit component protocol, no build step needed.
function send(type, data) {
  window.parent.postMessage(Object.assign({isStreamlitMessage: true, type: type}, data), "*");
}
const chart = document.getElementById("chart");
let bounds = null;
let maxWidth = Infinity;

// "Latest" button: jump back to day D and keep the current zoom level.
function showLatest() {
  if (!bounds) return;
  const axis = chart._fullLayout.xaxis;
  const [start, end] = axis.range.map(axis.r2l);
  const high = axis.r2l(bounds[1]);
  Plotly.relayout(chart, {"xaxis.range": [axis.l2r(high - (end - start)), bounds[1]]});
}
let clamping = false;

// Slide the visible window back inside the history without changing its width,
// and stop zooming out at the maximum span.
function keepInside() {
  if (!bounds || clamping || !chart._fullLayout) return;
  const axis = chart._fullLayout.xaxis;
  const low = axis.r2l(bounds[0]);
  const high = axis.r2l(bounds[1]);
  const [oldStart, oldEnd] = axis.range.map(axis.r2l);
  let start = oldStart, end = oldEnd;
  if (end - start > maxWidth) {
    const centre = (start + end) / 2;
    start = centre - maxWidth / 2;
    end = centre + maxWidth / 2;
  }
  const width = end - start;
  if (width >= high - low) { start = low; end = high; }
  else if (start < low) { start = low; end = low + width; }
  else if (end > high) { end = high; start = high - width; }
  if (start === oldStart && end === oldEnd) return;
  clamping = true;
  Plotly.relayout(chart, {"xaxis.range": [axis.l2r(start), axis.l2r(end)]})
    .then(() => { clamping = false; });
}

let pending = null;

// Draw only while the frame is visible: a chart drawn inside a hidden tab
// measures its legend text as zero width and the entries overlap.
function draw() {
  if (!pending || document.body.clientWidth === 0) return;
  const {figure, config} = pending;
  pending = null;
  const firstDraw = !chart._fullLayout;
  // Wait for the web font for the same reason.
  document.fonts.ready.then(() => Plotly.react(chart, figure.data, figure.layout, config)).then(() => {
    if (firstDraw) {
      chart.on("plotly_relayout", keepInside);
      chart.on("plotly_buttonclicked", (event) => {
        if (event.button.name === "latest") showLatest();
      });
    }
    send("streamlit:setFrameHeight", {height: figure.layout.height || 500});
  });
}
new ResizeObserver(draw).observe(document.body);

window.addEventListener("message", (event) => {
  if (event.data.type !== "streamlit:render") return;
  const args = event.data.args;
  const figure = JSON.parse(args.figure);
  const meta = figure.layout.meta || {};
  bounds = meta.x_bounds || null;
  maxWidth = meta.x_max_days ? meta.x_max_days * 86400000 : Infinity;
  figure.layout.font = Object.assign({family: '"Source Sans 3", "Source Sans Pro", sans-serif'},
                                     figure.layout.font || {});
  pending = {figure: figure, config: JSON.parse(args.config)};
  // Reserve the height before the first draw so the page does not jump.
  send("streamlit:setFrameHeight", {height: figure.layout.height || 500});
  draw();
});
send("streamlit:componentReady", {apiVersion: 1});
</script>
</body>
</html>
"""


def _build_component():
    # The component folder lives outside the repository so plotly.min.js does
    # not have to be committed; it is copied from the installed plotly package.
    folder = Path(tempfile.gettempdir()) / f"forecast_chart_{plotly.__version__}"
    folder.mkdir(exist_ok=True)
    (folder / "index.html").write_text(_HTML, encoding="utf-8")
    bundle = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    target = folder / "plotly.min.js"
    if not target.exists() or target.stat().st_size != bundle.stat().st_size:
        shutil.copyfile(bundle, target)
    return components.declare_component("forecast_chart", path=str(folder))


_component = _build_component()


def forecast_chart(figure: go.Figure, *, key: str, config: dict | None = None) -> None:
    """Draw ``figure`` with drag-to-pan, wheel zoom and history limits."""
    config = {"displaylogo": False, "displayModeBar": False, "scrollZoom": True,
              "responsive": True, **(config or {})}
    _component(figure=figure.to_json(), config=json.dumps(config), key=key, default=None)
