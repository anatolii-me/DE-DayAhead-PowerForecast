"""Plotly chart that pans on drag and never scrolls past the forecast history.

``st.plotly_chart`` cannot run custom JavaScript, and Plotly's own
``minallowed``/``maxallowed`` shrink the visible window when a drag hits a
limit. This small Streamlit component draws the same figure with the
plotly.js bundled in the ``plotly`` package and handles drag and wheel itself so the view stops hard at ``layout.meta.x_bounds``
and between one day and ``layout.meta.x_max_days`` of zoom.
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
  #chart .nsewdrag { cursor: grab !important; }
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
const DAY = 86400000;
let bounds = null;          // [first forecast, end of delivery day D] as axis strings
let minWidth = DAY;         // closest zoom: one day
let maxWidth = Infinity;    // widest zoom, from layout.meta.x_max_days
let homeRange = null;       // the default view, restored on double-click

// Plotly's own pan and zoom only check limits after the gesture ends, so the
// chart jumps back. Here every drag and wheel step is limited before it is
// drawn: the view simply stops at the edges and at the zoom limits.
function limits() {
  const axis = chart._fullLayout.xaxis;
  return {axis: axis, low: axis.r2l(bounds[0]), high: axis.r2l(bounds[1])};
}

let queued = null;
function setView(start, end) {
  const {axis, low, high} = limits();
  let width = Math.min(Math.max(end - start, minWidth), maxWidth, high - low);
  start = Math.min(Math.max(start, low), high - width);
  // Draw at most once per frame while the mouse moves.
  const first = queued === null;
  queued = [axis.l2r(start), axis.l2r(start + width)];
  if (first) requestAnimationFrame(() => {
    const range = queued;
    queued = null;
    Plotly.relayout(chart, {"xaxis.range": range});
  });
}

function currentView() {
  const axis = chart._fullLayout.xaxis;
  return axis.range.map(axis.r2l);
}

// "Latest" button: jump back to day D and keep the current zoom level.
function showLatest() {
  const [start, end] = currentView();
  const {high} = limits();
  setView(high - (end - start), high);
}

// Position of a mouse event on the time axis, or null outside the plot area.
function pointerTime(event) {
  const size = chart._fullLayout._size;
  const box = chart.getBoundingClientRect();
  const x = event.clientX - box.left - size.l;
  const y = event.clientY - box.top - size.t;
  if (x < 0 || x > size.w || y < 0 || y > size.h) return null;
  const [start, end] = currentView();
  return {x: x, time: start + (end - start) * x / size.w};
}

function attachControls() {
  let drag = null;
  chart.addEventListener("pointerdown", (event) => {
    if (event.button !== 0 || !bounds || !pointerTime(event)) return;
    drag = {x: event.clientX, view: currentView()};
    chart.setPointerCapture(event.pointerId);
    chart.style.cursor = "grabbing";
  });
  chart.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const [start, end] = drag.view;
    const shift = (event.clientX - drag.x) * (end - start) / chart._fullLayout._size.w;
    setView(start - shift, end - shift);
  });
  const stop = () => { drag = null; chart.style.cursor = ""; };
  chart.addEventListener("pointerup", stop);
  chart.addEventListener("pointercancel", stop);
  chart.addEventListener("wheel", (event) => {
    const point = bounds && pointerTime(event);
    if (!point) return;
    event.preventDefault();
    const [start, end] = currentView();
    const width = Math.min(Math.max((end - start) * Math.exp(event.deltaY * 0.0015), minWidth),
                           maxWidth);
    // Keep the time under the cursor in place while zooming.
    const newStart = point.time - (point.time - start) * width / (end - start);
    setView(newStart, newStart + width);
  }, {passive: false});
  chart.addEventListener("dblclick", (event) => {
    if (!homeRange || !pointerTime(event)) return;
    const axis = chart._fullLayout.xaxis;
    setView(axis.r2l(homeRange[0]), axis.r2l(homeRange[1]));
  });
  chart.on("plotly_buttonclicked", (event) => {
    if (event.button.name === "latest") showLatest();
  });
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
    if (firstDraw) attachControls();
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
  maxWidth = meta.x_max_days ? meta.x_max_days * DAY : Infinity;
  minWidth = (meta.x_min_days || 1) * DAY;
  homeRange = figure.layout.xaxis.range;
  // Panning and zooming are handled above, not by Plotly.
  figure.layout.dragmode = false;
  figure.layout.font = Object.assign({family: '"Source Sans 3", "Source Sans Pro", sans-serif'},
                                     figure.layout.font || {});
  const config = Object.assign(JSON.parse(args.config), {scrollZoom: false, doubleClick: false});
  pending = {figure: figure, config: config};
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
