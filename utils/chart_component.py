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

// Below this frame width the quick-range buttons no longer fit beside the
// legend, so they move under the time axis in two rows.
const NARROW = 560;
const NARROW_EXTRA_HEIGHT = 80;   // room for the two button rows

function layoutFor(figure, narrow) {
  const layout = Object.assign({}, figure.layout);
  const menu = (layout.updatemenus || [])[0];
  if (!narrow || !menu) return layout;
  const buttons = menu.buttons;
  const split = Math.ceil(buttons.length / 2);
  // Rows hang below the plot area; pad.t clears the two-line date labels.
  const row = (items, index) => Object.assign({}, menu, {
    buttons: items, x: 0.5, xanchor: "center", y: 0, yanchor: "top",
    pad: {t: 44 + index * 32, r: 0, b: 0, l: 0},
  });
  layout.updatemenus = [row(buttons.slice(0, split), 0), row(buttons.slice(split), 1)];
  layout.height = (layout.height || 500) + NARROW_EXTRA_HEIGHT;
  return layout;
}

// Streamlit measures the width of an element inside a hidden tab as zero and
// can keep that value after quick tab switches, so the frame (and with it the
// chart) may be resized to nothing at any moment. Plotly's own "responsive"
// option would then lay the chart out at zero width. Instead every draw and
// resize goes through this one queue, which waits while the frame has no
// width and redraws from the last figure as soon as it has one again.
let figureState = null;   // {figure, config} of the last render message
let drawn = null;         // {width, narrow, figure} actually on screen
let queue = Promise.resolve();

function frameWidth() {
  return document.body.clientWidth;
}

function sync() {
  queue = queue.then(() => {
    const width = frameWidth();
    if (!figureState || width === 0) return;   // hidden: try again on the next resize
    const {figure, config} = figureState;
    const narrow = width < NARROW;
    // The chart gets the measured frame width explicitly instead of
    // Plotly's autosize, whose delayed measurement could land while hidden.
    if (drawn && drawn.figure === figure && drawn.narrow === narrow) {
      if (drawn.width === width) return;
      drawn.width = width;
      return Plotly.relayout(chart, {width: width});
    }
    const layout = Object.assign(layoutFor(figure, narrow), {width: width});
    const firstDraw = !chart._fullLayout;
    // Wait for the web font: legend entries are measured when drawn.
    return document.fonts.ready
      .then(() => Plotly.react(chart, figure.data, layout, config))
      .then(() => {
        drawn = {width: width, narrow: narrow, figure: figure};
        if (firstDraw) attachControls();
        send("streamlit:setFrameHeight", {height: layout.height || 500});
      });
  }).then(() => {
    // The frame may have changed size while the chart was being drawn.
    const width = frameWidth();
    if (drawn && width > 0 && width !== drawn.width) sync();
  }).catch((error) => console.error("forecast chart:", error));
}
new ResizeObserver(sync).observe(document.body);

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
  // Resizing is handled by sync() above, not by Plotly's window listener.
  const config = Object.assign(JSON.parse(args.config),
                               {scrollZoom: false, doubleClick: false, responsive: false});
  figureState = {figure: figure, config: config};
  // Reserve the height before the first draw so the page does not jump.
  const width = frameWidth();
  if (width > 0) {
    send("streamlit:setFrameHeight", {height: layoutFor(figure, width < NARROW).height || 500});
  }
  sync();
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
    config = {"displaylogo": False, "displayModeBar": False, "scrollZoom": True, **(config or {})}
    _component(figure=figure.to_json(), config=json.dumps(config), key=key, default=None)
