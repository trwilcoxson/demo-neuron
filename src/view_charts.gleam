//// The two data panels beneath the network: the decision-boundary heat map
//// over the input plane (with the training points scattered on top), and the
//// live loss curve.

import colors
import datasets.{type Point}
import gleam/float
import gleam/int
import gleam/list
import lustre/attribute.{class}
import lustre/element.{type Element}
import lustre/element/html
import lustre/element/svg
import lustre/event
import loss
import mathx
import model.{type Model, type Msg}
import viewutil.{fa}

// ---------------------------------------------------------------------------
// Decision boundary
// ---------------------------------------------------------------------------

pub fn boundary(m: Model) -> Element(Msg) {
  html.div([class("panel")], [
    panel_title("Decision Boundary", "the input plane, coloured by prediction", model.Select(model.SelConcept(model.DecisionBoundary))),
    html.div([class("boundary-holder")], [
      element.memo([element.ref(m.grid_version)], fn() { boundary_field(m) }),
      svg.svg(
        [
          viewutil.sa("viewBox", "0 0 100 100"),
          viewutil.sa("preserveAspectRatio", "none"),
          class("boundary-overlay"),
        ],
        list.flatten([axes(), points_layer(m)]),
      ),
    ]),
    html.div([class("boundary-legend")], [
      legend_swatch(colors.label_color(0.0), "Class 0"),
      legend_swatch(colors.label_color(1.0), "Class 1"),
    ]),
  ])
}

// The heat field is memoised on grid_version so it only repaints when the
// network actually moves, not on every animation frame.
fn boundary_field(m: Model) -> Element(Msg) {
  let res = m.grid_res
  let tile = 100.0 /. int.to_float(res)
  svg.svg(
    [
      viewutil.sa("viewBox", "0 0 100 100"),
      viewutil.sa("preserveAspectRatio", "none"),
      class("boundary-field"),
    ],
    list.index_map(m.grid, fn(p, i) {
      let row = i / res
      let col = i % res
      let sx = int.to_float(col) *. tile
      // Row 0 is the bottom of the plane (+y up), so flip vertically.
      let sy = int.to_float(res - 1 - row) *. tile
      svg.rect([
        fa("x", sx),
        fa("y", sy),
        fa("width", tile +. 0.6),
        fa("height", tile +. 0.6),
        viewutil.sa("fill", colors.prob_color(p)),
      ])
    }),
  )
}

fn axes() -> List(Element(Msg)) {
  [
    svg.line([
      fa("x1", 50.0),
      fa("y1", 0.0),
      fa("x2", 50.0),
      fa("y2", 100.0),
      class("plane-axis"),
    ]),
    svg.line([
      fa("x1", 0.0),
      fa("y1", 50.0),
      fa("x2", 100.0),
      fa("y2", 50.0),
      class("plane-axis"),
    ]),
  ]
}

fn points_layer(m: Model) -> List(Element(Msg)) {
  list.index_map(m.points, fn(p, i) {
    let #(sx, sy) = to_plane(p)
    let selected = m.selected == model.SelDataPoint(i)
    let spotlit = m.spotlight == i
    let cls = case selected, spotlit {
      True, _ -> "data-dot selected"
      _, True -> "data-dot spotlit"
      _, _ -> "data-dot"
    }
    svg.circle([
      fa("cx", sx),
      fa("cy", sy),
      fa("r", 1.9),
      class(cls),
      viewutil.sa("fill", colors.label_color(p.label)),
      event.on_click(model.Select(model.SelDataPoint(i))),
    ])
  })
}

fn to_plane(p: Point) -> #(Float, Float) {
  let range = model.view_max -. model.view_min
  let sx = { p.x -. model.view_min } /. range *. 100.0
  let sy = { model.view_max -. p.y } /. range *. 100.0
  #(sx, sy)
}

// ---------------------------------------------------------------------------
// Loss curve
// ---------------------------------------------------------------------------

pub fn loss_curve(m: Model) -> Element(Msg) {
  html.div([class("panel"), event.on_click(model.Select(model.SelLoss))], [
    panel_title(
      "Training Loss",
      loss.name(m.loss_kind) <> " over time",
      model.Select(model.SelLoss),
    ),
    html.div([class("loss-holder")], [
      svg.svg(
        [
          viewutil.sa("viewBox", "0 0 100 60"),
          viewutil.sa("preserveAspectRatio", "none"),
          class("loss-svg"),
        ],
        loss_curve_content(m),
      ),
    ]),
    html.div([class("loss-readout")], [
      html.span([class("loss-now")], [
        html.text("loss "),
        html.strong([], [html.text(mathx.fmt3(m.avg_loss))]),
      ]),
      html.span([class("loss-acc")], [
        html.text("accuracy "),
        html.strong([], [html.text(pct(m.acc))]),
      ]),
    ]),
  ])
}

fn loss_curve_content(m: Model) -> List(Element(Msg)) {
  let history = m.loss_history
  let n = list.length(history)
  case n < 2 {
    True -> [
      svg.text(
        [fa("x", 50.0), fa("y", 32.0), viewutil.sa("text-anchor", "middle"), class("loss-empty")],
        "press play to begin training",
      ),
    ]
    False -> {
      let max_loss =
        list.fold(history, 0.0001, fn(acc, l) { float.max(acc, l) })
      let denom = int.to_float(n - 1)
      let coords =
        list.index_map(history, fn(l, i) {
          let x = int.to_float(i) /. denom *. 100.0
          let y = 58.0 -. mathx.clamp(l /. max_loss, 0.0, 1.0) *. 54.0
          mathx.fmt2(x) <> "," <> mathx.fmt2(y)
        })
      let line = string_join(coords, " ")
      let area = "0,60 " <> line <> " 100,60"
      [
        svg.polygon([viewutil.sa("points", area), class("loss-area")]),
        svg.polyline([viewutil.sa("points", line), class("loss-line")]),
      ]
    }
  }
}

// ---------------------------------------------------------------------------
// Shared bits
// ---------------------------------------------------------------------------

fn panel_title(title: String, subtitle: String, msg: Msg) -> Element(Msg) {
  html.div([class("panel-title"), event.on_click(msg)], [
    html.h3([], [html.text(title)]),
    html.span([class("panel-subtitle")], [html.text(subtitle)]),
  ])
}

fn legend_swatch(color: String, label: String) -> Element(Msg) {
  html.span([class("legend-swatch")], [
    html.span([
      class("swatch-dot"),
      attribute.style("background", color),
    ], []),
    html.text(label),
  ])
}

fn pct(x: Float) -> String {
  mathx.format(x *. 100.0, 0) <> "%"
}

fn string_join(parts: List(String), sep: String) -> String {
  case parts {
    [] -> ""
    [first, ..rest] ->
      list.fold(rest, first, fn(acc, p) { acc <> sep <> p })
  }
}
