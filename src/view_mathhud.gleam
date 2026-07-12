//// The live maths HUD: a strip beneath the network that shows the actual
//// equations of whatever is in focus — updating every single frame while the
//// model trains, so you watch the numbers move as the network learns.
////
//// Focus follows selection: click a neuron or weight and its computation shows
//// here; with nothing element-specific selected it tracks the output neuron.

import activation
import gleam/int
import gleam/list
import lustre/attribute.{class}
import lustre/element.{type Element}
import lustre/element/html
import loss
import mathx
import model.{type Model, type Msg}
import util
import viewutil.{signed}

pub fn view(m: Model) -> Element(Msg) {
  case m.math_overlay {
    False -> element.none()
    True -> {
      let n_cols = list.length(model.sizes(m))
      html.div([class("math-hud")], [
        example_line(m),
        html.div([class("hud-cells")], focus_cells(m, n_cols)),
      ])
    }
  }
}

// The current spotlighted training example — the input the numbers below refer to.
fn example_line(m: Model) -> Element(Msg) {
  let #(x, y) = case m.samples {
    [] -> #([0.0, 0.0], [0.0])
    _ -> util.at(m.samples, m.spotlight % list.length(m.samples))
  }
  let x1 = mathx.fmt2(first(x, 0.0))
  let x2 = mathx.fmt2(second(x, 0.0))
  let target = mathx.fmt2(first(y, 0.0))
  html.div([class("hud-example")], [
    html.span([class("hud-eyebrow")], [html.text("live example")]),
    html.span([class("hud-ex-val")], [
      html.text("x = (" <> x1 <> ", " <> x2 <> ")   y = " <> target),
    ]),
    html.span([class("hud-spacer")], []),
    html.span([class("hud-hint")], [
      html.text("click a neuron or weight to follow its maths here"),
    ]),
  ])
}

fn focus_cells(m: Model, n_cols: Int) -> List(Element(Msg)) {
  case m.selected {
    model.SelWeight(l, from, to) -> weight_cells(m, l, from, to)
    model.SelNeuron(0, idx) -> input_cells(m, idx)
    model.SelNeuron(col, idx) -> neuron_cells(m, col, idx, n_cols)
    model.SelBias(l, idx) -> neuron_cells(m, l + 1, idx, n_cols)
    // Default focus: the output neuron.
    _ -> neuron_cells(m, n_cols - 1, 0, n_cols)
  }
}

// -------------------------------------------------------------- neuron focus

fn neuron_cells(m: Model, col: Int, idx: Int, n_cols: Int) -> List(Element(Msg)) {
  let l = col - 1
  let is_output = col == n_cols - 1
  let z = grid_at(m.trace.zs, l, idx)
  let a = grid_at(m.trace.columns, col, idx)
  let bias = grid_at(m.net.biases, l, idx)
  let delta = grid_at(m.grads.deltas, l, idx)
  let act = util.at(model.activations(m), l)
  let label = case is_output {
    True -> "output neuron"
    False -> "hidden " <> int.to_string(l + 1) <> "·" <> int.to_string(idx + 1)
  }
  let forward =
    cell("forward", "z = Σ wᵢaᵢ + b", "z = " <> mathx.fmt3(z), teal())
  let activate =
    cell(
      "forward",
      "a = " <> activation.name(act) <> "(z)",
      "a = " <> mathx.fmt3(a),
      teal(),
    )
  let backward =
    cell("backward", "δ = ∂L/∂z", "δ = " <> mathx.fmt3(delta), violet())
  let base = [focus_badge(label), forward, activate, backward]
  case is_output {
    True -> list.append(base, [loss_cell(m, a)])
    False -> list.append(base, [bias_cell(bias)])
  }
}

fn bias_cell(bias: Float) -> Element(Msg) {
  cell("bias", "bias b", signed(bias), amber())
}

fn loss_cell(m: Model, a: Float) -> Element(Msg) {
  let #(_x, y) = case m.samples {
    [] -> #([0.0, 0.0], [0.0])
    _ -> util.at(m.samples, m.spotlight % list.length(m.samples))
  }
  let target = first(y, 0.0)
  let sample_loss = loss.value(m.loss_kind, [a], [target])
  cell(
    "loss",
    "L (ŷ=" <> mathx.fmt2(a) <> ", y=" <> mathx.fmt2(target) <> ")",
    "L = " <> mathx.fmt3(sample_loss),
    amber(),
  )
}

// -------------------------------------------------------------- weight focus

fn weight_cells(m: Model, l: Int, from: Int, to: Int) -> List(Element(Msg)) {
  let w = grid3_at(m.net.weights, l, to, from)
  let a_from = grid_at(m.trace.columns, l, from)
  let delta_to = grid_at(m.grads.deltas, l, to)
  let grad = delta_to *. a_from
  let new_w = w -. m.lr *. grad
  [
    focus_badge(
      "weight n" <> int.to_string(from + 1) <> "→n" <> int.to_string(to + 1),
    ),
    cell("forward", "w · a_source", mathx.fmt3(w *. a_from), teal()),
    cell("backward", "∂L/∂w = δ·a", "= " <> mathx.fmt3(grad), violet()),
    cell(
      "update",
      "w ← w − η·∂L/∂w",
      signed(w) <> " → " <> signed(new_w),
      green(),
    ),
  ]
}

// --------------------------------------------------------------- input focus

fn input_cells(m: Model, idx: Int) -> List(Element(Msg)) {
  let v = grid_at(m.trace.columns, 0, idx)
  [
    focus_badge("input x" <> int.to_string(idx + 1)),
    cell("forward", "feature value", mathx.fmt3(v), teal()),
    cell(
      "forward",
      "role",
      "fed forward to every hidden neuron",
      teal(),
    ),
  ]
}

// ------------------------------------------------------------------- helpers

fn focus_badge(text: String) -> Element(Msg) {
  html.div([class("hud-focus")], [
    html.span([class("hud-focus-dot")], []),
    html.text(text),
  ])
}

fn cell(kind: String, label: String, expr: String, accent: String) -> Element(Msg) {
  html.div(
    [
      class("hud-cell hud-" <> kind),
      attribute.style("border-left-color", accent),
    ],
    [
      html.div([class("hud-cell-label")], [html.text(label)]),
      html.div([class("hud-cell-expr")], [html.text(expr)]),
    ],
  )
}

fn grid_at(rows: List(List(Float)), i: Int, j: Int) -> Float {
  util.at_or(util.at_or(rows, i, []), j, 0.0)
}

fn grid3_at(cube: List(List(List(Float))), i: Int, j: Int, k: Int) -> Float {
  util.at_or(util.at_or(util.at_or(cube, i, []), j, []), k, 0.0)
}

fn first(xs: List(Float), d: Float) -> Float {
  case xs {
    [x, ..] -> x
    [] -> d
  }
}

fn second(xs: List(Float), d: Float) -> Float {
  case xs {
    [_, x, ..] -> x
    _ -> d
  }
}

fn teal() -> String {
  "#22d3ee"
}

fn violet() -> String {
  "#a78bfa"
}

fn amber() -> String {
  "#fbbf24"
}

fn green() -> String {
  "#34d399"
}
