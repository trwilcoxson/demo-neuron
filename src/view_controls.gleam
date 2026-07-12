//// The left panel: every knob for driving and reshaping the network.

import activation
import datasets
import gleam/float
import gleam/int
import gleam/list
import loss
import lustre/attribute.{class}
import lustre/element.{type Element}
import lustre/element/html
import lustre/event
import mathx
import model.{type Model, type Msg}
import viewutil

pub fn view(m: Model) -> Element(Msg) {
  html.aside([class("controls")], [
    playback(m),
    slider_group(
      "Learning rate",
      "η — how far each weight steps downhill",
      mathx.fmt3(m.lr),
      "0.005",
      "1",
      "0.005",
      mathx.fmt3(m.lr),
      fn(s) { model.SetLearningRate(parse_float(s)) },
    ),
    slider_group(
      "Speed",
      "gradient-descent steps per frame",
      int.to_string(m.speed) <> "×",
      "1",
      "60",
      "1",
      int.to_string(m.speed),
      fn(s) { model.SetSpeed(parse_int(s)) },
    ),
    dataset_group(m),
    activation_group(m),
    loss_group(m),
    architecture_group(m),
  ])
}

// ---------------------------------------------------------------------------
// Playback
// ---------------------------------------------------------------------------

fn playback(m: Model) -> Element(Msg) {
  html.div([class("control-group playback")], [
    html.button(
      [
        class(case m.running {
          True -> "btn btn-primary running"
          False -> "btn btn-primary"
        }),
        event.on_click(model.TogglePlay),
      ],
      [html.text(case m.running {
        True -> "⏸  Pause"
        False -> "▶  Play"
      })],
    ),
    html.div([class("btn-row")], [
      html.button([class("btn"), event.on_click(model.StepOnce)], [html.text("Step")]),
      html.button([class("btn"), event.on_click(model.Reset)], [html.text("Reset")]),
      html.button([class("btn"), event.on_click(model.Reseed)], [html.text("Randomise")]),
    ]),
  ])
}

// ---------------------------------------------------------------------------
// Sliders
// ---------------------------------------------------------------------------

fn slider_group(
  label: String,
  hint: String,
  display: String,
  min: String,
  max: String,
  step: String,
  value: String,
  on_change: fn(String) -> Msg,
) -> Element(Msg) {
  html.div([class("control-group")], [
    html.div([class("group-head")], [
      html.span([class("group-label")], [html.text(label)]),
      html.span([class("group-value")], [html.text(display)]),
    ]),
    html.input([
      viewutil.sa("type", "range"),
      viewutil.sa("min", min),
      viewutil.sa("max", max),
      viewutil.sa("step", step),
      viewutil.sa("value", value),
      class("slider"),
      event.on_input(on_change),
    ]),
    html.div([class("group-hint")], [html.text(hint)]),
  ])
}

// ---------------------------------------------------------------------------
// Choosers
// ---------------------------------------------------------------------------

fn dataset_group(m: Model) -> Element(Msg) {
  html.div([class("control-group")], [
    html.div([class("group-label")], [html.text("Dataset")]),
    html.div(
      [class("chip-grid")],
      list.map(datasets.all(), fn(d) {
        chip(datasets.name(d), d == m.dataset, model.SetDataset(d))
      }),
    ),
    html.div([class("group-hint")], [html.text(datasets.blurb(m.dataset))]),
  ])
}

fn activation_group(m: Model) -> Element(Msg) {
  html.div([class("control-group")], [
    html.div([class("group-label")], [html.text("Hidden activation")]),
    html.div(
      [class("chip-grid")],
      list.map(activation.all(), fn(a) {
        chip(activation.name(a), a == m.hidden_act, model.SetHiddenActivation(a))
      }),
    ),
  ])
}

fn loss_group(m: Model) -> Element(Msg) {
  html.div([class("control-group")], [
    html.div([class("group-label")], [html.text("Loss function")]),
    html.div([class("chip-grid")], [
      chip("Cross-entropy", m.loss_kind == loss.CrossEntropy, model.SetLoss(loss.CrossEntropy)),
      chip("Mean sq. error", m.loss_kind == loss.MSE, model.SetLoss(loss.MSE)),
    ]),
  ])
}

// ---------------------------------------------------------------------------
// Architecture editor
// ---------------------------------------------------------------------------

fn architecture_group(m: Model) -> Element(Msg) {
  html.div([class("control-group")], [
    html.div([class("group-head")], [
      html.span([class("group-label")], [html.text("Architecture")]),
      html.span([class("group-value")], [html.text(shape_string(m))]),
    ]),
    html.div(
      [class("arch-layers")],
      list.index_map(m.hidden, fn(count, i) {
        html.div([class("arch-layer")], [
          html.div([class("arch-caption")], [html.text("H" <> int.to_string(i + 1))]),
          html.div([class("stepper")], [
            html.button(
              [class("step-btn"), event.on_click(model.RemoveNeuron(i))],
              [html.text("−")],
            ),
            html.span([class("step-count")], [html.text(int.to_string(count))]),
            html.button(
              [class("step-btn"), event.on_click(model.AddNeuron(i))],
              [html.text("+")],
            ),
          ]),
        ])
      }),
    ),
    html.div([class("btn-row")], [
      html.button([class("btn btn-sm"), event.on_click(model.AddLayer)], [html.text("+ layer")]),
      html.button([class("btn btn-sm"), event.on_click(model.RemoveLayer)], [html.text("− layer")]),
    ]),
    html.div([class("group-hint")], [
      html.text("Changing the shape restarts training from fresh weights."),
    ]),
  ])
}

fn shape_string(m: Model) -> String {
  model.sizes(m)
  |> list.map(int.to_string)
  |> list.intersperse("·")
  |> string_concat
}

// ---------------------------------------------------------------------------
// Bits
// ---------------------------------------------------------------------------

fn chip(label: String, active: Bool, msg: Msg) -> Element(Msg) {
  html.button(
    [
      class(case active {
        True -> "chip chip-active"
        False -> "chip"
      }),
      event.on_click(msg),
    ],
    [html.text(label)],
  )
}

fn string_concat(parts: List(String)) -> String {
  list.fold(parts, "", fn(acc, p) { acc <> p })
}

fn parse_float(s: String) -> Float {
  case float.parse(s) {
    Ok(f) -> f
    Error(_) ->
      case int.parse(s) {
        Ok(i) -> int.to_float(i)
        Error(_) -> 0.1
      }
  }
}

fn parse_int(s: String) -> Int {
  case int.parse(s) {
    Ok(i) -> i
    Error(_) ->
      case float.parse(s) {
        Ok(f) -> float.round(f)
        Error(_) -> 1
      }
  }
}
