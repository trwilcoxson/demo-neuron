//// The top-level layout: header with live metrics, then the three-column stage
//// of controls · network + charts · inspector.

import gleam/int
import inspector
import lustre/attribute.{class}
import lustre/element.{type Element}
import lustre/element/html
import lustre/event
import mathx
import model.{type Model, type Msg}
import network
import view_charts
import view_controls
import view_mathhud
import view_network

pub fn view(m: Model) -> Element(Msg) {
  html.div([class("app")], [
    header(m),
    html.div([class("stage")], [
      view_controls.view(m),
      html.main([class("center")], [
        html.div([class("panel network-panel")], [
          html.div([class("panel-title network-title")], [
            html.div([class("network-title-text")], [
              html.h3([], [html.text("The Network")]),
              html.span([class("panel-subtitle")], [
                html.text("cyan = signal forward · violet = gradient backward · click anything"),
              ]),
            ]),
            html.button(
              [
                class(case m.math_overlay {
                  True -> "math-toggle on"
                  False -> "math-toggle"
                }),
                event.on_click(model.ToggleMath),
              ],
              [html.text(case m.math_overlay {
                True -> "Σ  live math  ●"
                False -> "Σ  live math  ○"
              })],
            ),
          ]),
          html.div([class("network-holder")], [view_network.view(m)]),
          view_mathhud.view(m),
        ]),
        html.div([class("charts-row")], [
          view_charts.boundary(m),
          view_charts.loss_curve(m),
        ]),
      ]),
      inspector.view(m),
    ]),
  ])
}

fn header(m: Model) -> Element(Msg) {
  html.header([class("topbar")], [
    html.div([class("brand")], [
      html.div([class("brand-mark")], [html.text("◉")]),
      html.div([], [
        html.h1([class("brand-title")], [html.text("NeuroForge")]),
        html.div([class("brand-sub")], [
          html.text("an interactive neural network, explained from the inside"),
        ]),
      ]),
    ]),
    html.div([class("metrics")], [
      metric("epoch", model.epoch_string(m)),
      metric("step", int.to_string(m.step_count)),
      metric("loss", mathx.fmt3(m.avg_loss)),
      metric("accuracy", mathx.format(m.acc *. 100.0, 0) <> "%"),
      metric("params", int.to_string(network.param_count(m.net))),
    ]),
  ])
}

fn metric(label: String, value: String) -> Element(Msg) {
  html.div([class("metric")], [
    html.div([class("metric-value")], [html.text(value)]),
    html.div([class("metric-label")], [html.text(label)]),
  ])
}
