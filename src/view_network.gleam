//// The centrepiece: an animated SVG diagram of the whole network.
////
//// Neurons glow with their activation, edges are coloured and sized by their
//// weight, cyan energy streams forward along every connection while violet
//// gradient light streams backward — and every element is clickable, routing
//// to a teaching panel in the inspector.

import colors
import gleam/int
import gleam/list
import layout
import lustre/attribute.{class, styles}
import lustre/element.{type Element}
import lustre/element/svg
import lustre/event
import mathx
import model.{type Model, type Msg}
import util
import viewutil.{fa, signed}

pub fn view(m: Model) -> Element(Msg) {
  let sizes = model.sizes(m)
  let n_cols = list.length(sizes)
  svg.svg(
    [
      viewutil.sa(
        "viewBox",
        "0 0 " <> mathx.fmt2(layout.vb_w) <> " " <> mathx.fmt2(layout.vb_h),
      ),
      viewutil.sa("preserveAspectRatio", "xMidYMid meet"),
      class("network-svg"),
    ],
    [
      defs(),
      svg.g([class("edges")], edges(m, sizes, n_cols)),
      svg.g([class("neurons")], neurons(m, sizes, n_cols)),
      svg.g([class("col-headers")], headers(m, sizes, n_cols)),
    ],
  )
}

fn defs() -> Element(Msg) {
  // A soft radial glow reused by neuron halos.
  svg.defs([], [
    svg.radial_gradient(
      [viewutil.sa("id", "neuron-halo")],
      [
        svg.stop([
          viewutil.sa("offset", "0%"),
          viewutil.sa("stop-color", "rgba(255,255,255,0.35)"),
        ]),
        svg.stop([
          viewutil.sa("offset", "100%"),
          viewutil.sa("stop-color", "rgba(255,255,255,0)"),
        ]),
      ],
    ),
  ])
}

// ---------------------------------------------------------------------------
// Edges (weights)
// ---------------------------------------------------------------------------

fn edges(m: Model, sizes: List(Int), n_cols: Int) -> List(Element(Msg)) {
  // One weight layer per gap between columns.
  list.flat_map(util.indices(n_cols - 1), fn(l) {
    let size_from = util.at(sizes, l)
    let size_to = util.at(sizes, l + 1)
    let layer_w = util.at(m.net.weights, l)
    let x1 = layout.col_x(n_cols, l)
    let x2 = layout.col_x(n_cols, l + 1)
    list.flat_map(util.indices(size_to), fn(to) {
      let w_row = util.at(layer_w, to)
      let y2 = layout.neuron_y(size_to, to)
      list.map(util.indices(size_from), fn(from) {
        let y1 = layout.neuron_y(size_from, from)
        let w = util.at(w_row, from)
        edge(m, l, from, to, x1, y1, x2, y2, w)
      })
    })
  })
}

fn edge(
  m: Model,
  l: Int,
  from: Int,
  to: Int,
  x1: Float,
  y1: Float,
  x2: Float,
  y2: Float,
  w: Float,
) -> Element(Msg) {
  let selected = m.selected == model.SelWeight(l, from, to)
  let width = 0.5 +. mathx.clamp(mathx.abs(w), 0.0, 3.0) *. 1.4
  let group_class = case selected {
    True -> "edge-group selected"
    False -> "edge-group"
  }
  let endpoints = [fa("x1", x1), fa("y1", y1), fa("x2", x2), fa("y2", y2)]
  // With the overlay on, label the live weight value on the edges touching the
  // currently selected neuron — so you can watch those weights update.
  let show_label = m.math_overlay && incident_to_selected(m, l, from, to)
  let label = case show_label {
    True -> [
      svg.text(
        [
          fa("x", x1 +. { x2 -. x1 } *. 0.32),
          fa("y", y1 +. { y2 -. y1 } *. 0.32 -. 3.0),
          viewutil.sa("text-anchor", "middle"),
          class("edge-label"),
          styles([#("fill", colors.weight_solid(w))]),
        ],
        signed(w),
      ),
    ]
    False -> []
  }
  svg.g([class(group_class), event.on_click(model.Select(model.SelWeight(l, from, to)))], list.flatten([
    [
      // Fat invisible hit target so thin edges are still easy to click.
      svg.line(list.append(endpoints, [class("edge-hit")])),
      // Backward-flowing gradient light.
      svg.line(list.append(endpoints, [class("edge-grad")])),
      // The weight itself: colour + thickness carry sign and magnitude, and the
      // dashed stroke animates forward to show signal travelling.
      svg.line(
        list.append(endpoints, [
          class("edge-weight"),
          styles([
            #("stroke", colors.weight_color(w)),
            #("stroke-width", mathx.fmt2(width)),
          ]),
        ]),
      ),
    ],
    label,
  ]))
}

fn incident_to_selected(m: Model, l: Int, from: Int, to: Int) -> Bool {
  case m.selected {
    model.SelNeuron(col, idx) ->
      { col == l && idx == from } || { col == l + 1 && idx == to }
    model.SelWeight(sl, sf, st) -> sl == l && sf == from && st == to
    _ -> False
  }
}

// ---------------------------------------------------------------------------
// Neurons
// ---------------------------------------------------------------------------

fn neurons(m: Model, sizes: List(Int), n_cols: Int) -> List(Element(Msg)) {
  list.flat_map(util.indices(n_cols), fn(col) {
    let size = util.at(sizes, col)
    let x = layout.col_x(n_cols, col)
    let column_vals = util.at_or(m.trace.columns, col, [])
    list.map(util.indices(size), fn(idx) {
      let y = layout.neuron_y(size, idx)
      let r = layout.neuron_r(size)
      let v = util.at_or(column_vals, idx, 0.0)
      neuron(m, col, idx, x, y, r, v, size)
    })
  })
}

fn neuron(
  m: Model,
  col: Int,
  idx: Int,
  x: Float,
  y: Float,
  r: Float,
  v: Float,
  size: Int,
) -> Element(Msg) {
  let selected = m.selected == model.SelNeuron(col, idx)
  let group_class = case selected {
    True -> "neuron-group selected"
    False -> "neuron-group"
  }
  let glow = colors.signal_glow(v)
  // Columns pulse slightly out of phase, giving a gentle left-to-right wave.
  let delay = mathx.fmt2(int.to_float(col) *. 0.14) <> "s"
  let base = [
    // Outer glow halo, opacity tracking activation strength.
    svg.circle([
      fa("cx", x),
      fa("cy", y),
      fa("r", r *. 1.9),
      class("neuron-glow"),
      styles([
        #("fill", colors.signal_fill(v)),
        #("opacity", mathx.fmt2(0.12 +. 0.5 *. glow)),
      ]),
    ]),
    // The neuron body.
    svg.circle([
      fa("cx", x),
      fa("cy", y),
      fa("r", r),
      class("neuron-core"),
      styles([
        #("fill", colors.signal_fill(v)),
        #("stroke", colors.signal_stroke(v)),
        #("animation-delay", delay),
      ]),
    ]),
  ]
  // Live numbers on the neuron, updating every training frame. The activation
  // `a` sits below; with the maths overlay on, the weighted sum `z` sits above
  // for every computed neuron, so you can watch z → a change as it learns.
  let show_labels = size <= 8
  let a_label = case show_labels {
    True -> [
      svg.text(
        [
          fa("x", x),
          fa("y", y +. r +. 13.0),
          viewutil.sa("text-anchor", "middle"),
          class("neuron-value"),
        ],
        label_a(m, col, v),
      ),
    ]
    False -> []
  }
  let z_label = case show_labels && m.math_overlay && col > 0 {
    True -> [
      svg.text(
        [
          fa("x", x),
          fa("y", y -. r -. 6.0),
          viewutil.sa("text-anchor", "middle"),
          class("neuron-z"),
        ],
        "z=" <> mathx.fmt2(z_of(m, col, idx)),
      ),
    ]
    False -> []
  }
  svg.g(
    [class(group_class), event.on_click(model.Select(model.SelNeuron(col, idx)))],
    list.flatten([base, z_label, a_label]),
  )
}

fn label_a(m: Model, col: Int, v: Float) -> String {
  case m.math_overlay && col > 0 {
    True -> "a=" <> mathx.fmt2(v)
    False -> mathx.fmt2(v)
  }
}

fn z_of(m: Model, col: Int, idx: Int) -> Float {
  util.at_or(util.at_or(m.trace.zs, col - 1, []), idx, 0.0)
}

// ---------------------------------------------------------------------------
// Column headers
// ---------------------------------------------------------------------------

fn headers(_m: Model, _sizes: List(Int), n_cols: Int) -> List(Element(Msg)) {
  list.map(util.indices(n_cols), fn(col) {
    let x = layout.col_x(n_cols, col)
    let #(label, msg) = case col {
      0 -> #("Input", model.Select(model.SelConcept(model.ForwardProp)))
      _ ->
        case col == n_cols - 1 {
          True -> #("Output", model.Select(model.SelLayer(col - 1)))
          False ->
            #(
              "Hidden " <> int.to_string(col),
              model.Select(model.SelLayer(col - 1)),
            )
        }
    }
    svg.text(
      [
        fa("x", x),
        fa("y", layout.header_y()),
        viewutil.sa("text-anchor", "middle"),
        class("col-header"),
        event.on_click(msg),
      ],
      label,
    )
  })
}
