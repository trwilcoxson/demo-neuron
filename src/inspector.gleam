//// The inspector: the right-hand panel that fills with a full explanation of
//// whatever the user has clicked. Concept prose comes from `content`; the live
//// per-element panels (neuron, weight, bias, layer, loss, data point) compute
//// their numbers from the current network and spotlighted example.

import activation
import colors
import content.{type Block}
import gleam/int
import gleam/list
import gleam/string
import loss
import lustre/attribute.{class, style}
import lustre/element.{type Element}
import lustre/element/html
import lustre/element/svg
import lustre/event
import mathx
import model.{type Model, type Msg}
import network
import util
import viewutil.{fa, signed}

pub fn view(m: Model) -> Element(Msg) {
  html.aside([class("inspector")], [
    concept_rail(m),
    html.div([class("insp-scroll")], [body(m)]),
  ])
}

fn body(m: Model) -> Element(Msg) {
  case m.selected {
    model.Nothing -> concept_view(m, model.Overview)
    model.SelConcept(c) -> concept_view(m, c)
    model.SelNeuron(col, idx) -> neuron_view(m, col, idx)
    model.SelWeight(l, from, to) -> weight_view(m, l, from, to)
    model.SelBias(l, idx) -> bias_view(m, l, idx)
    model.SelLayer(l) -> layer_view(m, l)
    model.SelLoss -> loss_view(m)
    model.SelDataPoint(i) -> datapoint_view(m, i)
  }
}

// ---------------------------------------------------------------------------
// A persistent rail of concept chips — the curriculum, always one tap away.
// ---------------------------------------------------------------------------

fn concept_rail(m: Model) -> Element(Msg) {
  let items = [
    #(model.Overview, "Overview"),
    #(model.ForwardProp, "Forward"),
    #(model.LossConcept, "Loss"),
    #(model.Backprop, "Backprop"),
    #(model.ChainRule, "Chain rule"),
    #(model.GradientDescent, "Descent"),
    #(model.LearningRate, "Learn rate"),
    #(model.Activations, "Activations"),
    #(model.WeightInit, "Init"),
    #(model.DecisionBoundary, "Boundary"),
    #(model.Epochs, "Epochs"),
  ]
  html.div([class("concept-rail")], [
    html.div([class("rail-label")], [html.text("Learn")]),
    html.div(
      [class("rail-chips")],
      list.map(items, fn(it) {
        let #(c, label) = it
        let active = case m.selected {
          model.SelConcept(sel) -> sel == c
          model.Nothing -> c == model.Overview
          _ -> False
        }
        html.button(
          [
            class(case active {
              True -> "chip chip-active"
              False -> "chip"
            }),
            event.on_click(model.Select(model.SelConcept(c))),
          ],
          [html.text(label)],
        )
      }),
    ),
  ])
}

// ---------------------------------------------------------------------------
// Concept prose
// ---------------------------------------------------------------------------

fn concept_view(m: Model, c: model.Concept) -> Element(Msg) {
  let extra = case c {
    model.Activations -> [activation_gallery(m)]
    _ -> []
  }
  html.div([class("insp-body")], list.flatten([
    [
      kicker("Concept"),
      html.h2([class("insp-title")], [html.text(content.title(c))]),
    ],
    list.map(content.blocks(c), render_block),
    extra,
  ]))
}

fn render_block(b: Block) -> Element(Msg) {
  case b {
    content.Head(t) -> html.h4([class("insp-head")], [html.text(t)])
    content.Para(t) -> html.p([class("insp-para")], [html.text(t)])
    content.Formula(t) -> html.div([class("insp-formula")], [html.text(t)])
    content.Note(t) ->
      html.div([class("insp-note")], [html.text(t)])
    content.Bullet(items) ->
      html.ul(
        [class("insp-bullets")],
        list.map(items, fn(i) { html.li([], [html.text(i)]) }),
      )
    content.Link(label, target) ->
      html.button(
        [class("insp-link"), event.on_click(model.Select(model.SelConcept(target)))],
        [html.text(label)],
      )
  }
}

// ---------------------------------------------------------------------------
// Neuron
// ---------------------------------------------------------------------------

fn neuron_view(m: Model, col: Int, idx: Int) -> Element(Msg) {
  let a = column_value(m, col, idx)
  let n_cols = list.length(model.sizes(m))
  case col {
    0 -> input_neuron_view(m, idx, a)
    _ ->
      case col == n_cols - 1 {
        True -> computed_neuron_view(m, col, idx, a, True)
        False -> computed_neuron_view(m, col, idx, a, False)
      }
  }
}

fn input_neuron_view(m: Model, idx: Int, a: Float) -> Element(Msg) {
  html.div([class("insp-body")], [
    kicker("Input feature"),
    html.h2([class("insp-title")], [html.text("x" <> subscript(idx + 1))]),
    value_badge("current value", mathx.fmt2(a), colors.signal_fill(a)),
    html.p([class("insp-para")], [
      html.text(
        "This is one of the two raw numbers fed into the network — a coordinate of the current example. Input neurons don't compute anything; they simply hold the feature value and pass it forward, weighted, to every neuron in the first hidden layer.",
      ),
    ]),
    html.div([class("insp-note")], [
      html.text("The example being shown is data point #" <> int.to_string(m.spotlight) <> ". Click a different point on the plane to feed it through."),
    ]),
    concept_link("How this feeds forward →", model.ForwardProp),
  ])
}

fn computed_neuron_view(
  m: Model,
  col: Int,
  idx: Int,
  a: Float,
  is_output: Bool,
) -> Element(Msg) {
  let l = col - 1
  let z = layer_value(m.trace.zs, l, idx)
  let weights = util.at(util.at(m.net.weights, l), idx)
  let bias = layer_value(m.net.biases, l, idx)
  // The previous column's activations feed this neuron (column l = col − 1).
  let a_prev = util.at_or(m.trace.columns, l, [])
  let act = util.at(model.activations(m), l)
  let delta = layer_value(m.grads.deltas, l, idx)

  let title = case is_output {
    True -> "Output neuron"
    False -> "Hidden neuron " <> int.to_string(l + 1) <> "·" <> int.to_string(idx + 1)
  }

  html.div([class("insp-body")], [
    kicker(case is_output {
      True -> "Output"
      False -> "Hidden neuron"
    }),
    html.h2([class("insp-title")], [html.text(title)]),
    html.p([class("insp-para")], [
      html.text(case is_output {
        True ->
          "The final neuron. Its sigmoid output is read as the probability that the input belongs to class 1."
        False ->
          "A hidden unit. It listens to the whole previous layer, forms its own weighted opinion, and passes it on — one of the bends the network uses to shape its decision boundary."
      }),
    ]),
    // Weighted sum.
    section("1 · Weighted sum"),
    html.div([class("insp-formula")], [html.text("z = Σ wᵢ·aᵢ + b")]),
    html.div([class("insp-formula insp-formula-live")], [
      html.text("z = " <> expansion(weights, a_prev, bias)),
    ]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text("z = " <> mathx.fmt3(z)),
    ]),
    // Activation.
    section("2 · Activation"),
    html.div([class("insp-formula")], [html.text(activation.formula(act))]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text("a = " <> activation.name(act) <> "(" <> mathx.fmt2(z) <> ") = " <> mathx.fmt3(a)),
    ]),
    activation_graph(act, Ok(z), 150.0),
    // Gradient.
    section("3 · Gradient signal"),
    html.div([class("insp-formula")], [html.text("δ = ∂L/∂z")]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text("δ = " <> mathx.fmt3(delta)),
    ]),
    html.p([class("insp-para")], [
      html.text(
        "δ measures how sensitive the loss is to this neuron's weighted sum. Backprop delivers it from the layers ahead; every incoming weight's gradient is δ times the activation that feeds it.",
      ),
    ]),
    // Connections.
    section("Incoming weights"),
    html.div(
      [class("chip-row")],
      list.append(
        list.index_map(weights, fn(w, from) {
          html.button(
            [
              class("mini-chip"),
              style("color", colors.weight_solid(w)),
              event.on_click(model.Select(model.SelWeight(l, from, idx))),
            ],
            [html.text("w" <> subscript(from + 1) <> " " <> signed(w))],
          )
        }),
        [
          html.button(
            [class("mini-chip"), event.on_click(model.Select(model.SelBias(l, idx)))],
            [html.text("bias " <> signed(bias))],
          ),
        ],
      ),
    ),
    concept_link("Where δ comes from →", model.Backprop),
  ])
}

// ---------------------------------------------------------------------------
// Weight
// ---------------------------------------------------------------------------

fn weight_view(m: Model, l: Int, from: Int, to: Int) -> Element(Msg) {
  let w = util.at(util.at(util.at(m.net.weights, l), to), from)
  let a_from = column_value(m, l, from)
  let delta_to = layer_value(m.grads.deltas, l, to)
  // ∂L/∂w is exactly δ at the destination times the activation at the source.
  let grad = delta_to *. a_from
  let contribution = w *. a_from
  let new_w = w -. m.lr *. grad

  html.div([class("insp-body")], [
    kicker("Weight"),
    html.h2([class("insp-title")], [
      html.text("w : L" <> int.to_string(l) <> " n" <> int.to_string(from + 1) <> " → n" <> int.to_string(to + 1)),
    ]),
    value_badge("current weight", signed(w), colors.weight_solid(w)),
    html.p([class("insp-para")], [
      html.text(case w >=. 0.0 {
        True ->
          "A positive weight is excitatory: when the source neuron fires, it pushes the destination's weighted sum up. The larger the value, the stronger the pull."
        False ->
          "A negative weight is inhibitory: when the source neuron fires, it drags the destination's weighted sum down. Sign is direction; magnitude is strength."
      }),
    ]),
    section("Its contribution now"),
    html.div([class("insp-formula")], [html.text("w · a_source")]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text("(" <> signed(w) <> ")(" <> mathx.fmt2(a_from) <> ") = " <> mathx.fmt3(contribution)),
    ]),
    section("Its gradient"),
    html.div([class("insp-formula")], [html.text("∂L/∂w = δ_dest · a_source")]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text("(" <> mathx.fmt3(delta_to) <> ")(" <> mathx.fmt2(a_from) <> ") = " <> mathx.fmt3(grad)),
    ]),
    section("The update"),
    html.div([class("insp-formula")], [html.text("w ← w − η · ∂L/∂w")]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text(signed(w) <> " − (" <> mathx.fmt2(m.lr) <> ")(" <> mathx.fmt3(grad) <> ") = " <> signed(new_w)),
    ]),
    update_arrow(w, new_w),
    html.div([class("chip-row")], [
      html.button(
        [class("mini-chip"), event.on_click(model.Select(model.SelNeuron(l, from)))],
        [html.text("source neuron")],
      ),
      html.button(
        [class("mini-chip"), event.on_click(model.Select(model.SelNeuron(l + 1, to)))],
        [html.text("destination neuron")],
      ),
    ]),
    concept_link("Why we step downhill →", model.GradientDescent),
  ])
}

// ---------------------------------------------------------------------------
// Bias
// ---------------------------------------------------------------------------

fn bias_view(m: Model, l: Int, idx: Int) -> Element(Msg) {
  let b = layer_value(m.net.biases, l, idx)
  let delta = layer_value(m.grads.deltas, l, idx)
  let new_b = b -. m.lr *. delta
  html.div([class("insp-body")], [
    kicker("Bias"),
    html.h2([class("insp-title")], [
      html.text("bias : L" <> int.to_string(l) <> " n" <> int.to_string(idx + 1)),
    ]),
    value_badge("current bias", signed(b), colors.amber_css()),
    html.p([class("insp-para")], [
      html.text(
        "The bias is a weight with no input — it's added to the weighted sum unconditionally. It shifts the activation left or right, setting how much total evidence a neuron needs before it fires. Without it, every neuron would be forced through the origin.",
      ),
    ]),
    section("Its gradient equals δ"),
    html.div([class("insp-formula")], [html.text("∂L/∂b = δ")]),
    html.div([class("insp-formula insp-formula-result")], [
      html.text("∂L/∂b = " <> mathx.fmt3(delta)),
    ]),
    section("The update"),
    html.div([class("insp-formula insp-formula-result")], [
      html.text(signed(b) <> " − (" <> mathx.fmt2(m.lr) <> ")(" <> mathx.fmt3(delta) <> ") = " <> signed(new_b)),
    ]),
    update_arrow(b, new_b),
    concept_link("Back to the neuron →", model.ForwardProp),
  ])
}

// ---------------------------------------------------------------------------
// Layer
// ---------------------------------------------------------------------------

fn layer_view(m: Model, l: Int) -> Element(Msg) {
  let sizes = model.sizes(m)
  let n_in = util.at(sizes, l)
  let n_out = util.at(sizes, l + 1)
  let act = util.at(model.activations(m), l)
  let params = n_in * n_out + n_out
  let n_cols = list.length(sizes)
  let title = case l == n_cols - 2 {
    True -> "Output layer"
    False -> "Hidden layer " <> int.to_string(l + 1)
  }
  html.div([class("insp-body")], [
    kicker("Layer"),
    html.h2([class("insp-title")], [html.text(title)]),
    html.p([class("insp-para")], [
      html.text(
        "A whole layer computes at once. Its weights form a matrix W; multiply the incoming activation vector, add the bias vector, and apply the activation elementwise. Everything the individual neurons do is this one operation.",
      ),
    ]),
    html.div([class("insp-formula")], [html.text("a = " <> activation.name(act) <> "( W · x + b )")]),
    section("Shapes"),
    stat_row("inputs (fan-in)", int.to_string(n_in)),
    stat_row("neurons (fan-out)", int.to_string(n_out)),
    stat_row("weight matrix W", int.to_string(n_out) <> " × " <> int.to_string(n_in)),
    stat_row("bias vector b", int.to_string(n_out)),
    stat_row("parameters here", int.to_string(params)),
    stat_row("activation", activation.name(act)),
    html.div([class("insp-note")], [
      html.text(activation.blurb(act)),
    ]),
    concept_link("How a forward pass uses this →", model.ForwardProp),
  ])
}

// ---------------------------------------------------------------------------
// Loss
// ---------------------------------------------------------------------------

fn loss_view(m: Model) -> Element(Msg) {
  let out = column_value_list(m, list.length(model.sizes(m)) - 1)
  let #(x, y) = util.at(m.samples, m.spotlight % max1(list.length(m.samples)))
  let sample_loss = loss.value(m.loss_kind, out, y)
  html.div([class("insp-body")], [
    kicker("Objective"),
    html.h2([class("insp-title")], [html.text(loss.name(m.loss_kind))]),
    html.p([class("insp-para")], [
      html.text(
        "The loss scores how wrong the network is. Training exists only to drive this number down. The curve you clicked is this value, averaged across every training example, after each burst of updates.",
      ),
    ]),
    html.div([class("insp-formula")], [html.text(loss.formula(m.loss_kind))]),
    section("On the spotlighted example"),
    stat_row("target y", mathx.fmt2(first_or(y, 0.0))),
    stat_row("prediction a", mathx.fmt3(first_or(out, 0.0))),
    stat_row("this example's loss", mathx.fmt3(sample_loss)),
    section("Across the dataset"),
    stat_row("average loss", mathx.fmt3(m.avg_loss)),
    stat_row("accuracy", mathx.format(m.acc *. 100.0, 0) <> "%"),
    ignore_x(x),
    concept_link("How loss becomes gradients →", model.Backprop),
  ])
}

// ---------------------------------------------------------------------------
// Data point
// ---------------------------------------------------------------------------

fn datapoint_view(m: Model, i: Int) -> Element(Msg) {
  let point = util.at(m.points, i)
  let pred = network.predict(m.net, [point.x, point.y])
  let p = first_or(pred, 0.0)
  let correct = { p >=. 0.5 } == { point.label >=. 0.5 }
  html.div([class("insp-body")], [
    kicker("Training example"),
    html.h2([class("insp-title")], [html.text("Data point #" <> int.to_string(i))]),
    html.p([class("insp-para")], [
      html.text(
        "One labelled example the network is trying to fit. It has two input features and a true class. During training the network is repeatedly shown points like this and corrected whenever its prediction disagrees with the label.",
      ),
    ]),
    section("Its values"),
    stat_row("x₁", mathx.fmt3(point.x)),
    stat_row("x₂", mathx.fmt3(point.y)),
    stat_row("true class y", mathx.fmt2(point.label)),
    section("Network's verdict"),
    stat_row("predicted probability", mathx.fmt3(p)),
    html.div(
      [class(case correct {
        True -> "insp-note note-good"
        False -> "insp-note note-bad"
      })],
      [
        html.text(case correct {
          True -> "Correctly classified — the prediction lands on the right side of 0.5."
          False -> "Currently misclassified — this example is still pulling the weights as training continues."
        }),
      ],
    ),
    html.div([class("insp-note")], [
      html.text("This example is now spotlighted: the network diagram above shows exactly these numbers flowing through."),
    ]),
    concept_link("What the boundary is doing →", model.DecisionBoundary),
  ])
}

// ---------------------------------------------------------------------------
// Activation graphs
// ---------------------------------------------------------------------------

fn activation_gallery(m: Model) -> Element(Msg) {
  html.div([class("activation-gallery")], [
    section("Live response curves"),
    html.div(
      [class("gallery-grid")],
      list.map(activation.all(), fn(kind) {
        let is_current = kind == m.hidden_act
        html.button(
          [
            class(case is_current {
              True -> "gallery-cell current"
              False -> "gallery-cell"
            }),
            event.on_click(model.SetHiddenActivation(kind)),
          ],
          [
            html.div([class("gallery-name")], [html.text(activation.name(kind))]),
            activation_graph(kind, Error(Nil), 110.0),
            html.div([class("gallery-formula")], [html.text(activation.formula(kind))]),
          ],
        )
      }),
    ),
  ])
}

/// A small SVG plot of an activation function over z ∈ [−4, 4], optionally
/// marking the point (z, f(z)) for a given z.
fn activation_graph(
  kind: activation.Activation,
  mark: Result(Float, Nil),
  height: Float,
) -> Element(Msg) {
  let #(lo, hi) = graph_range(kind)
  let samples = 48
  let to_sx = fn(z: Float) { { z +. 4.0 } /. 8.0 *. 120.0 }
  let to_sy = fn(v: Float) {
    height -. 6.0 -. { v -. lo } /. { hi -. lo } *. { height -. 12.0 }
  }
  let curve =
    list.map(util.indices(samples + 1), fn(i) {
      let z = -4.0 +. int.to_float(i) /. int.to_float(samples) *. 8.0
      let v = activation.apply(kind, z)
      mathx.fmt2(to_sx(z)) <> "," <> mathx.fmt2(to_sy(v))
    })
    |> string.join(" ")
  let zero_y = to_sy(0.0)
  let mark_els = case mark {
    Ok(z) -> {
      let v = activation.apply(kind, z)
      [
        svg.line([
          fa("x1", to_sx(z)),
          fa("y1", 0.0),
          fa("x2", to_sx(z)),
          fa("y2", height),
          class("graph-mark-line"),
        ]),
        svg.circle([
          fa("cx", to_sx(z)),
          fa("cy", to_sy(v)),
          fa("r", 3.5),
          class("graph-mark-dot"),
        ]),
      ]
    }
    Error(_) -> []
  }
  svg.svg(
    [
      viewutil.sa("viewBox", "0 0 120 " <> mathx.fmt2(height)),
      class("activation-graph"),
    ],
    list.flatten([
      [
        svg.line([fa("x1", 0.0), fa("y1", zero_y), fa("x2", 120.0), fa("y2", zero_y), class("graph-axis")]),
        svg.line([fa("x1", 60.0), fa("y1", 0.0), fa("x2", 60.0), fa("y2", height), class("graph-axis")]),
        svg.polyline([viewutil.sa("points", curve), class("graph-curve")]),
      ],
      mark_els,
    ]),
  )
}

fn graph_range(kind: activation.Activation) -> #(Float, Float) {
  case kind {
    activation.Sigmoid -> #(0.0, 1.0)
    activation.Tanh -> #(-1.1, 1.1)
    activation.Relu -> #(-0.2, 4.0)
    activation.LeakyRelu -> #(-0.6, 4.0)
    activation.Linear -> #(-4.0, 4.0)
  }
}

// ---------------------------------------------------------------------------
// Small shared builders
// ---------------------------------------------------------------------------

fn kicker(text: String) -> Element(Msg) {
  html.div([class("insp-kicker")], [html.text(text)])
}

fn section(title: String) -> Element(Msg) {
  html.h4([class("insp-head")], [html.text(title)])
}

fn concept_link(label: String, c: model.Concept) -> Element(Msg) {
  html.button(
    [class("insp-link"), event.on_click(model.Select(model.SelConcept(c)))],
    [html.text(label)],
  )
}

fn stat_row(label: String, value: String) -> Element(Msg) {
  html.div([class("stat-row")], [
    html.span([class("stat-label")], [html.text(label)]),
    html.span([class("stat-value")], [html.text(value)]),
  ])
}

fn value_badge(label: String, value: String, color: String) -> Element(Msg) {
  html.div([class("value-badge")], [
    html.span([class("badge-label")], [html.text(label)]),
    html.span([class("badge-value"), style("color", color)], [html.text(value)]),
  ])
}

fn update_arrow(old: Float, new: Float) -> Element(Msg) {
  html.div([class("update-arrow")], [
    html.span([class("ua-old")], [html.text(signed(old))]),
    html.span([class("ua-sep")], [html.text("→")]),
    html.span([class("ua-new")], [html.text(signed(new))]),
  ])
}

fn expansion(weights: List(Float), a_prev: List(Float), bias: Float) -> String {
  let terms =
    list.map2(weights, a_prev, fn(w, a) {
      "(" <> signed(w) <> ")(" <> mathx.fmt2(a) <> ")"
    })
  string.join(terms, " + ") <> " + (" <> signed(bias) <> ")"
}

// ---------------------------------------------------------------------------
// Value lookups
// ---------------------------------------------------------------------------

fn column_value(m: Model, col: Int, idx: Int) -> Float {
  util.at_or(util.at_or(m.trace.columns, col, []), idx, 0.0)
}

fn column_value_list(m: Model, col: Int) -> List(Float) {
  util.at_or(m.trace.columns, col, [])
}

fn layer_value(rows: List(List(Float)), l: Int, idx: Int) -> Float {
  util.at_or(util.at_or(rows, l, []), idx, 0.0)
}

fn first_or(xs: List(Float), default: Float) -> Float {
  case xs {
    [x, ..] -> x
    [] -> default
  }
}

fn subscript(n: Int) -> String {
  int.to_string(n)
}

fn max1(n: Int) -> Int {
  case n < 1 {
    True -> 1
    False -> n
  }
}

fn ignore_x(_x: List(Float)) -> Element(Msg) {
  element.none()
}
