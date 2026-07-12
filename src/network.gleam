//// The neural network engine: representation, forward pass, backpropagation
//// and the gradient-descent update. Everything is pure Gleam and deterministic
//// given a seed, so a run can be replayed exactly for teaching.
////
//// Index conventions used throughout:
////   • `sizes`      : neuron count per column, input first, e.g. [2, 5, 4, 1]
////   • layer `l`    : a weight layer, 0-based, len = list.length(sizes) - 1
////   • `weights[l][j][i]` : weight into layer-l neuron `j` from previous
////                          column neuron `i`
////   • `biases[l][j]`     : bias of layer-l neuron `j`

import activation.{type Activation}
import gleam/int
import gleam/list
import loss.{type Loss}
import mathx
import prng
import util

pub type Net {
  Net(
    sizes: List(Int),
    weights: List(List(List(Float))),
    biases: List(List(Float)),
    activations: List(Activation),
  )
}

/// Everything the forward pass produces, kept so the UI can show live numbers.
pub type Trace {
  Trace(
    /// Activations for every column, input included. Length = len(sizes).
    columns: List(List(Float)),
    /// Pre-activations (weighted sums) for every weight layer.
    zs: List(List(Float)),
  )
}

/// Everything the backward pass produces.
pub type Grads {
  Grads(
    grad_w: List(List(List(Float))),
    grad_b: List(List(Float)),
    /// δ = ∂L/∂z for every neuron of every weight layer.
    deltas: List(List(Float)),
    loss: Float,
  )
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

/// Initialise a network with sensible random weights.
///
/// Weights are drawn from a Gaussian scaled by the fan-in (He initialisation
/// for ReLU-like activations, Xavier otherwise). Good initial scale keeps early
/// activations and gradients from exploding or vanishing.
pub fn init(
  sizes: List(Int),
  activations: List(Activation),
  seed: Int,
) -> Net {
  let rng = prng.new(seed)
  // Walk consecutive pairs of column sizes to build each weight layer.
  let pairs = list.zip(sizes, list.drop(sizes, 1))
  let #(weights, biases, _rng) =
    list.index_fold(pairs, #([], [], rng), fn(acc, pair, l) {
      let #(ws, bs, rng) = acc
      let #(n_in, n_out) = pair
      let act = util.at(activations, l)
      let scale = init_scale(act, n_in)
      // n_out neurons, each with n_in incoming weights.
      let #(layer_w, rng) =
        list.fold(util.indices(n_out), #([], rng), fn(inner, _j) {
          let #(rows, rng) = inner
          let #(row, rng) =
            list.fold(util.indices(n_in), #([], rng), fn(cell, _i) {
              let #(vals, rng) = cell
              let #(g, rng) = prng.gaussian(rng)
              #([g *. scale, ..vals], rng)
            })
          #([row, ..rows], rng)
        })
      // Biases start at zero — a common, stable default.
      let layer_b = list.map(util.indices(n_out), fn(_) { 0.0 })
      #(
        list.append(ws, [list.reverse(layer_w)]),
        list.append(bs, [layer_b]),
        rng,
      )
    })
  Net(sizes:, weights:, biases:, activations:)
}

fn init_scale(act: Activation, n_in: Int) -> Float {
  let n = case n_in {
    0 -> 1
    _ -> n_in
  }
  case act {
    activation.Relu | activation.LeakyRelu ->
      mathx.sqrt(2.0 /. int.to_float(n))
    _ -> mathx.sqrt(1.0 /. int.to_float(n))
  }
}

// ---------------------------------------------------------------------------
// Forward pass
// ---------------------------------------------------------------------------

/// Run an input all the way through the network, recording every intermediate
/// value. This is "forward propagation": each column's activations become the
/// next column's inputs.
pub fn forward(net: Net, input: List(Float)) -> Trace {
  let #(cols_rev, zs_rev) =
    list.index_fold(net.weights, #([input], []), fn(acc, layer_w, l) {
      let #(cols, zs) = acc
      let assert [a_prev, ..] = cols
      let layer_b = util.at(net.biases, l)
      let act = util.at(net.activations, l)
      // z_j = w_j · a_prev + b_j
      let z =
        list.map2(layer_w, layer_b, fn(w_j, b_j) {
          mathx.dot(w_j, a_prev) +. b_j
        })
      let a = list.map(z, fn(zj) { activation.apply(act, zj) })
      #([a, ..cols], [z, ..zs])
    })
  Trace(columns: list.reverse(cols_rev), zs: list.reverse(zs_rev))
}

/// Just the network's output vector for an input (convenience for grids/metrics).
pub fn predict(net: Net, input: List(Float)) -> List(Float) {
  let trace = forward(net, input)
  let assert Ok(out) = list.last(trace.columns)
  out
}

// ---------------------------------------------------------------------------
// Backward pass (backpropagation)
// ---------------------------------------------------------------------------

/// Backpropagation. Given a completed forward `trace` and the target, compute
/// the gradient of the loss with respect to every weight and bias by applying
/// the chain rule from the output backwards.
pub fn backward(
  net: Net,
  trace: Trace,
  target: List(Float),
  loss_kind: Loss,
) -> Grads {
  let num_layers = list.length(net.weights)
  let assert Ok(output) = list.last(trace.columns)
  let assert Ok(z_out) = list.last(trace.zs)
  let act_out = util.at(net.activations, num_layers - 1)

  // δ for the output layer: (∂L/∂a) · f'(z).
  let delta_out =
    list.index_map(output, fn(a_j, j) {
      let y_j = util.at(target, j)
      let z_j = util.at(z_out, j)
      loss.d_output(loss_kind, a_j, y_j)
      *. activation.derivative(act_out, z_j)
    })

  // Propagate δ backwards through the hidden layers.
  // We iterate layer indices from second-to-last down to 0, prepending each
  // δ so `deltas` ends up in natural (front-to-back) order.
  let deltas =
    build_deltas(net, trace, num_layers - 2, [delta_out])

  // Gradients from δ and the recorded activations.
  // grad_w[l][j][i] = δ[l][j] · a_prev[i]; grad_b[l][j] = δ[l][j].
  let grad_w =
    list.index_map(deltas, fn(delta_l, l) {
      let a_prev = util.at(trace.columns, l)
      list.map(delta_l, fn(d_j) { list.map(a_prev, fn(a_i) { d_j *. a_i }) })
    })
  let grad_b = deltas

  let total_loss = loss.value(loss_kind, output, target)
  Grads(grad_w:, grad_b:, deltas:, loss: total_loss)
}

fn build_deltas(
  net: Net,
  trace: Trace,
  l: Int,
  acc: List(List(Float)),
) -> List(List(Float)) {
  case l < 0 {
    True -> acc
    False -> {
      let assert [delta_next, ..] = acc
      let weights_next = util.at(net.weights, l + 1)
      let z_l = util.at(trace.zs, l)
      let act_l = util.at(net.activations, l)
      let n_out_l = util.at(net.sizes, l + 1)
      // (Wᵀ · δ_next)_i = Σ_j weights_next[j][i] · δ_next[j]
      let delta_l =
        list.map(util.indices(n_out_l), fn(i) {
          let weighted =
            list.map2(weights_next, delta_next, fn(w_j, d_j) {
              util.at(w_j, i) *. d_j
            })
            |> mathx.sum
          let z_i = util.at(z_l, i)
          weighted *. activation.derivative(act_l, z_i)
        })
      build_deltas(net, trace, l - 1, [delta_l, ..acc])
    }
  }
}

// ---------------------------------------------------------------------------
// Update
// ---------------------------------------------------------------------------

/// One gradient-descent step: move every parameter a small distance `lr`
/// downhill, i.e. against its gradient. This is the moment the network learns.
pub fn apply_grads(net: Net, grads: Grads, lr: Float) -> Net {
  let weights =
    list.map2(net.weights, grads.grad_w, fn(layer_w, layer_gw) {
      list.map2(layer_w, layer_gw, fn(w_j, gw_j) {
        list.map2(w_j, gw_j, fn(w, g) { w -. lr *. g })
      })
    })
  let biases =
    list.map2(net.biases, grads.grad_b, fn(layer_b, layer_gb) {
      list.map2(layer_b, layer_gb, fn(b, g) { b -. lr *. g })
    })
  Net(..net, weights:, biases:)
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

/// Average loss over a dataset of (input, target) pairs.
pub fn dataset_loss(
  net: Net,
  data: List(#(List(Float), List(Float))),
  loss_kind: Loss,
) -> Float {
  case data {
    [] -> 0.0
    _ -> {
      let total =
        list.fold(data, 0.0, fn(sum, sample) {
          let #(x, y) = sample
          sum +. loss.value(loss_kind, predict(net, x), y)
        })
      total /. int.to_float(list.length(data))
    }
  }
}

/// Fraction of examples classified correctly (output rounded at 0.5 vs target).
pub fn accuracy(
  net: Net,
  data: List(#(List(Float), List(Float))),
) -> Float {
  case data {
    [] -> 0.0
    _ -> {
      let correct =
        list.fold(data, 0, fn(count, sample) {
          let #(x, y) = sample
          let pred = predict(net, x)
          case everything_true(list.map2(pred, y, matches)) {
            True -> count + 1
            False -> count
          }
        })
      int.to_float(correct) /. int.to_float(list.length(data))
    }
  }
}

fn matches(p: Float, y: Float) -> Bool {
  let predicted = case p >=. 0.5 {
    True -> 1.0
    False -> 0.0
  }
  predicted == y
}

fn everything_true(bs: List(Bool)) -> Bool {
  list.fold(bs, True, fn(acc, b) { acc && b })
}

/// Total number of trainable parameters (weights + biases).
pub fn param_count(net: Net) -> Int {
  let w =
    list.fold(net.weights, 0, fn(sum, layer) {
      list.fold(layer, sum, fn(s, row) { s + list.length(row) })
    })
  let b = list.fold(net.biases, 0, fn(sum, layer) { sum + list.length(layer) })
  w + b
}
