//// Application state, messages, and the pure logic that evolves the state:
//// building the network, taking training steps, and recomputing the derived
//// views (decision-boundary grid, metrics, the spotlighted sample).

import activation.{type Activation}
import datasets.{type Dataset, type Point}
import gleam/int
import gleam/list
import loss.{type Loss}
import mathx
import network.{type Grads, type Net, type Trace}
import prng
import util

/// Extent of the input space we draw and sample the boundary over.
pub const view_min = -1.25

pub const view_max = 1.25

const grid_resolution = 26

const point_count = 120

const history_cap = 200

// ---------------------------------------------------------------------------
// Selection & teaching topics
// ---------------------------------------------------------------------------

/// What the inspector is currently focused on. `col = 0` is the input column.
pub type Selected {
  Nothing
  SelNeuron(col: Int, idx: Int)
  SelWeight(layer: Int, from: Int, to: Int)
  SelBias(layer: Int, idx: Int)
  SelLayer(layer: Int)
  SelLoss
  SelDataPoint(idx: Int)
  SelConcept(topic: Concept)
}

pub type Concept {
  Overview
  ForwardProp
  Backprop
  ChainRule
  GradientDescent
  Activations
  LossConcept
  LearningRate
  WeightInit
  DecisionBoundary
  Epochs
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

pub type Msg {
  Tick(Float)
  TogglePlay
  StepOnce
  Reset
  Reseed
  SetLearningRate(Float)
  SetSpeed(Int)
  SetDataset(Dataset)
  SetLoss(Loss)
  SetHiddenActivation(Activation)
  AddNeuron(layer: Int)
  RemoveNeuron(layer: Int)
  AddLayer
  RemoveLayer
  Select(Selected)
  ToggleHelp
  ToggleMath
  NoOp
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

pub type Model {
  Model(
    net: Net,
    hidden: List(Int),
    hidden_act: Activation,
    out_act: Activation,
    loss_kind: Loss,
    dataset: Dataset,
    lr: Float,
    seed: Int,
    points: List(Point),
    samples: List(#(List(Float), List(Float))),
    /// The order in which samples are visited this epoch; reshuffled each pass.
    order: List(Int),
    running: Bool,
    step_count: Int,
    frame: Int,
    speed: Int,
    spotlight: Int,
    trace: Trace,
    grads: Grads,
    avg_loss: Float,
    acc: Float,
    loss_history: List(Float),
    grid: List(Float),
    grid_res: Int,
    grid_version: Int,
    time: Float,
    selected: Selected,
    show_help: Bool,
    /// When on, live per-neuron numbers, edge weights, and the math HUD are
    /// drawn directly on the network so the maths animates with training.
    math_overlay: Bool,
  )
}

/// Column sizes including input (2) and output (1).
pub fn sizes(model: Model) -> List(Int) {
  [2, ..list.append(model.hidden, [1])]
}

/// Per-layer activations: hidden layers share one function, output is sigmoid.
pub fn activations(model: Model) -> List(Activation) {
  list.append(
    list.map(model.hidden, fn(_) { model.hidden_act }),
    [model.out_act],
  )
}

pub fn num_layers(model: Model) -> Int {
  list.length(model.hidden) + 1
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

pub fn init() -> Model {
  let hidden = [6, 6]
  // A valid placeholder network; `rebuild` below replaces it from config.
  let base =
    Model(
      net: network.init(
        [2, 6, 6, 1],
        [activation.Tanh, activation.Tanh, activation.Sigmoid],
        1,
      ),
      hidden: hidden,
      hidden_act: activation.Tanh,
      out_act: activation.Sigmoid,
      loss_kind: loss.CrossEntropy,
      dataset: datasets.Circle,
      lr: 0.15,
      seed: 42,
      points: [],
      samples: [],
      order: [],
      running: False,
      step_count: 0,
      frame: 0,
      speed: 12,
      spotlight: 0,
      trace: network.Trace([], []),
      grads: network.Grads([], [], [], 0.0),
      avg_loss: 0.0,
      acc: 0.0,
      loss_history: [],
      grid: [],
      grid_res: grid_resolution,
      grid_version: 0,
      time: 0.0,
      selected: SelConcept(Overview),
      show_help: True,
      math_overlay: True,
    )
  rebuild(base)
}

/// Regenerate data and reinitialise the network from the current configuration.
/// Called on reset, reseed, dataset change, or architecture change.
pub fn rebuild(model: Model) -> Model {
  let points = datasets.generate(model.dataset, point_count, model.seed)
  let samples = datasets.to_samples(points)
  let net =
    network.init(sizes(model), activations(model), model.seed)
  let model =
    Model(
      ..model,
      net: net,
      points: points,
      samples: samples,
      order: util.indices(list.length(samples)),
      step_count: 0,
      spotlight: 0,
      loss_history: [],
    )
  model
  |> recompute_spotlight
  |> recompute_metrics
  |> recompute_grid
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

/// Advance training by `model.speed` stochastic gradient-descent steps, each on
/// the next sample in the (fixed-order) dataset.
pub fn train_frame(model: Model) -> Model {
  let n = list.length(model.samples)
  case n {
    0 -> model
    _ -> do_steps(model, model.speed, n)
  }
}

fn do_steps(model: Model, remaining: Int, n: Int) -> Model {
  case remaining <= 0 {
    True -> recompute_spotlight(model)
    False -> {
      let model = one_update(model, n)
      do_steps(model, remaining - 1, n)
    }
  }
}

/// Perform exactly one SGD update on the next sample in the epoch order,
/// reshuffling that order whenever a fresh epoch begins.
fn one_update(model: Model, n: Int) -> Model {
  let pos = model.step_count % n
  let model = case pos == 0 {
    True -> reshuffle(model, n)
    False -> model
  }
  let idx = util.at(model.order, pos)
  let #(x, y) = util.at(model.samples, idx)
  let trace = network.forward(model.net, x)
  let grads = network.backward(model.net, trace, y, model.loss_kind)
  let net = network.apply_grads(model.net, grads, model.lr)
  Model(
    ..model,
    net: net,
    step_count: model.step_count + 1,
    spotlight: idx,
  )
}

/// Draw a fresh random visiting order for the coming epoch. The seed folds in
/// the epoch number so it stays deterministic yet varies pass to pass.
fn reshuffle(model: Model, n: Int) -> Model {
  let epoch_no = model.step_count / n
  let rng = prng.new(model.seed * 100_003 + epoch_no + 1)
  let #(order, _rng) = prng.shuffle(util.indices(n), rng)
  Model(..model, order: order)
}

/// A single, watchable training step (used by the Step button).
pub fn single_step(model: Model) -> Model {
  let n = list.length(model.samples)
  case n {
    0 -> model
    _ ->
      one_update(model, n)
      |> recompute_spotlight
      |> recompute_metrics
      |> recompute_grid
  }
}

/// Recompute the forward trace and gradients for the currently spotlighted
/// sample against the latest weights (so the inspector shows live numbers).
pub fn recompute_spotlight(model: Model) -> Model {
  case model.samples {
    [] -> model
    _ -> {
      let idx = model.spotlight % list.length(model.samples)
      let #(x, y) = util.at(model.samples, idx)
      let trace = network.forward(model.net, x)
      let grads = network.backward(model.net, trace, y, model.loss_kind)
      Model(..model, trace: trace, grads: grads)
    }
  }
}

pub fn recompute_metrics(model: Model) -> Model {
  let avg = network.dataset_loss(model.net, model.samples, model.loss_kind)
  let acc = network.accuracy(model.net, model.samples)
  let history =
    [avg, ..list.reverse(model.loss_history)]
    |> list.take(history_cap)
    |> list.reverse
  Model(..model, avg_loss: avg, acc: acc, loss_history: history)
}

/// Sample the network across the input plane to produce the decision-boundary
/// heat field. Row-major, `grid_res * grid_res` probabilities.
pub fn recompute_grid(model: Model) -> Model {
  let res = model.grid_res
  // Sample at each cell centre so the tiles paint the plane seamlessly.
  let grid =
    list.flat_map(util.indices(res), fn(row) {
      let fy = { int.to_float(row) +. 0.5 } /. int.to_float(res)
      let y = view_min +. { view_max -. view_min } *. fy
      list.map(util.indices(res), fn(col) {
        let fx = { int.to_float(col) +. 0.5 } /. int.to_float(res)
        let x = view_min +. { view_max -. view_min } *. fx
        let out = network.predict(model.net, [x, y])
        case list.first(out) {
          Ok(p) -> p
          Error(_) -> 0.5
        }
      })
    })
  Model(..model, grid: grid, grid_version: model.grid_version + 1)
}

// ---------------------------------------------------------------------------
// Derived helpers used by views
// ---------------------------------------------------------------------------

/// Current epoch as a float (steps / dataset size).
pub fn epoch(model: Model) -> Float {
  case list.length(model.samples) {
    0 -> 0.0
    n -> int.to_float(model.step_count) /. int.to_float(n)
  }
}

pub fn epoch_string(model: Model) -> String {
  mathx.format(epoch(model), 1)
}
