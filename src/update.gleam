//// The Lustre reducer: maps each message to a new model and any side effect.
//// The only side effect in the whole app is scheduling the next animation
//// frame while training is running.

import gleam/int
import gleam/list
import lustre/effect.{type Effect}
import model.{type Model, type Msg}
import raf

const max_neurons = 10

const min_neurons = 1

const max_hidden_layers = 4

const default_new_layer = 5

pub fn update(m: Model, msg: Msg) -> #(Model, Effect(Msg)) {
  case msg {
    model.Tick(t) -> tick(m, t)

    model.TogglePlay -> {
      let running = !m.running
      let m = model.Model(..m, running: running)
      // Kick the frame loop when starting; it self-sustains from there.
      case running {
        True -> #(m, raf_tick())
        False -> #(m, effect.none())
      }
    }

    model.StepOnce -> #(
      model.single_step(model.Model(..m, running: False)),
      effect.none(),
    )

    model.Reset -> #(
      model.rebuild(model.Model(..m, running: False, step_count: 0)),
      effect.none(),
    )

    model.Reseed -> #(
      model.rebuild(model.Model(..m, running: False, seed: m.seed + 7)),
      effect.none(),
    )

    model.SetLearningRate(lr) -> #(
      model.Model(..m, lr: lr),
      effect.none(),
    )

    model.SetSpeed(s) -> #(model.Model(..m, speed: s), effect.none())

    model.SetDataset(d) -> #(
      model.rebuild(model.Model(..m, dataset: d, running: False)),
      effect.none(),
    )

    model.SetLoss(l) -> #(
      model.Model(..m, loss_kind: l)
        |> model.recompute_spotlight
        |> model.recompute_metrics,
      effect.none(),
    )

    model.SetHiddenActivation(a) -> #(
      model.rebuild(model.Model(..m, hidden_act: a, running: False)),
      effect.none(),
    )

    model.AddNeuron(layer) -> arch(m, update_at(m.hidden, layer, fn(n) {
      int.min(n + 1, max_neurons)
    }))

    model.RemoveNeuron(layer) -> arch(m, update_at(m.hidden, layer, fn(n) {
      int.max(n - 1, min_neurons)
    }))

    model.AddLayer ->
      case list.length(m.hidden) < max_hidden_layers {
        True -> arch(m, list.append(m.hidden, [default_new_layer]))
        False -> #(m, effect.none())
      }

    model.RemoveLayer ->
      case m.hidden {
        [] -> #(m, effect.none())
        _ -> arch(m, list.take(m.hidden, list.length(m.hidden) - 1))
      }

    model.Select(sel) -> #(select(m, sel), effect.none())

    model.ToggleHelp -> #(
      model.Model(..m, show_help: !m.show_help),
      effect.none(),
    )

    model.ToggleMath -> #(
      model.Model(..m, math_overlay: !m.math_overlay),
      effect.none(),
    )

    model.NoOp -> #(m, effect.none())
  }
}

fn tick(m: Model, t: Float) -> #(Model, Effect(Msg)) {
  case m.running {
    False -> #(model.Model(..m, time: t), effect.none())
    True -> {
      let frame = m.frame + 1
      let m = model.Model(..model.train_frame(m), frame: frame, time: t)
      // Throttle the expensive derived views so 60fps stays smooth.
      let m = case frame % 4 == 0 {
        True -> model.recompute_grid(m)
        False -> m
      }
      let m = case frame % 8 == 0 {
        True -> model.recompute_metrics(m)
        False -> m
      }
      #(m, raf_tick())
    }
  }
}

fn arch(m: Model, hidden: List(Int)) -> #(Model, Effect(Msg)) {
  #(
    model.rebuild(model.Model(..m, hidden: hidden, running: False)),
    effect.none(),
  )
}

fn select(m: Model, sel: model.Selected) -> Model {
  case sel {
    // Selecting a data point spotlights it so the network shows it flowing.
    model.SelDataPoint(i) ->
      model.Model(..m, selected: sel, spotlight: i)
      |> model.recompute_spotlight
    _ -> model.Model(..m, selected: sel)
  }
}

fn raf_tick() -> Effect(Msg) {
  raf.tick(model.Tick)
}

fn update_at(xs: List(Int), i: Int, f: fn(Int) -> Int) -> List(Int) {
  list.index_map(xs, fn(x, idx) {
    case idx == i {
      True -> f(x)
      False -> x
    }
  })
}
