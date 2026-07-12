//// Loss functions.
////
//// The loss measures how wrong the network's prediction is on a single
//// example. Training is nothing more than nudging every weight so as to make
//// this number smaller, so the loss is the compass the whole process steers by.

import gleam/list
import mathx

pub type Loss {
  /// Mean squared error — the average squared gap between prediction and
  /// target. Natural for regression; simple to reason about.
  MSE
  /// Binary cross-entropy — the "surprise" of the target under the predicted
  /// probability. The right choice when the output is a probability from a
  /// sigmoid, and it pairs with sigmoid to give the clean δ = a − y gradient.
  CrossEntropy
}

/// The scalar loss for one example: prediction `a` versus target `y`.
pub fn value(loss: Loss, a: List(Float), y: List(Float)) -> Float {
  case loss {
    MSE ->
      list.map2(a, y, fn(ai, yi) {
        let d = ai -. yi
        0.5 *. d *. d
      })
      |> mathx.sum
    CrossEntropy ->
      list.map2(a, y, fn(ai, yi) {
        let ai = mathx.clamp(ai, 0.000001, 0.999999)
        0.0 -. { yi *. mathx.ln(ai) +. { 1.0 -. yi } *. mathx.ln(1.0 -. ai) }
      })
      |> mathx.sum
  }
}

/// ∂L/∂a for a single output unit — the seed that backpropagation multiplies
/// by the activation's own slope to obtain δ = ∂L/∂z.
pub fn d_output(loss: Loss, a: Float, y: Float) -> Float {
  case loss {
    MSE -> a -. y
    CrossEntropy -> {
      let a = mathx.clamp(a, 0.000001, 0.999999)
      { a -. y } /. { a *. { 1.0 -. a } }
    }
  }
}

pub fn name(loss: Loss) -> String {
  case loss {
    MSE -> "Mean Squared Error"
    CrossEntropy -> "Binary Cross-Entropy"
  }
}

pub fn formula(loss: Loss) -> String {
  case loss {
    MSE -> "L = ½ · Σ (aᵢ − yᵢ)²"
    CrossEntropy -> "L = − Σ [ yᵢ·ln(aᵢ) + (1 − yᵢ)·ln(1 − aᵢ) ]"
  }
}
