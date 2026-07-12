//// Activation functions and their derivatives.
////
//// An activation function is the source of a network's non-linearity: without
//// it, stacking layers would collapse into a single linear map. Each variant
//// here knows how to transform a pre-activation `z` into an output `a`, and how
//// to compute the local derivative da/dz that backpropagation multiplies
//// through the chain rule.

import mathx

pub type Activation {
  Sigmoid
  Tanh
  Relu
  LeakyRelu
  Linear
}

/// Apply the activation to a pre-activation value.
pub fn apply(kind: Activation, z: Float) -> Float {
  case kind {
    Sigmoid -> 1.0 /. { 1.0 +. mathx.exp(0.0 -. z) }
    Tanh -> mathx.tanh(z)
    Relu ->
      case z >. 0.0 {
        True -> z
        False -> 0.0
      }
    LeakyRelu ->
      case z >. 0.0 {
        True -> z
        False -> 0.01 *. z
      }
    Linear -> z
  }
}

/// The derivative da/dz evaluated at pre-activation `z`.
/// For sigmoid and tanh it is cheaper to express through the output `a`, so we
/// recompute `a` here to keep the call site simple.
pub fn derivative(kind: Activation, z: Float) -> Float {
  case kind {
    Sigmoid -> {
      let a = apply(Sigmoid, z)
      a *. { 1.0 -. a }
    }
    Tanh -> {
      let a = mathx.tanh(z)
      1.0 -. a *. a
    }
    Relu ->
      case z >. 0.0 {
        True -> 1.0
        False -> 0.0
      }
    LeakyRelu ->
      case z >. 0.0 {
        True -> 1.0
        False -> 0.01
      }
    Linear -> 1.0
  }
}

pub fn name(kind: Activation) -> String {
  case kind {
    Sigmoid -> "Sigmoid"
    Tanh -> "Tanh"
    Relu -> "ReLU"
    LeakyRelu -> "Leaky ReLU"
    Linear -> "Linear"
  }
}

/// A compact mathematical notation for the function, used in tooltips/panels.
pub fn formula(kind: Activation) -> String {
  case kind {
    Sigmoid -> "σ(z) = 1 / (1 + e⁻ᶻ)"
    Tanh -> "tanh(z) = (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ)"
    Relu -> "ReLU(z) = max(0, z)"
    LeakyRelu -> "LeakyReLU(z) = max(0.01·z, z)"
    Linear -> "f(z) = z"
  }
}

pub fn derivative_formula(kind: Activation) -> String {
  case kind {
    Sigmoid -> "σ'(z) = σ(z)·(1 − σ(z))"
    Tanh -> "tanh'(z) = 1 − tanh²(z)"
    Relu -> "ReLU'(z) = 1 if z > 0 else 0"
    LeakyRelu -> "LeakyReLU'(z) = 1 if z > 0 else 0.01"
    Linear -> "f'(z) = 1"
  }
}

/// A one-line intuition for what the function does to a signal.
pub fn blurb(kind: Activation) -> String {
  case kind {
    Sigmoid ->
      "Squashes any number into a smooth (0, 1) range — great for reading an output as a probability, but its gradient vanishes for large |z|."
    Tanh ->
      "Like sigmoid but centred on zero, mapping into (−1, 1). Zero-centred outputs often make the next layer learn faster."
    Relu ->
      "Passes positive values straight through and zeroes out negatives. Cheap, and it avoids vanishing gradients on the positive side — the modern default for hidden layers."
    LeakyRelu ->
      "A ReLU that lets a small trickle through for negatives, so neurons can recover instead of getting stuck permanently off (the 'dying ReLU' problem)."
    Linear ->
      "No non-linearity at all — the output is the raw weighted sum. Useful for a regression output, useless for adding representational power in a hidden layer."
  }
}

pub fn all() -> List(Activation) {
  [Sigmoid, Tanh, Relu, LeakyRelu, Linear]
}
