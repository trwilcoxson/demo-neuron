//// Small numerical helpers.
////
//// Gleam's standard library deliberately keeps `gleam/float` tiny, so the
//// transcendental functions a neural network needs (`exp`, `ln`, `tanh`) are
//// pulled in from JavaScript through a thin FFI shim. Everything here is pure
//// and total for the inputs the simulation produces.

import gleam/float
import gleam/int
import gleam/list

@external(javascript, "./mathx_ffi.mjs", "exp")
pub fn exp(x: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "ln")
pub fn ln(x: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "tanh")
pub fn tanh(x: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "sqrt")
pub fn sqrt(x: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "absf")
pub fn abs(x: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "powf")
pub fn pow(base: Float, exponent: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "sinf")
pub fn sin(x: Float) -> Float

@external(javascript, "./mathx_ffi.mjs", "cosf")
pub fn cos(x: Float) -> Float

/// Format a float for display, rounded to `places` decimals with trailing
/// zeros trimmed. Handled in JS so we get consistent `toFixed` rounding.
@external(javascript, "./mathx_ffi.mjs", "format")
pub fn format(x: Float, places: Int) -> String

/// Convenience: two-decimal formatting, the app's default precision.
pub fn fmt2(x: Float) -> String {
  format(x, 2)
}

/// Three-decimal formatting for gradients and other small quantities.
pub fn fmt3(x: Float) -> String {
  format(x, 3)
}

/// Clamp a float into the inclusive range [lo, hi].
pub fn clamp(x: Float, lo: Float, hi: Float) -> Float {
  case x <. lo, x >. hi {
    True, _ -> lo
    _, True -> hi
    _, _ -> x
  }
}

/// Linear interpolation between a and b by t in [0, 1].
pub fn lerp(a: Float, b: Float, t: Float) -> Float {
  a +. { b -. a } *. t
}

/// Sum of a list of floats.
pub fn sum(xs: List(Float)) -> Float {
  list.fold(xs, 0.0, float.add)
}

/// Mean of a list of floats (0.0 for the empty list).
pub fn mean(xs: List(Float)) -> Float {
  case list.length(xs) {
    0 -> 0.0
    n -> sum(xs) /. int.to_float(n)
  }
}

/// Dot product of two equal-length vectors. Extra elements in the longer
/// vector are ignored, matching `list.map2` semantics.
pub fn dot(a: List(Float), b: List(Float)) -> Float {
  list.map2(a, b, fn(x, y) { x *. y })
  |> sum
}
