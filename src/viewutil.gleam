//// Small helpers shared by the view modules: typed SVG/HTML attributes for
//// numeric values, and a couple of text conveniences.

import gleam/int
import lustre/attribute.{type Attribute, attribute}
import mathx

/// A float-valued attribute (e.g. `cx`, `r`, `stroke-width`).
pub fn fa(name: String, value: Float) -> Attribute(msg) {
  attribute(name, mathx.format(value, 3))
}

/// An int-valued attribute.
pub fn ia(name: String, value: Int) -> Attribute(msg) {
  attribute(name, int.to_string(value))
}

/// A plain string attribute.
pub fn sa(name: String, value: String) -> Attribute(msg) {
  attribute(name, value)
}

/// Render a signed float with an explicit leading sign, useful for weights and
/// gradients where the sign is the whole point.
pub fn signed(value: Float) -> String {
  case value >=. 0.0 {
    True -> "+" <> mathx.fmt3(value)
    False -> mathx.fmt3(value)
  }
}
