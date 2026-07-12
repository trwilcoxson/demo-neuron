//// The visual language of the simulation.
////
//// Colour carries meaning here, so it lives in one place: warm teal for
//// positive / excitatory signal, rose for negative / inhibitory, and brightness
//// scaling with magnitude. Everything returns a ready-to-use CSS colour string.

import gleam/float
import gleam/int
import mathx

type Rgb {
  Rgb(r: Float, g: Float, b: Float)
}

const teal = Rgb(34.0, 211.0, 238.0)

const rose = Rgb(244.0, 114.0, 182.0)

const amber = Rgb(251.0, 191.0, 36.0)

const violet = Rgb(167.0, 139.0, 250.0)

const dark = Rgb(18.0, 24.0, 42.0)

fn lerp_rgb(a: Rgb, b: Rgb, t: Float) -> Rgb {
  let t = mathx.clamp(t, 0.0, 1.0)
  Rgb(mathx.lerp(a.r, b.r, t), mathx.lerp(a.g, b.g, t), mathx.lerp(a.b, b.b, t))
}

fn css(c: Rgb) -> String {
  "rgb("
  <> channel(c.r)
  <> ", "
  <> channel(c.g)
  <> ", "
  <> channel(c.b)
  <> ")"
}

fn rgba(c: Rgb, a: Float) -> String {
  "rgba("
  <> channel(c.r)
  <> ", "
  <> channel(c.g)
  <> ", "
  <> channel(c.b)
  <> ", "
  <> mathx.fmt2(mathx.clamp(a, 0.0, 1.0))
  <> ")"
}

fn channel(x: Float) -> String {
  int.to_string(float.round(mathx.clamp(x, 0.0, 255.0)))
}

/// Fill colour for a neuron given its activation value. Sign picks the hue,
/// magnitude drives brightness so a "firing" neuron visibly glows.
pub fn signal_fill(v: Float) -> String {
  let m = mathx.clamp(mathx.abs(v), 0.0, 1.0)
  let hue = case v >=. 0.0 {
    True -> teal
    False -> rose
  }
  css(lerp_rgb(dark, hue, 0.2 +. 0.8 *. m))
}

/// A stroke colour for the ring around a neuron.
pub fn signal_stroke(v: Float) -> String {
  case v >=. 0.0 {
    True -> rgba(teal, 0.9)
    False -> rgba(rose, 0.9)
  }
}

/// Glow strength in [0, 1] used to scale a drop-shadow / blur halo.
pub fn signal_glow(v: Float) -> Float {
  mathx.clamp(mathx.abs(v), 0.0, 1.0)
}

/// Edge colour for a weight. Positive weights read teal, negative rose.
pub fn weight_color(w: Float) -> String {
  let m = mathx.clamp(mathx.abs(w) /. 2.0, 0.0, 1.0)
  case w >=. 0.0 {
    True -> rgba(teal, 0.25 +. 0.65 *. m)
    False -> rgba(rose, 0.25 +. 0.65 *. m)
  }
}

/// A solid version of the weight colour (for legends / labels).
pub fn weight_solid(w: Float) -> String {
  case w >=. 0.0 {
    True -> css(teal)
    False -> css(rose)
  }
}

/// Gradient colour — violet, because gradients are a different *kind* of
/// quantity from signals and deserve their own hue in the mind's eye.
pub fn grad_color(g: Float) -> String {
  let m = mathx.clamp(mathx.abs(g) *. 3.0, 0.0, 1.0)
  rgba(violet, 0.3 +. 0.6 *. m)
}

/// Decision-boundary colour for a predicted probability p in [0, 1].
/// Rose marks class 0, teal marks class 1, with a calm dark valley between.
pub fn prob_color(p: Float) -> String {
  let p = mathx.clamp(p, 0.0, 1.0)
  let color = case p <. 0.5 {
    True -> lerp_rgb(rose, dark, p *. 2.0)
    False -> lerp_rgb(dark, teal, { p -. 0.5 } *. 2.0)
  }
  // Confidence (distance from 0.5) drives opacity so the boundary itself is a
  // dark seam and confident regions glow.
  let confidence = mathx.abs(p -. 0.5) *. 2.0
  rgba(color, 0.15 +. 0.5 *. confidence)
}

/// Solid class colour for a data point label (0 or 1).
pub fn label_color(label: Float) -> String {
  case label >=. 0.5 {
    True -> css(teal)
    False -> css(rose)
  }
}

pub fn amber_css() -> String {
  css(amber)
}

pub fn violet_css() -> String {
  css(violet)
}
