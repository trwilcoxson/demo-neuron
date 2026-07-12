//// Two-dimensional toy datasets.
////
//// Every sample is a point (x, y) in roughly [-1, 1]² carrying a binary label.
//// Two input features means we can *draw* the entire input space and watch the
//// network carve it into regions — the clearest possible window onto what a
//// classifier actually learns.

import gleam/list
import mathx
import prng
import util

pub type Dataset {
  Blobs
  Circle
  Xor
  Moons
  Spiral
}

pub type Point {
  Point(x: Float, y: Float, label: Float)
}

pub fn all() -> List(Dataset) {
  [Blobs, Circle, Xor, Moons, Spiral]
}

pub fn name(d: Dataset) -> String {
  case d {
    Blobs -> "Two Blobs"
    Circle -> "Circle"
    Xor -> "XOR"
    Moons -> "Moons"
    Spiral -> "Spiral"
  }
}

pub fn blurb(d: Dataset) -> String {
  case d {
    Blobs ->
      "Two well-separated clouds. A single straight line splits them — a network with no hidden layer can already solve this."
    Circle ->
      "One class sits inside a disk, the other surrounds it. No straight line works; the network must bend its boundary into a loop."
    Xor ->
      "The classic exclusive-or: opposite corners share a class. Famously impossible for a linear model — the problem that motivated hidden layers."
    Moons ->
      "Two interleaving crescents. The boundary has to curve gracefully between them."
    Spiral ->
      "Two intertwined spirals — the hardest here. It needs enough neurons and training to wind the boundary around both arms."
  }
}

/// Generate `n` labelled points for a dataset, deterministically from `seed`.
pub fn generate(d: Dataset, n: Int, seed: Int) -> List(Point) {
  let rng = prng.new(seed)
  case d {
    Blobs -> blobs(n, rng)
    Circle -> circle(n, rng)
    Xor -> xor(n, rng)
    Moons -> moons(n, rng)
    Spiral -> spiral(n, rng)
  }
}

/// Convert points into (input, target) training pairs.
pub fn to_samples(points: List(Point)) -> List(#(List(Float), List(Float))) {
  list.map(points, fn(p) { #([p.x, p.y], [p.label]) })
}

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

fn blobs(n: Int, rng: prng.Rng) -> List(Point) {
  let #(points, _rng) =
    list.fold(util.indices(n), #([], rng), fn(acc, i) {
      let #(pts, rng) = acc
      let label = case i % 2 {
        0 -> 0.0
        _ -> 1.0
      }
      let #(cx, cy) = case label {
        0.0 -> #(-0.5, -0.5)
        _ -> #(0.5, 0.5)
      }
      let #(gx, rng) = prng.gaussian(rng)
      let #(gy, rng) = prng.gaussian(rng)
      let p = Point(cx +. gx *. 0.18, cy +. gy *. 0.18, label)
      #([p, ..pts], rng)
    })
  points
}

fn circle(n: Int, rng: prng.Rng) -> List(Point) {
  let #(points, _rng) =
    list.fold(util.indices(n), #([], rng), fn(acc, _i) {
      let #(pts, rng) = acc
      let #(x, rng) = prng.uniform(rng, -1.0, 1.0)
      let #(y, rng) = prng.uniform(rng, -1.0, 1.0)
      let r = mathx.sqrt(x *. x +. y *. y)
      // Leave a margin band unlabelled-looking by pushing borderline points out.
      let label = case r <. 0.5 {
        True -> 1.0
        False -> 0.0
      }
      #([Point(x, y, label), ..pts], rng)
    })
  points
}

fn xor(n: Int, rng: prng.Rng) -> List(Point) {
  let #(points, _rng) =
    list.fold(util.indices(n), #([], rng), fn(acc, _i) {
      let #(pts, rng) = acc
      let #(x, rng) = prng.uniform(rng, -1.0, 1.0)
      let #(y, rng) = prng.uniform(rng, -1.0, 1.0)
      // Same sign → one class, opposite sign → the other.
      let same = { x >. 0.0 } == { y >. 0.0 }
      let label = case same {
        True -> 1.0
        False -> 0.0
      }
      #([Point(x, y, label), ..pts], rng)
    })
  points
}

fn moons(n: Int, rng: prng.Rng) -> List(Point) {
  let #(points, _rng) =
    list.fold(util.indices(n), #([], rng), fn(acc, i) {
      let #(pts, rng) = acc
      let #(t, rng) = prng.uniform(rng, 0.0, 3.141592653589793)
      let #(jx, rng) = prng.gaussian(rng)
      let #(jy, rng) = prng.gaussian(rng)
      let jitter_x = jx *. 0.08
      let jitter_y = jy *. 0.08
      let p = case i % 2 {
        0 ->
          // Upper crescent.
          Point(
            mathx.cos(t) *. 0.7 +. jitter_x,
            mathx.sin(t) *. 0.7 -. 0.25 +. jitter_y,
            1.0,
          )
        _ ->
          // Lower crescent, shifted and flipped.
          Point(
            { 1.0 -. mathx.cos(t) } *. 0.7 -. 0.7 +. jitter_x,
            { 0.0 -. mathx.sin(t) } *. 0.7 +. 0.25 +. jitter_y,
            0.0,
          )
      }
      #([p, ..pts], rng)
    })
  points
}

fn spiral(n: Int, rng: prng.Rng) -> List(Point) {
  let #(points, _rng) =
    list.fold(util.indices(n), #([], rng), fn(acc, i) {
      let #(pts, rng) = acc
      let arm = i % 2
      // Parameter along the arm in [0, 1].
      let #(u, rng) = prng.uniform(rng, 0.0, 1.0)
      let radius = 0.15 +. u *. 0.85
      let angle =
        u *. 3.5 *. 3.141592653589793
        +. int_arm_offset(arm)
      let #(jx, rng) = prng.gaussian(rng)
      let #(jy, rng) = prng.gaussian(rng)
      let p =
        Point(
          radius *. mathx.cos(angle) +. jx *. 0.04,
          radius *. mathx.sin(angle) +. jy *. 0.04,
          case arm {
            0 -> 1.0
            _ -> 0.0
          },
        )
      #([p, ..pts], rng)
    })
  points
}

fn int_arm_offset(arm: Int) -> Float {
  case arm {
    0 -> 0.0
    _ -> 3.141592653589793
  }
}
