//// A tiny, deterministic pseudo-random number generator.
////
//// We avoid the platform RNG so that "reset with the same seed" reproduces the
//// exact same network every time — invaluable when teaching, because you can
//// point at a weight and re-run the same trajectory. This is a 32-bit
//// Lehmer / MINSTD linear congruential generator, which is more than random
//// enough for weight initialisation and dataset jitter.

import gleam/float
import gleam/int
import gleam/list
import mathx

pub type Rng {
  Rng(state: Int)
}

const modulus = 2_147_483_647

const multiplier = 48_271

/// Build a generator from an arbitrary integer seed.
pub fn new(seed: Int) -> Rng {
  // Keep the state in (0, modulus) so the recurrence never collapses to zero.
  let s = int.absolute_value(seed) % modulus
  let s = case s {
    0 -> 1
    _ -> s
  }
  Rng(s)
}

/// Advance the generator, returning a float in [0, 1) and the next state.
pub fn next_float(rng: Rng) -> #(Float, Rng) {
  let next = multiplier * rng.state % modulus
  let value = int.to_float(next) /. int.to_float(modulus)
  #(value, Rng(next))
}

/// A float uniformly distributed in [lo, hi).
pub fn uniform(rng: Rng, lo: Float, hi: Float) -> #(Float, Rng) {
  let #(u, rng) = next_float(rng)
  #(mathx.lerp(lo, hi, u), rng)
}

/// An approximately standard-normal sample via the Box–Muller transform.
pub fn gaussian(rng: Rng) -> #(Float, Rng) {
  let #(u1, rng) = next_float(rng)
  let #(u2, rng) = next_float(rng)
  // Nudge u1 away from 0 so ln stays finite.
  let u1 = case u1 <. 0.000001 {
    True -> 0.000001
    False -> u1
  }
  let radius = mathx.sqrt(-2.0 *. mathx.ln(u1))
  let z = radius *. mathx.cos(2.0 *. 3.141592653589793 *. u2)
  #(z, rng)
}

/// A non-negative integer strictly less than `n` (n must be ≥ 1).
pub fn int_below(rng: Rng, n: Int) -> #(Int, Rng) {
  let #(u, rng) = next_float(rng)
  let i = float.truncate(u *. int.to_float(n))
  #(int.min(i, n - 1), rng)
}

/// A uniform random permutation of a list (Fisher–Yates, O(n²) on lists but n
/// is small here). Used to reshuffle the training order each epoch.
pub fn shuffle(items: List(a), rng: Rng) -> #(List(a), Rng) {
  do_shuffle(items, rng, [])
}

fn do_shuffle(items: List(a), rng: Rng, acc: List(a)) -> #(List(a), Rng) {
  case items {
    [] -> #(list.reverse(acc), rng)
    _ -> {
      let n = list.length(items)
      let #(i, rng) = int_below(rng, n)
      let #(picked, rest) = remove_at(items, i)
      do_shuffle(rest, rng, [picked, ..acc])
    }
  }
}

fn remove_at(items: List(a), i: Int) -> #(a, List(a)) {
  let before = list.take(items, i)
  let after = list.drop(items, i)
  case after {
    [head, ..tail] -> #(head, list.append(before, tail))
    // Unreachable: i < list.length(items) by construction.
    [] -> {
      let assert [head, ..tail] = items
      #(head, tail)
    }
  }
}
