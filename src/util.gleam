//// Tiny list helpers the standard library doesn't ship (index ranges and
//// positional access), kept in one place so the numeric code stays readable.

import gleam/list

/// The list `[0, 1, ..., n - 1]`. Empty when `n <= 0`.
pub fn indices(n: Int) -> List(Int) {
  do_indices(n - 1, [])
}

fn do_indices(i: Int, acc: List(Int)) -> List(Int) {
  case i < 0 {
    True -> acc
    False -> do_indices(i - 1, [i, ..acc])
  }
}

/// Positional access. Callers in this project only ever index with values they
/// just derived from the same structure, so an out-of-range index is a genuine
/// programming error — we surface it loudly rather than threading `Result`
/// through every view function.
pub fn at(xs: List(a), i: Int) -> a {
  let assert Ok(x) = xs |> list.drop(i) |> list.first
  x
}

/// Safe positional access with a fallback for the rare optional lookups.
pub fn at_or(xs: List(a), i: Int, default: a) -> a {
  case xs |> list.drop(i) |> list.first {
    Ok(x) -> x
    Error(_) -> default
  }
}

/// The transpose of a rectangular list-of-lists.
pub fn transpose(rows: List(List(a))) -> List(List(a)) {
  case rows {
    [] -> []
    [[], ..] -> []
    _ -> {
      let heads = list.map(rows, fn(r) { first_unsafe(r) })
      let tails = list.map(rows, fn(r) { list.drop(r, 1) })
      [heads, ..transpose(tails)]
    }
  }
}

fn first_unsafe(xs: List(a)) -> a {
  let assert Ok(x) = list.first(xs)
  x
}
