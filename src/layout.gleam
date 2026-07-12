//// Geometry for the network diagram. Kept separate so the network view and any
//// mini-diagrams agree on where every neuron sits.

import gleam/int

pub const vb_w = 860.0

pub const vb_h = 560.0

const pad_x = 104.0

const pad_top = 60.0

const pad_bottom = 60.0

/// Horizontal centre of a column, spread evenly across the canvas.
pub fn col_x(n_cols: Int, col: Int) -> Float {
  case n_cols <= 1 {
    True -> vb_w /. 2.0
    False ->
      pad_x
      +. int.to_float(col)
      /. int.to_float(n_cols - 1)
      *. { vb_w -. 2.0 *. pad_x }
  }
}

/// Vertical centre of the idx-th neuron in a column of `size` neurons.
pub fn neuron_y(size: Int, idx: Int) -> Float {
  let avail = vb_h -. pad_top -. pad_bottom
  case size {
    0 -> vb_h /. 2.0
    _ ->
      pad_top +. avail *. { int.to_float(idx) +. 0.5 } /. int.to_float(size)
  }
}

/// Neuron radius, shrinking as a column gets crowded.
pub fn neuron_r(size: Int) -> Float {
  let ideal = 150.0 /. int.to_float(int.max(size, 1))
  case ideal >. 22.0, ideal <. 11.0 {
    True, _ -> 22.0
    _, True -> 11.0
    _, _ -> ideal
  }
}

pub fn header_y() -> Float {
  26.0
}
