//// A Lustre effect that schedules one `requestAnimationFrame` callback and
//// dispatches a message with the frame timestamp. Re-issuing it from the
//// handler creates a self-sustaining loop; returning `effect.none` ends it.

import lustre/effect.{type Effect}

@external(javascript, "./neuroforge_ffi.mjs", "request_frame")
fn request_frame(cb: fn(Float) -> Nil) -> Nil

pub fn tick(to_msg: fn(Float) -> msg) -> Effect(msg) {
  effect.from(fn(dispatch) { request_frame(fn(t) { dispatch(to_msg(t)) }) })
}
