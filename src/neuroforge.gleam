//// NeuroForge — entry point.
////
//// Wires the model, update reducer, and view into a Lustre single-page
//// application and mounts it onto the `#app` element in index.html.

import lustre
import lustre/effect.{type Effect}
import model.{type Model, type Msg}
import update
import view

pub fn main() {
  let app = lustre.application(init, update.update, view.view)
  let assert Ok(_) = lustre.start(app, "#app", Nil)
  Nil
}

fn init(_flags: Nil) -> #(Model, Effect(Msg)) {
  // Training is paused at start; the animation loop is kicked by the Play
  // button, so we begin with no pending effect.
  #(model.init(), effect.none())
}
