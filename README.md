# NeuroForge

**An interactive, teach-everything neural network playground — written in [Gleam](https://gleam.run).**

NeuroForge trains a small neural network live in your browser and lets you look
*inside* it. Signal streams forward in cyan, gradients stream backward in
violet, neurons glow with their activation, and the decision boundary reshapes
in real time as the network learns. Click **anything** — a neuron, a weight, a
bias, a layer, a data point, the loss curve — and a panel opens with a plain-
language explanation *and* the live mathematics behind it, computed from the
current example.

It is built to be both beautiful and complete: everything from the weighted sum
inside a single neuron to backpropagation, the chain rule, gradient descent, and
convergence is explained where you can see it happening.

And the maths isn't hidden behind a click: with the **live-maths overlay** on,
every neuron shows its weighted sum `z` and activation `a` right on the diagram,
and a HUD beneath the network tracks the full computation of whatever is in
focus — `z = Σ wᵢaᵢ + b`, `a = f(z)`, `δ = ∂L/∂z`, the loss — updating **every
frame** so you literally watch the numbers move as the model learns.

![NeuroForge](docs/screenshot.png)

---

## What it teaches

Every concept is a clickable panel with prose, formulas, and live numbers:

- **Forward propagation** — `z = Σ wᵢ·aᵢ + b`, then `a = f(z)`, expanded with
  the actual values flowing through the neuron you clicked.
- **Activation functions** — Sigmoid, Tanh, ReLU, Leaky ReLU, Linear, each with
  a live response curve and the current operating point marked.
- **The loss function** — binary cross-entropy and mean squared error, and what
  each rewards and punishes.
- **Backpropagation & the chain rule** — how `δ = ∂L/∂z` is carried backwards
  and turned into `∂L/∂w = δ_dest · a_source`.
- **Gradient descent** — the update rule `w ← w − η · ∂L/∂w`, shown as an actual
  old → new transition for the weight you selected.
- **The learning rate, weight initialisation, decision boundaries, epochs and
  convergence** — each with its own panel.

## Play with it

- **Watch the maths move** — toggle the live-maths overlay and see `z`, `a`,
  `δ` and the weights update on the network itself as it trains.
- **Play / Step / Reset / Randomise** the training.
- Adjust the **learning rate** and **speed**.
- Switch between five **datasets** — Two Blobs, Circle, XOR, Moons, Spiral.
- Change the **hidden activation** and **loss function**.
- **Reshape the network** — add or remove neurons and whole hidden layers and
  watch how capacity changes what it can learn.

---

## Running it

You need [Gleam](https://gleam.run/getting-started/installing/) ≥ 1.17 and
Node.js (for the esbuild bundler). Then:

```sh
./build.sh      # compile Gleam → JS and bundle into dist/
./serve.sh      # serve dist/ at http://localhost:8000
```

Or open `dist/index.html` directly — the build is fully self-contained (no CDN,
no network calls).

### npm scripts

```sh
npm install     # esbuild + playwright-core (for building/testing)
npm run build   # same as ./build.sh
npm run serve   # serve dist/
npm test        # headless browser smoke test (drives the real app)
```

---

## How it's built

The entire application — the neural network engine *and* the UI — is written in
Gleam, compiled to JavaScript, and rendered with the
[Lustre](https://hexdocs.pm/lustre/) framework (an Elm-style
model / update / view architecture). The visualisation is SVG, so every neuron
and weight is a real, clickable element; the flowing "gradient motion" is done
with CSS animations so it stays smooth independent of the training loop.

```
src/
  neuroforge.gleam     app entry — wires Lustre together
  model.gleam          state, messages, training loop, derived views
  update.gleam         the reducer (the only side effect is requestAnimationFrame)

  # engine (pure, deterministic, framework-independent)
  network.gleam        forward pass, backpropagation, gradient-descent update
  activation.gleam     activation functions and their derivatives
  loss.gleam           cross-entropy and mean-squared-error
  datasets.gleam       the five 2-D datasets
  prng.gleam           seeded RNG (reproducible initialisation + shuffling)
  mathx.gleam          exp / log / tanh via a tiny JS FFI, plus helpers

  # view
  view.gleam           top-level layout
  view_network.gleam   the animated SVG network diagram (with live z/a labels)
  view_mathhud.gleam   the live equation HUD that tracks the focused element
  view_charts.gleam    decision-boundary heat map + loss curve
  view_controls.gleam  the control panel
  inspector.gleam      the click-to-learn detail panels
  content.gleam        the teaching prose
  colors.gleam         the colour language (signal / gradient / weight)
  layout.gleam         diagram geometry

web/
  index.html           the shell
  styles.css           the design system
  entry.mjs            browser entry point
  serve.mjs            zero-dependency static server
  smoke-test.mjs       headless end-to-end test
```

The network engine is deliberately independent of the UI: `network.gleam`
implements textbook forward/backward propagation over plain lists of floats, and
is verified end-to-end by the smoke test (it trains XOR to ~100% and Circle to
~93% in a few seconds).

---

## Licence

MIT.
