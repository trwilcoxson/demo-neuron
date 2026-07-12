//// The teaching text. Each concept is a title plus a list of content blocks
//// that the inspector renders. The prose aims to be simple but complete —
//// enough that someone who has never seen a neural network could read the whole
//// set of panels and come away understanding how one actually learns.

import model.{type Concept}

pub type Block {
  /// A short section heading.
  Head(String)
  /// A paragraph of explanation.
  Para(String)
  /// A highlighted mathematical expression.
  Formula(String)
  /// A callout box for intuition or a key takeaway.
  Note(String)
  /// A bulleted list.
  Bullet(List(String))
  /// A link that navigates the inspector to another concept.
  Link(String, Concept)
}

pub fn title(c: Concept) -> String {
  case c {
    model.Overview -> "Welcome to NeuroForge"
    model.ForwardProp -> "Forward Propagation"
    model.Backprop -> "Backpropagation"
    model.ChainRule -> "The Chain Rule"
    model.GradientDescent -> "Gradient Descent"
    model.Activations -> "Activation Functions"
    model.LossConcept -> "The Loss Function"
    model.LearningRate -> "The Learning Rate"
    model.WeightInit -> "Weight Initialisation"
    model.DecisionBoundary -> "The Decision Boundary"
    model.Epochs -> "Epochs & Convergence"
  }
}

pub fn blocks(c: Concept) -> List(Block) {
  case c {
    model.Overview -> overview()
    model.ForwardProp -> forward_prop()
    model.Backprop -> backprop()
    model.ChainRule -> chain_rule()
    model.GradientDescent -> gradient_descent()
    model.Activations -> activations()
    model.LossConcept -> loss_concept()
    model.LearningRate -> learning_rate()
    model.WeightInit -> weight_init()
    model.DecisionBoundary -> decision_boundary()
    model.Epochs -> epochs()
  }
}

fn overview() -> List(Block) {
  [
    Para(
      "A neural network is a function that turns inputs into outputs by passing numbers through layers of simple units called neurons. This playground shows one learning, live, from the inside.",
    ),
    Head("What you're looking at"),
    Para(
      "In the centre, circles are neurons and lines are weights. Signal flows left to right (cyan), and gradients — the corrections that drive learning — flow right to left (violet). Below, the plane shows how the network currently carves up input space, with the training data scattered on top.",
    ),
    Head("How to explore"),
    Bullet([
      "Press Play to train, or Step to advance one example at a time and watch every number change.",
      "Click any neuron, weight, layer, data point, or the loss curve — the panel here fills with an explanation and the live maths behind it.",
      "Change the dataset, activation, learning rate, or architecture in the left panel and see how learning responds.",
    ]),
    Note(
      "Everything is clickable. If you're ever unsure what a thing is, click it.",
    ),
    Head("The idea in one breath"),
    Para(
      "Guess, measure how wrong you were, and nudge every weight a little in the direction that reduces the error. Repeat thousands of times. That loop — forward, loss, backward, update — is all of deep learning.",
    ),
    Link("Start with forward propagation →", model.ForwardProp),
  ]
}

fn forward_prop() -> List(Block) {
  [
    Para(
      "Forward propagation is how the network makes a prediction. Each neuron takes the outputs of the previous layer, multiplies each by a weight, adds them up together with a bias, and squashes the result through an activation function.",
    ),
    Formula("z = w₁x₁ + w₂x₂ + … + wₙxₙ + b"),
    Formula("a = f(z)"),
    Para(
      "The weighted sum z is the neuron's raw evidence; the activation a is its response after the non-linearity f. That vector of activations becomes the input to the next layer, and the process repeats until the final layer produces the network's output.",
    ),
    Head("Why layers?"),
    Para(
      "Early layers detect simple patterns; later layers combine them into more abstract ones. Stacking lets the network build complicated shapes out of many simple bends — which is exactly what you see forming in the decision boundary below.",
    ),
    Note(
      "Click any neuron to see its own z and a computed from the current example, term by term.",
    ),
    Link("Next: how it measures error →", model.LossConcept),
  ]
}

fn loss_concept() -> List(Block) {
  [
    Para(
      "The loss is a single number that says how wrong the prediction was. Training has exactly one goal: make this number small.",
    ),
    Head("Binary cross-entropy"),
    Formula("L = −[ y·ln(a) + (1−y)·ln(1−a) ]"),
    Para(
      "When the target y is 1, the loss is −ln(a): it's near zero if the network confidently predicted 1, and shoots up towards infinity if it confidently predicted 0. Cross-entropy punishes confident mistakes hard, which is what you want from a probability.",
    ),
    Head("Mean squared error"),
    Formula("L = ½ · (a − y)²"),
    Para(
      "The simpler alternative: just the squared gap between prediction and target. Natural for regression. Try switching the loss in the controls and watch how the gradients — and the speed of learning — change.",
    ),
    Note(
      "The loss is averaged over all training points to make the curve you see at the bottom.",
    ),
    Link("Next: turning error into corrections →", model.Backprop),
  ]
}

fn backprop() -> List(Block) {
  [
    Para(
      "Backpropagation answers one question for every single weight: if I nudged you up a tiny bit, would the loss go up or down, and by how much? That answer is the gradient ∂L/∂w.",
    ),
    Head("Working backwards"),
    Para(
      "It starts at the output, where the gap between prediction and target is known, and walks backwards through the network. At each neuron it computes δ = ∂L/∂z, the sensitivity of the loss to that neuron's weighted sum.",
    ),
    Formula("δ_output = (∂L/∂a) · f′(z)"),
    Formula("δ_hidden = ( Wᵀ · δ_next ) ⊙ f′(z)"),
    Para(
      "Each hidden neuron's δ is the weighted sum of the δ's it feeds into, scaled by its own activation's slope f′(z). Then the gradient for any weight is simply the δ at its destination times the activation at its source:",
    ),
    Formula("∂L/∂w = δ_to · a_from"),
    Note(
      "Click any weight to see its gradient built from exactly these two numbers.",
    ),
    Link("The engine behind it: the chain rule →", model.ChainRule),
  ]
}

fn chain_rule() -> List(Block) {
  [
    Para(
      "Backpropagation is just the chain rule from calculus, applied efficiently. The chain rule tells you how to differentiate functions wrapped inside functions.",
    ),
    Formula("dL/dw = dL/da · da/dz · dz/dw"),
    Para(
      "The loss depends on the activation, which depends on the weighted sum, which depends on the weight. To find how the weight affects the loss, you multiply the links of that chain together.",
    ),
    Head("Why it's efficient"),
    Para(
      "A network has thousands of weights, but they share the same intermediate quantities. Backprop computes each δ once and reuses it for every weight into that neuron, so the whole gradient costs about the same as one forward pass. Computing each derivative from scratch would be astronomically slower.",
    ),
    Note(
      "The δ values stored at each neuron are the reused pieces of the chain. That reuse is the entire trick.",
    ),
    Link("Next: using the gradient to learn →", model.GradientDescent),
  ]
}

fn gradient_descent() -> List(Block) {
  [
    Para(
      "The gradient points in the direction that increases the loss fastest. To reduce the loss, we step the opposite way. That's gradient descent.",
    ),
    Formula("w ← w − η · ∂L/∂w"),
    Para(
      "Every weight and bias is moved a small distance downhill, proportional to its own gradient. η (eta) is the learning rate — the size of the step. Do this for all parameters on every example, and the whole network slides towards lower loss.",
    ),
    Head("Picture a valley"),
    Para(
      "Imagine the loss as a landscape and the network as a ball on it. The gradient is the slope under the ball; gradient descent lets the ball roll downhill towards a valley where the loss is low and the predictions are good.",
    ),
    Note(
      "This app uses stochastic gradient descent: it updates after each single example rather than the whole dataset, which is noisier but faster and often generalises better.",
    ),
    Link("How big a step? →", model.LearningRate),
  ]
}

fn learning_rate() -> List(Block) {
  [
    Para(
      "The learning rate η controls how far each weight moves per step. It is the single most important knob in training.",
    ),
    Bullet([
      "Too small: learning crawls; the loss inches down and training takes forever.",
      "Too large: steps overshoot the valley; the loss bounces around, stalls, or diverges to nonsense.",
      "Just right: steady, confident descent to a low loss.",
    ]),
    Note(
      "Drag the learning-rate slider while training and watch the loss curve's character change in real time.",
    ),
    Link("Next: where the weights start →", model.WeightInit),
  ]
}

fn weight_init() -> List(Block) {
  [
    Para(
      "Before any learning happens, the weights need starting values. They can't all be zero — then every neuron in a layer would compute the same thing and receive the same gradient, and they'd never differentiate. So we start them small and random.",
    ),
    Head("Scaling by fan-in"),
    Para(
      "If weights start too big, activations saturate and gradients vanish; too small and the signal fades to nothing across layers. The fix is to scale the random spread by the number of inputs a neuron has (its fan-in).",
    ),
    Formula("w ~ Normal(0, √(1 / n_in))   ·   √(2 / n_in) for ReLU"),
    Note(
      "Press Randomise to reseed the weights and watch a completely different learning trajectory unfold from a new starting point.",
    ),
    Link("Next: reading the result →", model.DecisionBoundary),
  ]
}

fn decision_boundary() -> List(Block) {
  [
    Para(
      "Because the inputs are two numbers, we can colour every point of the input plane by what the network would predict there. The result is the heat map below: teal where it predicts class 1, rose where it predicts class 0.",
    ),
    Head("The boundary is the frontier"),
    Para(
      "The seam between the two colours — where the prediction crosses 0.5 — is the decision boundary. A network with no hidden layer can only draw a straight boundary. Hidden layers let it bend and fold that line into curves, loops, and islands that wrap around the data.",
    ),
    Note(
      "Watch the boundary reshape as training proceeds. Try the Circle or Spiral dataset to see why straight lines aren't enough.",
    ),
    Link("Next: how long training takes →", model.Epochs),
  ]
}

fn epochs() -> List(Block) {
  [
    Para(
      "One epoch is one full pass through the training data. Networks learn over many epochs, revisiting each example again and again, each time nudging the weights a little closer to a good fit.",
    ),
    Head("Convergence"),
    Para(
      "As training proceeds the loss curve falls and then flattens — the network has converged, having found weights it can't easily improve. Harder datasets need more neurons and more epochs before the loss settles.",
    ),
    Bullet([
      "A steadily falling loss means healthy learning.",
      "A flat, high loss means the network is stuck — try more neurons, a different activation, or a larger learning rate.",
      "A loss that explodes means the learning rate is too high.",
    ]),
    Note(
      "The step counter and epoch readout track exactly how far training has come.",
    ),
    Link("Back to the overview →", model.Overview),
  ]
}

fn activations() -> List(Block) {
  [
    Para(
      "An activation function is the bend that gives a network its power. Without one, stacking layers would just be multiplying matrices — the whole network would collapse into a single straight-line map, no matter how deep.",
    ),
    Head("The common choices"),
    Bullet([
      "Sigmoid squashes into (0, 1) — a probability. Smooth, but its gradient vanishes at the extremes.",
      "Tanh is sigmoid's zero-centred cousin, mapping into (−1, 1); often trains faster in hidden layers.",
      "ReLU passes positives through and zeroes negatives. Cheap, gradient-friendly, the modern default.",
      "Leaky ReLU leaks a little for negatives so neurons don't get stuck permanently off.",
    ]),
    Note(
      "The graphs above are live: switch the hidden activation in the controls and every hidden neuron changes its response curve.",
    ),
    Link("See it feed the forward pass →", model.ForwardProp),
  ]
}
