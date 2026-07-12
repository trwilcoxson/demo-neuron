// Browser glue for the animation loop.

export function request_frame(callback) {
  requestAnimationFrame((t) => callback(t));
}

export function now() {
  return performance.now();
}
