// Math helpers not present in Gleam's standard library.
// The whole app targets JavaScript, so we lean on the host's Math object.

export function exp(x) {
  return Math.exp(x);
}

export function ln(x) {
  // Guard against log(0) producing -Infinity, which would poison the network.
  return Math.log(Math.max(x, 1e-12));
}

export function tanh(x) {
  return Math.tanh(x);
}

export function sqrt(x) {
  return Math.sqrt(Math.max(x, 0));
}

export function absf(x) {
  return Math.abs(x);
}

export function powf(base, exponent) {
  return Math.pow(base, exponent);
}

export function sinf(x) {
  return Math.sin(x);
}

export function cosf(x) {
  return Math.cos(x);
}

// Round a float to a fixed number of decimal places and return it as a string,
// trimming pointless trailing zeros so the UI reads cleanly.
export function format(x, places) {
  if (!isFinite(x)) return String(x);
  const fixed = x.toFixed(places);
  // Trim trailing zeros but keep at least one decimal digit for clarity.
  return fixed.replace(/(\.\d*?)0+$/, "$1").replace(/\.$/, "");
}
