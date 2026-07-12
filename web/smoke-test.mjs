// Headless smoke test: serve dist/, drive the app, assert it works, screenshot.
import { chromium } from "playwright-core";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(__dirname, "..", "dist");
const CHROME =
  process.env.CHROME || "/opt/pw-browsers/chromium-1194/chrome-linux/chrome";

const types = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".map": "application/json",
  ".svg": "image/svg+xml",
};

const server = http.createServer((req, res) => {
  let p = decodeURIComponent(req.url.split("?")[0]);
  if (p === "/") p = "/index.html";
  const file = path.join(root, p);
  fs.readFile(file, (err, data) => {
    if (err) {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    res.writeHead(200, { "content-type": types[path.extname(file)] || "text/plain" });
    res.end(data);
  });
});

const fail = (msg) => {
  console.error("✗ " + msg);
  process.exitCode = 1;
};
const ok = (msg) => console.log("✓ " + msg);

await new Promise((r) => server.listen(0, r));
const port = server.address().port;
const url = `http://127.0.0.1:${port}/`;

const browser = await chromium.launch({ executablePath: CHROME, headless: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

const errors = [];
page.on("console", (m) => {
  if (m.type() === "error") errors.push(m.text());
});
page.on("pageerror", (e) => errors.push(String(e)));

await page.goto(url, { waitUntil: "networkidle" });

// 1. App mounted with a network of neurons and edges.
await page.waitForSelector(".network-svg .neuron-core", { timeout: 8000 });
const neuronCount = await page.locator(".neuron-core").count();
const edgeCount = await page.locator(".edge-weight").count();
const dotCount = await page.locator(".data-dot").count();
neuronCount >= 10 ? ok(`neurons rendered: ${neuronCount}`) : fail(`too few neurons: ${neuronCount}`);
edgeCount >= 30 ? ok(`edges rendered: ${edgeCount}`) : fail(`too few edges: ${edgeCount}`);
dotCount >= 50 ? ok(`data points rendered: ${dotCount}`) : fail(`too few points: ${dotCount}`);

// 2. Training advances when Play is pressed.
const stepBefore = await page.locator(".metric-value").nth(1).innerText();
await page.getByText("Play", { exact: false }).first().click();
await page.waitForTimeout(1600);
const stepAfter = await page.locator(".metric-value").nth(1).innerText();
Number(stepAfter) > Number(stepBefore)
  ? ok(`training advanced: step ${stepBefore} → ${stepAfter}`)
  : fail(`training did not advance: ${stepBefore} → ${stepAfter}`);

// loss should be finite and the accuracy readout should exist
const lossText = await page.locator(".metric-value").nth(2).innerText();
!Number.isNaN(Number(lossText)) ? ok(`loss is a number: ${lossText}`) : fail(`loss NaN: ${lossText}`);

// 2b. The live math HUD shows the network's equations dynamically.
const hud = (await page.locator(".math-hud").innerText()).toLowerCase();
hud.includes("live example") && hud.includes("z =") && hud.includes("δ")
  ? ok("live math HUD is populated")
  : fail("math HUD wrong: " + hud.replace(/\n/g, " | ").slice(0, 100));
const zLabels = await page.locator(".neuron-z").count();
zLabels >= 5 ? ok(`on-neuron z labels rendered: ${zLabels}`) : fail(`too few z labels: ${zLabels}`);

// 3. Clicking a neuron fills the inspector with its live maths.
await page.locator(".neuron-core").nth(6).click({ force: true });
await page.waitForTimeout(300);
const inspText = (await page.locator(".insp-body").innerText()).toLowerCase();
inspText.includes("weighted sum") && inspText.includes("gradient")
  ? ok("neuron inspector shows live maths")
  : fail("neuron inspector wrong: " + inspText.slice(0, 80));

// 4. Clicking an edge shows weight details (gradient + update rule).
await page.locator(".edge-group").nth(10).click({ force: true });
await page.waitForTimeout(300);
const wText = (await page.locator(".insp-body").innerText()).toLowerCase();
wText.includes("gradient") && wText.includes("update")
  ? ok("weight inspector shows gradient + update")
  : fail("weight inspector wrong: " + wText.slice(0, 80));

// 5. Clicking a data point spotlights it.
await page.locator(".data-dot").nth(20).click({ force: true });
await page.waitForTimeout(250);
const dText = (await page.locator(".insp-body").innerText()).toLowerCase();
dText.includes("training example") && dText.includes("class")
  ? ok("data-point inspector populated")
  : fail("data-point inspector wrong: " + dText.slice(0, 80));

// 6. Concept rail navigation works.
await page.getByRole("button", { name: "Backprop" }).click();
await page.waitForTimeout(200);
const cText = await page.locator(".insp-title").innerText();
cText.toLowerCase().includes("backprop")
  ? ok("concept navigation works")
  : fail("concept nav failed: " + cText);

// 7. Architecture editing: add a neuron to the first hidden layer.
const neuronsBefore = await page.locator(".neuron-core").count();
await page.locator(".step-btn").nth(1).click(); // "+" of H1
await page.waitForTimeout(200);
const neuronsAfter = await page.locator(".neuron-core").count();
neuronsAfter === neuronsBefore + 1
  ? ok(`architecture edit works: ${neuronsBefore} → ${neuronsAfter} neurons`)
  : fail(`architecture edit failed: ${neuronsBefore} → ${neuronsAfter}`);

// 8. Loss toggle to MSE.
await page.getByRole("button", { name: "Mean sq. error" }).click();
await page.waitForTimeout(150);
ok("loss toggle executed");

// 9. Switch dataset to Spiral.
await page.getByRole("button", { name: "Spiral" }).click();
await page.waitForTimeout(400);
ok("dataset switch executed");

await page.waitForTimeout(1000);
await page.screenshot({ path: "/tmp/neuroforge.png", fullPage: false });
ok("screenshot saved");

if (errors.length) {
  console.error("--- console/page errors ---");
  errors.slice(0, 20).forEach((e) => console.error("  " + e));
  process.exitCode = 1;
} else {
  ok("no console errors");
}

await browser.close();
server.close();
console.log(process.exitCode ? "\nRESULT: FAIL" : "\nRESULT: PASS");
