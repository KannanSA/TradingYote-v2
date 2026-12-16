import { chromium } from "playwright";
import { spawn, execFileSync } from "node:child_process";
import { once } from "node:events";
import { setTimeout as sleep } from "node:timers/promises";
import { createSocket } from "node:dgram";
import assert from "node:assert/strict";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { WebSocket } from "ws";
const port = 3297;
for (const p of [9710, 9711]) {
  const s = createSocket("udp4");
  s.bind(p, "127.0.0.1");
  await once(s, "listening");
  s.close();
}
const labDir = mkdtempSync("../work/lab-browser-");
const gateway = spawn(process.execPath, ["gateway.mjs"], {
  env: { ...process.env, PORT: port, NODE_ENV: "test", LAB_TEST_DIR: labDir },
  stdio: "inherit",
});
const engine = spawn("build/engine", ["--mode", "synthetic"], {
  cwd: "..",
  stdio: "inherit",
});
let browser;
try {
  await sleep(800);
  assert.equal(engine.exitCode, null);
  assert.equal(gateway.exitCode, null);
  const url = "http://127.0.0.1:" + port;
  const ws = new WebSocket("ws://127.0.0.1:" + port + "/ws");
  const [msg] = await once(ws, "message");
  assert.equal(JSON.parse(msg).mode, "synthetic");
  ws.send(JSON.stringify({ action: "kill" }));
  assert.equal(JSON.parse((await once(ws, "message"))[0]).type, "error");
  ws.close();
  const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  browser = await chromium.launch({
    executablePath: existsSync(chrome) ? chrome : undefined,
  });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 900 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(6000);
  await page.goto(url);
  const button = (name) => page.getByRole("button", { name, exact: true });
  await page.getByText("Synthetic · Running").waitFor();
  await page.screenshot({ path: "../work/monitor.png" });
  await button("Ping All Instances").click();
  await page.getByText(/Engine replied/).waitFor();
  await button("Backtest").click();
  await button("Run backtest").click();
  await page.getByText("Profit factor").waitFor();
  await page.screenshot({ path: "../work/replay.png" });
  if (await button("Binance recording").isEnabled()) {
    await button("Binance recording").click();
    await sleep(120);
    await button("Run backtest").click();
    await page.getByText("Profit factor").waitFor();
    await page.screenshot({ path: "../work/market-replay.png" });
  }
  for (const option of ["hybrid", "agreement"]) {
    await page.getByLabel("Research model").selectOption(option);
    await sleep(120);
    await button("Run backtest").click();
    await page.getByText("Profit factor").waitFor();
  }
  if (await button("1m history").isEnabled()) {
    await button("1m history").click();
    await sleep(120);
    await button("View results").click();
    await page.getByText(/Simulated balance/).waitFor();
    await page.screenshot({ path: "../work/fullhistory.png", fullPage: true });
  }
  assert.equal(
    (
      await page.request.post(url + "/lab", {
        headers: { Origin: "https://example.com" },
        data: { action: "demo" },
      })
    ).status(),
    403,
  );
  await button("YOTE").click();
  const demo = page.getByRole("button", { name: /Add 1,000 demo/ });
  await demo.waitFor();
  await page.screenshot({ path: "../work/lab-desktop.png", fullPage: true });
  await demo.click();
  await page.getByText("Local receipts").waitFor();
  await page.getByRole("button", { name: /Model weights/ }).click();
  await button("Run demo job").click();
  const link = page.getByRole("link", { name: "Download ZIP" });
  await link.waitFor();
  const download = page.waitForEvent("download");
  await link.click();
  const saved = await download;
  assert.equal(await saved.failure(), null);
  assert(
    execFileSync("unzip", ["-Z1", await saved.path()], {
      encoding: "utf-8",
    }).includes("alpha.onnx"),
  );
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "../work/lab-mobile.png", fullPage: true });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.setViewportSize({ width: 1440, height: 900 });
  await button("Plan").click();
  await page.getByText("108.6%").waitFor();
  await page.getByText("54.4%").waitFor();
  await button("Overview").click();
  await sleep(1000);
  await page.screenshot({ path: "../work/overview.png" });
  await page.setViewportSize({ width: 390, height: 844 });
  await button("Close workspace").click();
  await page.screenshot({ path: "../work/mobile.png", fullPage: true });
  await button("Controls").click();
  await page.getByLabel("Stop loss").selectOption("20");
  await sleep(500);
  assert.equal(await page.getByLabel("Stop loss").inputValue(), "20");
  await page.getByLabel("Take profit").selectOption("90");
  await sleep(500);
  assert.equal(await page.getByLabel("Take profit").inputValue(), "90");
  await page.screenshot({
    path: "../work/mobile-controls.png",
    fullPage: true,
  });
  await button("Pause strategy").click();
  await button("Resume strategy").waitFor();
  await sleep(150);
  await button("Resume strategy").click();
  await button("Pause strategy").waitFor();
  await button("Stop & flatten").click();
  await button("Cancel").click();
  await button("Stop & flatten").click();
  await button("Confirm stop").click();
  await page.getByText(/Both assets flat/).waitFor();
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  assert.deepEqual(errors, []);
  console.log(
    "WebSocket, confirmation, ping, replay, demo credits, ONNX download, desktop, mobile, pause, resume and kill passed",
  );
} finally {
  await browser?.close();
  gateway.kill();
  rmSync(labDir, { force: true, recursive: true });
  engine.kill();
}
