import { chromium } from "playwright";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { once } from "node:events";
import { WebSocket } from "ws";

const root = "http://127.0.0.1:3210/";
const socket = new WebSocket("ws://127.0.0.1:3210/ws");
const [message] = await once(socket, "message");
socket.close();
const live = JSON.parse(message);
assert.equal(live.type, "telemetry");
assert.ok(["paper", "synthetic"].includes(live.mode));
const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({
  executablePath: existsSync(chrome) ? chrome : undefined,
});
try {
  const errors = [];
  const page = await browser.newPage({ viewport: { width: 639, height: 725 } });
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(5000);
  await page.goto(root);
  await page.locator(".instrument .pair-state").first().waitFor();
  await page.locator(".mode .on").waitFor();
  assert.doesNotMatch(await page.locator(".monitor").innerText(), /IDLE/);
  await page.getByRole("button", { name: "Overview", exact: true }).click();
  if (live.mode === "paper") {
    await page.locator(".swarm-pulse").waitFor();
    assert.equal(
      await page.locator(".swarm-pulse").getAttribute("href"),
      "/bull.html",
    );
    console.log(await page.locator(".swarm-pulse").innerText());
  }
  await page.close();

  const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
  p.setDefaultTimeout(5000);
  p.on("pageerror", (e) => errors.push(e.message));
  let relay;
  const now = Date.now();
  const items = live.items.map((row) => ({
    ...row,
    inventory: 0,
    pending: false,
    ageMs: 50,
    score: 0.52,
  }));
  const evidence = {
    score: -0.45,
    publishers: 3,
    positive: 0,
    allow: false,
    social: 0,
    summary: "Test view",
  };
  const agent = {
    state: "ready",
    at: Math.floor(now / 1000) - 30,
    until: Math.floor(now / 1000) + 450,
    assets: { BTC: evidence, ETH: evidence },
    feeds: {},
    evidence: [],
    pages: 0,
    model: "Qwen",
  };
  const base = {
    ...live,
    ts: now,
    items,
    agent,
    mode: "paper",
    agentEnabled: true,
    entryMask: 0,
    enabled: true,
    killed: false,
    connected: true,
    single: true,
    fills: 0,
    recent: [],
    history: undefined,
    historyTs: undefined,
    minuteSeries: undefined,
  };
  await p.routeWebSocket("**/ws", (ws) => {
    relay = ws;
    ws.send(JSON.stringify({ ...base, ts: now - 100 }));
  });
  await p.goto(root);
  await p.locator(".pair-state").first().waitFor();
  const states = async (overrides, expected) => {
    relay.send(JSON.stringify({ ...base, ts: ++base.ts, ...overrides }));
    await p.waitForFunction(
      (exp) =>
        Array.from(
          document.querySelectorAll(".pair-state"),
          (n) => n.textContent,
        ).join("|") === exp,
      expected.join("|"),
    );
  };
  const both = (x) => [x, x];
  await states({}, both("Qwen hold"));
  assert(
    (await p.locator(".pair-detail").first().textContent()).includes(
      "0/3 sources positive",
    ),
  );
  await p.getByRole("button", { name: /Why entries are on hold/ }).click();
  await p.getByText("Local Qwen", { exact: true }).waitFor();
  await p.getByRole("button", { name: "Overview", exact: true }).click();
  await p.locator(".trace-notice").waitFor();
  for (const width of [320, 390, 639, 1280]) {
    await p.setViewportSize({ width, height: 820 });
    assert(
      await p.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
  }
  await states({ entryMask: 1 }, ["Scanning", "Qwen hold"]);
  assert.match(await p.locator(".trace-notice").innerText(), /Scanning BTC/);
  await states({ entryMask: 2 }, ["Qwen hold", "Scanning"]);
  await states({ entryMask: 3 }, both("Scanning"));
  await states({ agentEnabled: false, agent: undefined }, both("Scanning"));
  await states({ agent: undefined }, both("Reviewing"));
  await states({ agent: { ...agent, state: "expired" } }, both("Expired"));
  await states(
    { agent: { ...agent, until: Math.floor(now / 1000) - 1 } },
    both("Expired"),
  );
  await states({ agent: { ...agent, state: "unavailable" } }, both("No news"));
  await states({ items: [{ ...items[0], pending: true }, items[1]] }, [
    "Pending",
    "Waiting",
  ]);
  assert.match(await p.locator(".trace-notice").innerText(), /Order pending/);
  await states(
    { items: [{ ...items[0], inventory: 0.01 }, items[1]], single: false },
    ["Long", "Qwen hold"],
  );
  assert.match(
    await p.locator(".trace-notice").innerText(),
    /Monitoring exits/,
  );
  await states(
    { items: items.map((r) => ({ ...r, ageMs: 3150 })) },
    both("Stale"),
  );
  await states({ connected: false }, both("Offline"));
  await states({ enabled: false }, both("Paused"));
  await states({ killed: true }, both("Halted"));
  await states({}, both("Qwen hold"));
  assert.deepEqual(errors, []);
  console.log(
    "Live monitor, Qwen releases, mixed eligibility, expired reports, order states, stale connection, controls and four screen widths passed.",
  );
} finally {
  await browser.close();
}
