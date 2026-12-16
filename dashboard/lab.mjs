// A local service simulator. No wallet, blockchain write path, exchange or payment API.
import {
  existsSync,
  mkdirSync,
  readFileSync,
  writeFileSync,
  renameSync,
  rmSync,
  createReadStream,
} from "node:fs";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { randomUUID } from "node:crypto";
import { join, resolve } from "node:path";
const run = promisify(execFile);
const rates = { replay: 10, weights: 500, training: 1000 };
export function quote(events, now = Date.now()) {
  const used = events
    .filter((e) => e.at > now - 86400000 && e.at <= now && e.change < 0)
    .reduce((v, e) => v - e.change, 0);
  return { used, mills: 10 + Math.min(10, Math.floor(used / 1000)) };
}
export function createLab(root, folder = join(root, "work", "lab")) {
  folder = resolve(folder);
  const file = join(folder, "demo.json");
  let events = existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : [],
    busy = false;
  const state = () => ({
    balance: events.reduce((a, b) => a + b.change, 0),
    revision: events.length,
    busy,
    rates,
    ...quote(events),
    history: events.slice(-25).reverse(),
  });
  async function redeem(input) {
    if (input.action === "state") return state();
    const old = state();
    if (busy) throw Error("A local job is running.");
    if (input.revision !== old.revision || input.mills !== old.mills)
      throw Error("Quote changed. Refresh and try again.");
    const action = input.action;
    if (!["demo", "replay", "training", "weights"].includes(action))
      throw Error("Unknown service.");
    if (action !== "demo" && old.balance < rates[action])
      throw Error("Add demo credits first.");
    busy = true;
    const id = randomUUID();
    const destination = join(folder, id + ".zip");
    try {
      mkdirSync(folder, { recursive: true, mode: 0o700 });
      let change = 1000;
      let detail =
        "1,000 demo credits · £" + old.mills.toFixed(2) + " simulated";
      if (action !== "demo") {
        const { stdout } = await run(
          join(root, ".venv/bin/python"),
          [join(root, "ml/lab.py"), action, destination],
          {
            cwd: root,
            timeout: 3610000,
            maxBuffer: 32768,
            env: {
              PATH: process.env.PATH,
              HOME: process.env.HOME,
              PYTHONNOUSERSITE: "1",
              OMP_NUM_THREADS: "1",
            },
          },
        );
        const receipt = JSON.parse(stdout);
        if (
          !existsSync(destination) ||
          !Number.isFinite(receipt.seconds) ||
          receipt.seconds < 0
        )
          throw Error("Incomplete output");
        const charge =
          action === "training"
            ? Math.min(
                1000,
                Math.max(1, Math.ceil((receipt.seconds * 1000) / 3600)),
              )
            : rates[action];
        change = -charge;
        detail = receipt.detail;
      }
      const event = {
        id,
        at: Date.now(),
        action,
        change,
        detail,
        mills: old.mills,
      };
      const next = [...events, event];
      writeFileSync(file + ".tmp", JSON.stringify(next), { mode: 0o600 });
      renameSync(file + ".tmp", file);
      events = next;
    } catch {
      rmSync(destination, { force: true });
      throw Error("Local job failed. No demo credits spent.");
    } finally {
      busy = false;
    }
    return state();
  }
  async function handle(req, res, port) {
    const deny = () => res.writeHead(403).end();
    res.setHeader("Cache-Control", "no-store");
    res.setHeader("X-Content-Type-Options", "nosniff");
    const host = req.headers.host;
    if (
      !["127.0.0.1:" + port, "localhost:" + port].includes(host) ||
      req.socket.remoteAddress !== "127.0.0.1"
    )
      return deny();
    if (req.method === "GET") {
      const id = req.url.match(/^\/lab\/([a-f0-9-]{36})\.zip$/)?.[1];
      if (
        !id ||
        !events.some((e) => e.id === id && e.change < 0) ||
        req.headers["sec-fetch-site"] !== "same-origin"
      )
        return deny();
      res.setHeader("Content-Type", "application/zip");
      res.setHeader(
        "Content-Disposition",
        'attachment; filename="TradingYote-' + id + '.zip"',
      );
      createReadStream(join(folder, id + ".zip"))
        .on("error", () => res.destroy())
        .pipe(res);
      return;
    }
    if (
      req.url !== "/lab" ||
      req.method !== "POST" ||
      req.headers.origin !== "http://" + host ||
      req.headers["content-type"] !== "application/json"
    )
      return deny();
    let input;
    try {
      let payload = "";
      for await (const chunk of req) {
        payload += chunk;
        if (payload.length > 400) return deny();
      }
      input = JSON.parse(payload);
      if (!input || typeof input.action !== "string") return deny();
    } catch {
      return deny();
    }
    res.setHeader("Content-Type", "application/json");
    try {
      res.end(JSON.stringify(await redeem(input)));
    } catch (e) {
      res.writeHead(409).end(JSON.stringify({ ...state(), error: e.message }));
    }
  }
  return { handle, redeem, state };
}
