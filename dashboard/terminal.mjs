import { WebSocket } from "ws";
import { createInterface, cursorTo, clearScreenDown } from "node:readline";
const input = process.stdin,
  output = process.stdout;
const cmd = process.argv.slice(2).join(" ");
const rl = cmd
  ? null
  : createInterface({ input, output, terminal: true, prompt: "yote › " });
const color = (code, s) =>
  output.isTTY ? "\x1b[" + code + "m" + s + "\x1b[0m" : s;
const n = (v, k = 2) => v.toFixed(k);
let frame,
  info = "",
  started = false,
  when = 0,
  socket,
  done = false;
function render() {
  if (cmd || !frame) return;
  const t = frame;
  const lines = [
    color(95, "¥  TRADINGYOTE   /   " + t.mode.toUpperCase()) +
      "      " +
      (Date.now() - when > 3000 || !t.connected
        ? "OFFLINE"
        : t.killed
          ? "HALTED"
          : t.enabled
            ? "RUNNING"
            : "PAUSED"),
    "Net PnL   " +
      color(t.pnl >= 0 ? 92 : 91, n(t.pnl, 4) + " USDT") +
      "    Drawdown  " +
      n(t.drawdown, 4) +
      "    Fills  " +
      t.fills,
    "",
    "Market       Mid          Inventory    P(up)     In / Out",
  ];
  for (const row of t.items)
    lines.push(
      row.name.padEnd(13) +
        n(row.mid).padEnd(13) +
        n(row.inventory, 6).padEnd(13) +
        n(100 * row.score, 1).padEnd(10) +
        row.in +
        " / " +
        row.out,
    );
  if (t.agentEnabled)
    lines.push(
      "Qwen  ·  " +
        (t.agent?.state || "scanning") +
        "  ·  " +
        ["BTC", "ETH"]
          .map(
            (asset, i) =>
              asset +
              " " +
              (t.entryMask & (1 << i) ? "eligible" : "hold") +
              " (" +
              (t.agent?.assets?.[asset]?.score ?? "—") +
              ")",
          )
          .join("   ") +
        "   Vetoed signals " +
        t.vetoes,
    );
  lines.push(
    "",
    "Latency (µs)   p50 / p99 / p99.9",
    "Decision       " + t.decision.join(" / "),
    "Inference      " + t.inference.join(" / "),
    "",
  );
  for (const f of t.recent.slice(0, 3))
    lines.push(
      new Date(f.ts).toISOString().slice(11, 19) +
        "  " +
        f.symbol +
        "  " +
        (f.qty > 0 ? "BUY " : "SELL") +
        " " +
        n(Math.abs(f.qty), 6) +
        " @ " +
        n(f.price),
    );
  lines.push(
    "",
    "ping | pause | resume | maker | taker | strict | normal | single | dual",
    "sl10 | sl20 | sl30   tp30 | tp60 | tp90  (basis points)",
    "backtest [BTCUSDT|ETHUSDT|both] | kill | quit",
    color(93, info),
  );
  cursorTo(output, 0, 0);
  clearScreenDown(output);
  output.write(lines.join("\n") + "\n");
  rl.prompt(true);
}
function finish(code = 0) {
  done = true;
  socket?.close();
  rl?.close();
  process.exitCode = code;
}
function message(s, err = false) {
  info = s;
  if (cmd) {
    console.log(s);
    finish(err ? 1 : 0);
  } else render();
}
function issue(line) {
  if (line === "quit") return finish();
  if (!socket || socket.readyState !== 1) return message("Disconnected", true);
  if (line === "status") return message(JSON.stringify(frame));
  if (line === "kill")
    return message(
      "To cancel all orders and flatten inventory, enter kill FLATTEN",
      true,
    );
  const [action, arg] = line.trim().split(/\s+/);
  if (
    ![
      "ping",
      "pause",
      "resume",
      "maker",
      "taker",
      "sl10",
      "sl20",
      "sl30",
      "tp30",
      "tp60",
      "tp90",
      "strict",
      "normal",
      "single",
      "dual",
      "backtest",
      "kill",
    ].includes(action)
  )
    return message("Unknown command", true);
  socket.send(
    JSON.stringify({
      action,
      confirm: arg,
      symbol: action === "backtest" ? arg : undefined,
    }),
  );
  info = "Requested " + action;
  if (cmd && action !== "backtest" && action !== "ping")
    message(info + " — verify with status");
}
function dial() {
  socket = new WebSocket(
    "ws://127.0.0.1:" + (process.env.PORT || 3210) + "/ws",
  );
  let ping;
  socket.on("error", () => {});
  socket.on("message", (buf) => {
    const t = JSON.parse(buf);
    if (t.type === "error") return message(t.message, true);
    if (t.type === "report")
      return message(
        "Replay " +
          t.ticks +
          " ticks | PnL " +
          n(t.pnl, 4) +
          " | DD " +
          n(t.max_drawdown, 4) +
          " | p99 " +
          t.tick_to_trade_us.p99 +
          " µs",
      );
    frame = t;
    when = Date.now();
    if (cmd && !started) {
      started = true;
      issue(cmd);
    }
    if (ping !== undefined && ping !== t.pong)
      message(
        "Pong · " +
          t.items.map((i) => i.name + " age " + i.ageMs + " ms").join(", "),
      );
    ping = t.pong;
  });
  socket.on("close", () => {
    if (done) return;
    if (cmd) return message("Gateway unavailable", true);
    info = "Reconnecting to local gateway";
    setTimeout(dial, 1200);
  });
}
if (!cmd) {
  output.write("\x1b[2JConnecting to TradingYote…");
  rl.on("line", issue);
  rl.on("SIGINT", () => finish());
  rl.on("close", () => {
    if (!done) finish();
  });
  setInterval(render, 500).unref();
} else
  setTimeout(() => {
    if (!done) message("No engine response", true);
  }, 15000).unref();
dial();
