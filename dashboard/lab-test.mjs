import assert from "node:assert/strict";
import { mkdtempSync, rmSync, existsSync, mkdirSync } from "node:fs";
import { resolve, join } from "node:path";
import { createLab, quote } from "./lab.mjs";
import { execFileSync } from "node:child_process";
const root = resolve("..");
mkdirSync(join(root, "work"), { recursive: true });
const tmp = mkdtempSync(join(root, "work/lab-test-"));
try {
  const offline = createLab(join(tmp, "missing"), join(tmp, "failure"));
  await offline.redeem({ action: "demo", revision: 0, mills: 10 });
  await assert.rejects(
    offline.redeem({ action: "weights", revision: 1, mills: 10 }),
    /No demo credits spent/,
  );
  assert.equal(offline.state().balance, 1000);
  const lab = createLab(root, tmp);
  const input = (action) => ({
    revision: lab.state().revision,
    mills: lab.state().mills,
    action,
  });
  const now = Date.now();
  assert.equal(quote([{ change: -999, at: now }]).mills, 10);
  assert.equal(quote([{ change: -2000, at: now }]).mills, 12);
  assert.equal(quote([{ change: -999999, at: now }]).mills, 20);
  assert.equal(quote([{ change: -999999, at: now - 86400000 }]).mills, 10);
  assert.equal(quote([{ change: 999999, at: now }]).mills, 10);
  await assert.rejects(lab.redeem(input("weights")), /Add demo/);
  const first = input("demo");
  await lab.redeem(first);
  await assert.rejects(lab.redeem(first), /Quote changed/);
  await assert.rejects(lab.redeem(input("invalid")), /Unknown/);
  const running = lab.redeem(input("training"));
  await assert.rejects(lab.redeem(input("training")), /running/);
  const trial = await running;
  assert(trial.balance >= 0 && trial.balance < 1000);
  await lab.redeem(input("demo"));
  for (const action of ["replay", "weights", "weights"])
    await lab.redeem(input(action));
  assert.equal(lab.state().mills, 11);
  const restored = createLab(root, tmp);
  assert.deepEqual(restored.state(), lab.state());
  for (const e of restored.state().history.filter((e) => e.change < 0)) {
    const zip = join(tmp, e.id + ".zip");
    assert(existsSync(zip));
    execFileSync("unzip", ["-t", zip]);
    console.log(e.detail, e.change);
  }
  console.log(
    "Pricing, expiry, stale quotes, insufficient funds, concurrency, persistence and all 3 local jobs passed",
  );
} finally {
  rmSync(tmp, { force: true, recursive: true });
}
