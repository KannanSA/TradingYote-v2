import { chromium } from "playwright";
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
const chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({
  executablePath: existsSync(chrome) ? chrome : undefined,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 960 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(5000);
  await page.goto("http://127.0.0.1:3210/");
  await page.getByRole("button", { name: "Backtest", exact: true }).click();
  const link = await page
    .getByRole("link", { name: /Forward test/ })
    .getAttribute("href");
  assert.equal(link, "/forward.html");
  for (const url of [
    new URL(link, page.url()).href,
    ...process.argv.slice(2).map((f) => pathToFileURL(resolve(f)).href),
  ]) {
    await page.goto(url);
    await page.locator("#models tr").last().waitFor();
    assert.equal(await page.locator("#models tr").count(), 5);
    assert.equal(await page.locator("#past tr").count(), 2);
    assert.equal(await page.locator("#compRows tr").count(), 8);
    assert.equal(await page.locator("#shadowRows tr").count(), 2);
    assert.equal(await page.locator("#cashAudit tr").count(), 7);
    const text = (id) => page.locator("#" + id).textContent();
    assert.equal(
      await text("feed"),
      url.startsWith("http") ? "Watching" : "Saved snapshot",
    );
    assert.equal(await text("result"), "Review pending");
    assert.equal(await page.locator("#votes tr").count(), 3);
    assert.equal((await text("hash")).length, 64);
    if (await page.locator("#chartPanel").isVisible()) {
      await page.locator("#chart").hover();
      assert(await page.locator("#tooltip").isVisible());
    }
    await page.locator('[data-cost="stress"]').click();
    assert.match(await text("costText"), /0.15%/);
    await page.locator('[data-cost="base"]').click();
    for (const rule of ["breadth", "recovery", "reserve"]) {
      await page.locator('[data-rule="' + rule + '"]').click();
      assert.equal(
        await page
          .locator('[data-rule="' + rule + '"]')
          .getAttribute("aria-pressed"),
        "true",
      );
      const baseRow = await text("compRows");
      await page.locator('[data-recost="stress"]').click();
      assert.notEqual(await text("compRows"), baseRow);
      await page.locator('[data-recost="base"]').click();
      assert.equal(await text("compRows"), baseRow);
    }
    await page.locator("#compare summary").click();
    assert(await page.locator("#cashAudit").isVisible());
    await page.locator("#compare summary").click();
    for (const width of [320, 375, 640, 1280]) {
      await page.setViewportSize({ width, height: 960 });
      await page.mouse.move(0, 0);
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= window.innerWidth,
        ),
      );
      if (width === 375 || width === 1280)
        await page.screenshot({
          path: resolve("../work/forward-test/screen-" + width + ".png"),
          fullPage: true,
        });
    }
    console.log(
      url,
      await text("feed"),
      await text("result"),
      await text("observed"),
      "✓",
    );
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
