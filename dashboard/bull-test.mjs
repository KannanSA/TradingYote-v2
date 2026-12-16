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
    viewport: { width: 1250, height: 900 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(5500);
  await page.goto("http://127.0.0.1:3210/");
  await page.getByRole("button", { name: "Backtest", exact: true }).click();
  const link = await page
    .getByRole("link", { name: /Bull market lab/ })
    .getAttribute("href");
  assert.equal(link, "/bull.html");
  for (const url of [
    new URL(link, page.url()).href,
    ...process.argv.slice(2).map((f) => pathToFileURL(resolve(f)).href),
  ]) {
    await page.goto(url);
    await page.locator("#industry tr").last().waitFor();
    const text = (id) => page.locator("#" + id).textContent();
    assert.equal(
      await text("feed"),
      url.startsWith("http") ? "Watching" : "Saved snapshot",
    );
    assert.equal(await page.locator("#targets tr").count(), 4);
    assert.equal(await page.locator("#industry tr").count(), 6);
    assert.equal(await page.locator("#results tr").count(), 5);
    assert.equal(await page.locator("#bars .strategy").count(), 10);
    assert.equal(await page.locator("#error").isVisible(), false);
    await page.locator("#past summary").click();
    await page.locator("#yearly tr").last().waitFor();
    await page.locator("#past summary").click();
    const click = (k, v) =>
      page.locator("[data-" + k + '="' + v + '"]').click();
    const audit = await text("audit");
    await click("group", "fast");
    assert.notEqual(audit, await text("audit"));
    await click("group", "volPaper");
    await click("group", "fixedPaper");
    assert.match(await text("testStatus"), /Descriptive only/);
    assert(!(await text("decision")).includes("null"));
    for (const rule of ["only", "vol", "guarded", "hybrid", "annual", "full"]) {
      await click("rule", rule);
      const rows = await text("results");
      await click("cost", "stress");
      assert.notEqual(rows, await text("results"));
      assert.match(await text("costNote"), /0.15%/);
      await click("cost", "base");
      assert.equal(rows, await text("results"));
    }
    for (const width of [320, 375, 640, 1250]) {
      await page.setViewportSize({ width, height: 960 });
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
      );
      if (width === 375 || width === 1250)
        await page.screenshot({
          path: resolve("../work/forward-test/fast/screen-" + width + ".png"),
          fullPage: true,
        });
    }
    console.log(url, await text("feed"), await text("summary"));
  }
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
