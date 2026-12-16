import { chromium } from "playwright";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";
const mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const browser = await chromium.launch({
  executablePath: existsSync(mac) ? mac : undefined,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1000 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  for (const url of [
    pathToFileURL(resolve("public/study.html")).href,
    process.argv[2],
  ].filter(Boolean)) {
    await page.goto(url);
    if (url.startsWith("http")) {
      await page.getByRole("button", { name: "Backtest", exact: true }).click();
      const link = page.getByRole("link", { name: /Historical study/ });
      await link.waitFor({ timeout: 6000 });
      await page.goto(new URL(await link.getAttribute("href"), url).href);
    }
    const get = (id) => page.locator("#" + id).textContent();
    assert.equal(await get("wins"), "7 / 8");
    assert.equal(await get("net"), "+1.72%");
    assert.equal(await get("high"), "+1.37%");
    await page.screenshot({ path: "../work/study/overview.png" });
    await page.locator("#plot").hover();
    assert(await page.locator("#tip").isVisible());
    await page.getByText("Simple hedge", { exact: true }).click();
    assert.equal(await get("net"), "+2.26%");
    await page.getByText("Spot trend", { exact: true }).click();
    assert.equal(await get("net"), "−5.35%".replace("−", "-"));
    await page.locator("#period").selectOption("develop");
    assert.equal(await get("net"), "+48.38%");
    await page.getByText("Funding hedge", { exact: true }).click();
    assert.equal(await get("wins"), "16 / 16");
    await page.getByText("Real-data model accuracy").click();
    assert.equal(await page.locator("#nets tr").count(), 6);
    for (const width of [320, 390, 768, 1200]) {
      await page.setViewportSize({ width, height: 844 });
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        "overflow " + width,
      );
      if (width === 390)
        await page.screenshot({
          path: "../work/study/mobile.png",
          fullPage: true,
        });
    }
    assert.deepEqual(errors, []);
    await page.setViewportSize({ width: 1440, height: 1000 });
  }
  console.log(
    "Chart controls, metrics, hover, 6 model comparisons and 4 widths passed",
  );
} finally {
  await browser.close();
}
