import assert from "node:assert/strict";
import {createRequire} from "node:module";
import {mkdir, writeFile} from "node:fs/promises";
import {resolve} from "node:path";

const base = process.env.FRB_URL || "http://127.0.0.1:8792";
const install = process.env.FRB_BROWSER_TOOLING;
const require = install ? createRequire(resolve(install, "package.json")) : createRequire(import.meta.url);
const {chromium} = require("playwright");
const {AxeBuilder} = require("@axe-core/playwright");
const artifacts = resolve(process.env.FRB_ARTIFACT_DIR || "artifacts");
const screenshots = resolve(artifacts, "screenshots");
const demos = resolve(process.env.FRB_DEMO_DIR || "artifacts/demo");
await mkdir(screenshots, {recursive: true});
await mkdir(demos, {recursive: true});
const browser = await chromium.launch({headless: true});
const desktop = await browser.newContext({viewport: {width: 1440, height: 960},
  reducedMotion: "reduce", recordVideo: {dir: demos, size: {width: 1280, height: 854}}});
const mobile = await browser.newContext({viewport: {width: 390, height: 844}, isMobile: true,
  deviceScaleFactor: 1, hasTouch: true, reducedMotion: "reduce"});
const page = await desktop.newPage();
const problems = [];
page.on("pageerror", error => problems.push(error.message));
page.on("response", response => { if (response.status() >= 400) problems.push(`${response.status()} ${new URL(response.url()).pathname}`); });
const audits = {};

async function audit(target, label) {
  const result = await new AxeBuilder({page: target}).analyze();
  audits[label] = {passes: result.passes.length,
    violations: result.violations.map(item => ({id: item.id, impact: item.impact, targets: item.nodes.map(node => node.target)}))};
  assert.deepEqual(audits[label].violations, [], `axe violations in ${label}`);
  assert.ok(await target.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `Overflow in ${label}`);
}

try {
  await page.goto(base);
  await page.getByRole("heading", {name: "Financial report", exact: true}).waitFor();
  await page.getByRole("button", {name: /^View source /}).first().waitFor();
  await audit(page, "review-desktop");
  await page.keyboard.press("Tab");
  assert.match(await page.evaluate(() => document.activeElement.textContent), /Skip to workspace/);
  await page.keyboard.press("Enter");
  assert.equal(await page.evaluate(() => document.activeElement.id), "main");
  const citation = page.getByRole("button", {name: /^View source /}).first();
  await citation.focus();
  await page.keyboard.press("Enter");
  assert.match(await page.evaluate(() => document.activeElement.id), /^source-/);
  assert.ok(await page.locator(".trace details").count());
  await page.screenshot({path: resolve(screenshots, "case-review.png"), fullPage: true});
  await page.waitForTimeout(1200);
  await page.getByRole("link", {name: "Experiments", exact: true}).click();
  await page.getByRole("heading", {name: "Experiment comparisons"}).waitFor();
  await audit(page, "experiments-desktop");
  await page.screenshot({path: resolve(screenshots, "experiments.png"), fullPage: true});
  await page.waitForTimeout(1200);
  await page.getByRole("link", {name: "Adaptation", exact: true}).click();
  await page.getByRole("heading", {name: "LoRA training and evaluation"}).waitFor();
  await audit(page, "adaptation-desktop");
  await page.screenshot({path: resolve(screenshots, "adaptation.png"), fullPage: true});
  await page.waitForTimeout(1200);
  await page.getByRole("link", {name: "Dataset", exact: true}).click();
  await page.getByRole("heading", {name: "Failure explorer"}).waitFor();
  await audit(page, "dataset-desktop");
  await page.waitForTimeout(900);
  const narrow = await mobile.newPage();
  await narrow.goto(base);
  await narrow.getByRole("heading", {name: "Financial report", exact: true}).waitFor();
  await audit(narrow, "review-mobile");
  await narrow.screenshot({path: resolve(screenshots, "mobile.png"), fullPage: true});
  await narrow.getByRole("link", {name: "Experiments", exact: true}).click();
  await audit(narrow, "experiments-mobile");
  assert.deepEqual(problems, []);
  const navigation = await page.evaluate(() => {
    const entry = performance.getEntriesByType("navigation")[0];
    return {domContentLoadedMs: entry.domContentLoadedEventEnd, loadMs: entry.loadEventEnd,
      assets: performance.getEntriesByType("resource").filter(item => new URL(item.name).pathname.startsWith("/assets/"))
        .map(item => ({path: new URL(item.name).pathname, transferBytes: item.transferSize}))};
  });
  await writeFile(resolve(artifacts, "browser.json"), JSON.stringify({browser: browser.version(), audits,
    desktop: {width: 1440, height: 960}, mobile: {width: 390, height: 844}, errors: problems, navigation}, null, 2));
  console.log(JSON.stringify({audits, navigation}));
} finally {
  const video = page.video();
  await desktop.close();
  await video?.saveAs(resolve(demos, "workbench.webm"));
  await mobile.close();
  await browser.close();
}
