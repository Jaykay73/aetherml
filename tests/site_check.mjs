import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const require = process.env.NODE_PATH
  ? createRequire(path.join(process.env.NODE_PATH, "package.json"))
  : createRequire(import.meta.url);
const { chromium } = require("playwright");
const AxeBuilder = require("@axe-core/playwright").default;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SITE_DIR = path.resolve(__dirname, "..", "site");
const STRICT = process.env.STRICT_SITE_AUDIT !== "0";

const MIME_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".mp4": "video/mp4",
  ".vtt": "text/vtt; charset=utf-8",
  ".xml": "application/xml; charset=utf-8",
  ".txt": "text/plain; charset=utf-8",
};

function warnOrFail(message) {
  if (STRICT) {
    throw new Error(message);
  }
  console.log(`::warning::${message}`);
}

function startStaticServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const rawPath = (req.url || "/").split("?")[0];
      const urlPath = rawPath.replace(/^\/aetherml(?=\/|$)/, "") || "/";
      const rel = urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "");
      const filePath = path.resolve(SITE_DIR, rel);
      if (!filePath.startsWith(SITE_DIR) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.statusCode = 404;
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      const contentType = MIME_TYPES[ext] || "application/octet-stream";
      const stat = fs.statSync(filePath);
      const total = stat.size;
      const range = req.headers.range;

      res.setHeader("Content-Type", contentType);
      res.setHeader("Accept-Ranges", "bytes");

      if (range) {
        const match = /^bytes=(\d*)-(\d*)$/.exec(range);
        if (!match) {
          res.statusCode = 416;
          res.setHeader("Content-Range", `bytes */${total}`);
          res.end();
          return;
        }
        const start = match[1] ? Number.parseInt(match[1], 10) : 0;
        const end = match[2] ? Math.min(Number.parseInt(match[2], 10), total - 1) : total - 1;
        if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= total) {
          res.statusCode = 416;
          res.setHeader("Content-Range", `bytes */${total}`);
          res.end();
          return;
        }
        res.statusCode = 206;
        res.setHeader("Content-Range", `bytes ${start}-${end}/${total}`);
        res.setHeader("Content-Length", end - start + 1);
        fs.createReadStream(filePath, { start, end }).pipe(res);
        return;
      }

      res.setHeader("Content-Length", total);
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({ server, baseUrl: `http://127.0.0.1:${port}` });
    });
  });
}

async function inspectPage(browser, baseUrl, pagePath, viewport, { javaScriptEnabled = true } = {}) {
  const context = await browser.newContext({ viewport, javaScriptEnabled });
  const page = await context.newPage();
  const pageErrors = [];
  const consoleErrors = [];
  const failedRequests = [];

  page.on("pageerror", (err) => pageErrors.push(err.message));
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("response", (resp) => {
    const u = resp.url();
    if (u.startsWith(baseUrl) && resp.status() >= 400) {
      failedRequests.push(`${resp.status()} ${u}`);
    }
  });

  const resp = await page.goto(`${baseUrl}/${pagePath}`, { waitUntil: "domcontentloaded" });
  assert.equal(resp.status(), 200, `Expected HTTP 200 on ${pagePath}`);
  await page.waitForTimeout(300);

  if (javaScriptEnabled) {
    assert.deepEqual(pageErrors, [], `Uncaught page errors on ${pagePath}: ${pageErrors.join("; ")}`);
    assert.deepEqual(consoleErrors, [], `Console errors on ${pagePath}: ${consoleErrors.join("; ")}`);
    assert.deepEqual(failedRequests, [], `Failed local requests on ${pagePath}: ${failedRequests.join("; ")}`);

    const missingAnchors = await page.evaluate(() => {
      return Array.from(document.querySelectorAll('a[href^="#"]'))
        .map((a) => a.getAttribute("href"))
        .filter((href) => href && href.length > 1 && !document.getElementById(href.slice(1)));
    });
    assert.deepEqual(missingAnchors, [], `Broken #anchor targets on ${pagePath}: ${missingAnchors.join(", ")}`);
  }

  return { context, page };
}

async function run() {
  const { server, baseUrl } = await startStaticServer();
  const browser = await chromium.launch({ headless: true });

  try {
    // 1. Desktop checks + axe-core WCAG 2A/2AA audit
    for (const pagePath of ["index.html", "docs.html", "open.html", "404.html"]) {
      const { context, page } = await inspectPage(browser, baseUrl, pagePath, { width: 1280, height: 900 });
      try {
        const axe = await new AxeBuilder({ page })
          .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
          .analyze();

        const critical = axe.violations.filter((v) => v.impact === "critical");
        assert.deepEqual(
          critical.map((v) => `${v.id}: ${v.help}`),
          [],
          `Critical accessibility violations on ${pagePath}`
        );

        const serious = axe.violations.filter((v) => v.impact === "serious");
        for (const v of serious) {
          warnOrFail(`${pagePath} [a11y serious] ${v.id}: ${v.help} (${v.nodes.length} nodes)`);
        }

        if (pagePath === "index.html") {
          const video = page.locator(".explainer-video");
          assert.equal(await video.isVisible(), true, "index.html should show .explainer-video");
          assert.equal(
            await video.getAttribute("poster"),
            "assets/explainer-poster.png",
            "index.html .explainer-video should use assets/explainer-poster.png poster"
          );
          for (const attr of ["autoplay", "loop", "muted", "playsinline"]) {
            assert.notEqual(
              await video.getAttribute(attr),
              null,
              `index.html .explainer-video should include ${attr}`
            );
          }
          assert.equal(await page.textContent("#code-filename"), "examples/delivery_time.py");
          await page.click('[data-tab="customer"]');
          assert.equal(await page.textContent("#code-filename"), "examples/customer_tier_onnx.py");
          assert.equal(await page.textContent("#preview-project"), "Customer tier classifier");
          await page.click('[data-tab="shapes"]');
          assert.equal(await page.textContent("#code-filename"), "examples/shapes_litert.py  (+ shapes_onnx.py)");
        }

        if (pagePath === "docs.html") {
          const toggle = page.locator("#docs-theme-toggle");
          assert.equal(await toggle.isVisible(), true, "docs.html should show #docs-theme-toggle");
          assert.equal(
            await page.evaluate(() => document.documentElement.getAttribute("data-docs-theme")),
            "light",
            "docs.html should default to light theme when prefers-color-scheme is light"
          );

          await toggle.click();
          await page.waitForTimeout(100);
          assert.equal(
            await page.evaluate(() => document.documentElement.getAttribute("data-docs-theme")),
            "dark",
            "Clicking #docs-theme-toggle should switch docs.html to dark theme"
          );
          assert.equal(
            await page.evaluate(() => localStorage.getItem("aether-docs-theme")),
            "dark",
            "docs.html should persist dark theme in localStorage"
          );

          const darkAxe = await new AxeBuilder({ page })
            .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
            .analyze();
          const darkCritical = darkAxe.violations.filter((v) => v.impact === "critical");
          assert.deepEqual(
            darkCritical.map((v) => `${v.id}: ${v.help}`),
            [],
            "Critical accessibility violations on docs.html (dark mode)"
          );
          const darkSerious = darkAxe.violations.filter((v) => v.impact === "serious");
          for (const v of darkSerious) {
            warnOrFail(`docs.html (dark mode) [a11y serious] ${v.id}: ${v.help} (${v.nodes.length} nodes)`);
          }

          await page.reload({ waitUntil: "domcontentloaded" });
          await page.waitForTimeout(150);
          assert.equal(
            await page.evaluate(() => document.documentElement.getAttribute("data-docs-theme")),
            "dark",
            "docs.html should keep dark theme after reload"
          );

          await page.click("#docs-theme-toggle");
          await page.waitForTimeout(100);
          assert.equal(
            await page.evaluate(() => document.documentElement.getAttribute("data-docs-theme")),
            "light",
            "Clicking #docs-theme-toggle again should switch docs.html back to light theme"
          );
        }
      } finally {
        await context.close();
      }
    }

    // 2. Mobile viewport checks (390x844 and 360x800 + mobile menu toggle)
    for (const vp of [
      { width: 390, height: 844 },
      { width: 360, height: 800 },
    ]) {
      for (const pagePath of ["index.html", "docs.html", "open.html", "404.html"]) {
        const { context, page } = await inspectPage(browser, baseUrl, pagePath, vp);
        try {
          const checkOverflow = async (phase) => {
            const overflow = await page.evaluate(() => ({
              docScroll: document.documentElement.scrollWidth,
              docClient: document.documentElement.clientWidth,
            }));
            if (overflow.docScroll > overflow.docClient + 1) {
              warnOrFail(
                `${pagePath} (${phase}) overflows horizontally on ${vp.width}px viewport (${overflow.docScroll} > ${overflow.docClient})`
              );
            }
          };
          await checkOverflow("closed");
          if (pagePath === "docs.html") {
            const themeToggle = page.locator("#docs-theme-toggle");
            assert.equal(await themeToggle.isVisible(), true, `Theme toggle should be visible on ${vp.width}px viewport`);
            await themeToggle.click();
            await page.waitForTimeout(100);
            assert.equal(
              await page.evaluate(() => document.documentElement.getAttribute("data-docs-theme")),
              "dark",
              `Theme toggle did not switch to dark mode on ${vp.width}px viewport`
            );
            await checkOverflow("dark-mode");
          }
          if (pagePath === "index.html" || pagePath === "docs.html") {
            const toggle = page.locator(".nav-toggle");
            if (await toggle.isVisible()) {
              await toggle.click();
              await page.waitForTimeout(100);
              assert.equal(await toggle.getAttribute("aria-expanded"), "true", `Menu toggle did not expand on ${pagePath}`);
              await checkOverflow("menu-open");
            }
          }
        } finally {
          await context.close();
        }
      }
    }

    // 3. Handoff cold load + hashchange check on open.html
    {
      const sampleHash =
        "#aether://import?url=https%3A%2F%2F192.168.1.20%3A8765%2Fbundle%2F" +
        "a".repeat(32) +
        "&pin=" +
        "b".repeat(64) +
        "&sha256=" +
        "c".repeat(64) +
        "&name=Shapes%20CNN&version=2&runtime=litert%401.4.2";

      const cold = await inspectPage(browser, baseUrl, `open.html${sampleHash}`, { width: 390, height: 844 });
      try {
        const metaText = await cold.page.textContent("#project-meta");
        assert.match(metaText, /Shapes CNN/);
        const openVisible = await cold.page.isVisible("#open-btn");
        assert.equal(openVisible, true, "open.html should show Open project CTA on valid hash");
      } finally {
        await cold.context.close();
      }

      const live = await inspectPage(browser, baseUrl, "open.html", { width: 390, height: 844 });
      try {
        await live.page.evaluate((h) => {
          window.location.hash = h;
        }, sampleHash);
        await live.page.waitForTimeout(150);
        const visibleAfterHash = await live.page.isVisible("#open-btn");
        if (!visibleAfterHash) {
          warnOrFail("open.html did not update UI on hashchange");
        }
      } finally {
        await live.context.close();
      }
    }

    // 4. Progressive enhancement check (JS disabled)
    {
      const noJs = await inspectPage(
        browser,
        baseUrl,
        "index.html",
        { width: 1280, height: 900 },
        { javaScriptEnabled: false }
      );
      try {
        const codeLen = (await noJs.page.textContent("#code-source")).trim().length;
        if (codeLen === 0) {
          warnOrFail("index.html #code-source is empty when JavaScript is disabled");
        }
      } finally {
        await noJs.context.close();
      }
    }

    console.log("site_check.mjs passed cleanly.");
  } finally {
    await browser.close();
    server.close();
  }
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
