// Render will-it-work.html to PNG: the #card element at device scale 2, after its lines are drawn (#done).
// Needs Playwright: `npm install playwright && npx playwright install chromium`, then `node render.mjs`.
import { chromium } from "playwright";
import { fileURLToPath } from "url"; import path from "path";
const here = path.dirname(fileURLToPath(import.meta.url));
const b = await chromium.launch();
const p = await b.newPage({ deviceScaleFactor: 2, viewport: { width: 1600, height: 1600 } });
await p.goto("file://" + path.join(here, "will-it-work.html"));
await p.waitForSelector("#done", { state: "attached" });
await p.locator("#card").screenshot({ path: path.join(here, "will-it-work.png") });
await b.close();
