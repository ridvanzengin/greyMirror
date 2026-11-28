// End-to-end check of the running app (backend + frontend must be up, e.g. `make dev`).
//
//   npm run e2e                               # http://localhost:5180
//   E2E_URL=http://localhost:5181 npm run e2e
//   E2E_MIC_WAV=question.wav npm run e2e      # also test the microphone with a spoken question
//
// Journey: lobby -> persona editor -> meeting -> typed question -> character speaks (avatar
// canvas changes, caption shows) -> interrupt by typing -> transcript marks the interruption ->
// leave -> History shows the meeting. Fails on any console error.
import { chromium } from "playwright";

const URL = process.env.E2E_URL ?? "http://localhost:5180";
const WAV = process.env.E2E_MIC_WAV;
const t0 = Date.now();
const step = (msg) => console.log(`  ✓ ${msg} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
const fail = (msg) => { console.error(`  ✗ ${msg}`); process.exitCode = 1; };

const args = ["--autoplay-policy=no-user-gesture-required"];
if (WAV) args.push("--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-audio-capture=${WAV}`);
const browser = await chromium.launch({ args });
const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 }, permissions: WAV ? ["microphone"] : [] })).newPage();
const errors = [];
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
page.on("pageerror", (e) => errors.push(String(e)));

try {
  console.log(`e2e against ${URL}`);
  await page.goto(URL);
  await page.getByRole("heading", { name: "Personas" }).waitFor();
  const name = (await page.locator(".persona-card h2").first().innerText()).trim();
  step(`lobby lists personas (first: ${name})`);

  await page.getByRole("button", { name: `Edit ${name}` }).click();
  await page.getByRole("heading", { name: `Edit ${name}` }).waitFor();
  await page.getByRole("button", { name: "Cancel" }).click();
  step("persona editor opens and closes");

  await page.getByRole("button", { name: "Start meeting" }).first().click();
  // the real participant tile: the avatar canvas, or the portrait while video is unavailable
  await page.locator("canvas.avatar-canvas, .tile-noimage").first().waitFor({ timeout: 30000 });
  const hasVideo = await page.locator("canvas.avatar-canvas").count() > 0;
  step(`meeting started (${hasVideo ? "video avatar" : "voice only"})`);

  const snap = () => page.evaluate(() => {
    const c = document.querySelector("canvas.avatar-canvas");
    if (!c) return 0;
    const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
    let s = 0; for (let i = 0; i < d.length; i += 4000) s += d[i]; return s;
  });

  if (WAV) {
    await page.getByRole("button", { name: "Unmute" }).click();
    await page.locator(".transcript .msg-user").first().waitFor({ timeout: 30000 });
    await page.getByRole("button", { name: "Mute" }).click();
    step(`microphone question transcribed: "${(await page.locator(".transcript .msg-user p").first().innerText()).slice(0, 60)}"`);
  } else {
    await page.getByLabel("Message").fill("Hi! Tell me in two sentences what you do.");
    await page.getByLabel("Message").press("Enter");
  }
  await page.locator(".tile-speaking").waitFor({ timeout: 30000 });
  const frames = new Set();
  for (let i = 0; i < 10; i++) { frames.add(await snap()); await page.waitForTimeout(100); }
  if (hasVideo && frames.size < 3) fail("avatar canvas did not change while speaking");
  if (!(await page.locator(".caption").count())) fail("no caption while speaking");
  step("character speaks: speaking border, caption" + (hasVideo ? `, ${frames.size} distinct canvas frames` : ""));
  await page.locator(".tile-speaking").waitFor({ state: "detached", timeout: 90000 });
  step("reply finished");

  await page.getByLabel("Message").fill("Tell me everything about onboarding flows, in detail.");
  await page.getByLabel("Message").press("Enter");
  await page.locator(".tile-speaking").waitFor({ timeout: 30000 });
  await page.waitForTimeout(1200);
  await page.getByLabel("Message").fill("Sorry to cut in, tea or coffee?");
  await page.getByLabel("Message").press("Enter");
  await page.getByText("(interrupted)").first().waitFor({ timeout: 15000 });
  await page.locator(".tile-speaking").waitFor({ timeout: 30000 });
  await page.locator(".tile-speaking").waitFor({ state: "detached", timeout: 90000 });
  step("typing over the character interrupts it; transcript marks it");

  await page.getByRole("button", { name: "Leave" }).click();
  await page.getByRole("heading", { name: "Personas" }).waitFor();
  await page.getByRole("tab", { name: "History" }).click();
  await page.getByRole("heading", { name: "History" }).waitFor();
  await page.locator(".history-transcript .msg").first().waitFor({ timeout: 10000 });
  step(`History shows the meeting (${await page.locator(".history-transcript .msg").count()} messages)`);
} catch (e) {
  fail(String(e).split("\n")[0]);
} finally {
  if (errors.length) fail(`console errors: ${errors.join(" | ")}`);
  await browser.close();
  console.log(process.exitCode ? "E2E FAILED" : "E2E PASSED");
}
