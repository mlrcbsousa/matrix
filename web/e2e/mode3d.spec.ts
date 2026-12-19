import { expect, test, type Locator, type Page } from "@playwright/test";

// The 3D view is an extra mode next to the plane: loaded on demand, kept in
// the share link as m=3d, and drawn from the same matrix A.

type Tint = { red: number; blue: number };

async function tint(page: Page, el: Locator): Promise<Tint> {
  const png = (await el.screenshot()).toString("base64");

  return page.evaluate(async (b64) => {
    const img = new Image();
    img.src = `data:image/png;base64,${b64}`;
    await img.decode();
    const c = Object.assign(document.createElement("canvas"), { width: 200, height: 200 });
    const g = c.getContext("2d")!;
    g.drawImage(img, 0, 0, 200, 200);
    const d = g.getImageData(0, 0, 200, 200).data;
    let red = 0, blue = 0;

    for (let i = 0; i < d.length; i += 4) {
      if (d[i] > d[i + 1] + 40 && d[i] > d[i + 2] + 40) red++;
      if (d[i + 2] > d[i] + 40 && d[i + 2] > d[i + 1] + 20) blue++;
    }

    return { red, blue };
  }, png);
}

test.beforeEach(async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error" && !/fonts\.(googleapis|gstatic)/.test(m.text())) errors.push(m.text()); });
  (page as unknown as { errors: string[] }).errors = errors;
});
test.afterEach(async ({ page }) => { expect((page as unknown as { errors: string[] }).errors).toEqual([]); });

test("the 3D button opens space and goes back to the plane @mobile", async ({ page }) => {
  await page.goto("demo/#op=det&a=2,1;1,3");
  await expect(page.locator("body")).toHaveAttribute("data-ready", "true");
  const button = page.locator("#btn3d");
  const space = page.locator("#space");

  await button.click();
  await expect(button).toHaveAttribute("aria-pressed", "true");
  await expect(space.locator("canvas")).toHaveCount(1);
  await expect(page.locator("#plane")).toBeHidden();
  await expect(page.locator("#plane-title")).toHaveText("A as a transform of space");
  await expect.poll(() => new URL(page.url()).hash).toContain("m=3d");
  await expect.poll(async () => (await tint(page, space)).blue, { timeout: 15_000 }).toBeGreaterThan(500);

  await button.click();
  await expect(button).toHaveAttribute("aria-pressed", "false");
  await expect(space.locator("canvas")).toHaveCount(0);
  await expect(page.locator("#plane")).toBeVisible();
  expect(new URL(page.url()).hash).not.toContain("m=3d");
});

test("a share link with m=3d opens space, and a flip is drawn red", async ({ page }) => {
  await page.goto("demo/#op=det&a=1,0.5,0;0,1,0;0,0.5,-1.5&m=3d");
  await expect(page.locator("body")).toHaveAttribute("data-ready", "true");
  const space = page.locator("#space");

  await expect(space.locator("canvas")).toHaveCount(1);
  await expect.poll(async () => (await tint(page, space)).red, { timeout: 15_000 }).toBeGreaterThan(500);
  expect((await tint(page, space)).blue).toBeLessThan(200);
});

test("a 4×4 A is drawn as a projective transform", async ({ page }) => {
  await page.goto("demo/#op=det&a=1,0,0,0.5;0,1,0,0;0,0,1,0;0,0,0.5,1&m=3d");
  await expect(page.locator("body")).toHaveAttribute("data-ready", "true");

  await expect(page.locator("#plane-card")).toHaveAttribute("data-on", "true");
  await expect.poll(async () => (await tint(page, page.locator("#space"))).blue, { timeout: 15_000 }).toBeGreaterThan(500);
});

test("a non-square A asks for a square one in 3D", async ({ page }) => {
  await page.goto("demo/#op=rank&a=1,2,0;0,1,1&m=3d");
  await expect(page.locator("body")).toHaveAttribute("data-ready", "true");

  await expect(page.locator("#plane-card")).toHaveAttribute("data-on", "false");
  await expect(page.locator("#plane-off")).toHaveText("Set A to a square matrix to draw it.");
  await expect(page.locator("#space")).toBeHidden();
});
