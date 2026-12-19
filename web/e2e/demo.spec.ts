import { expect, test, type Page } from "@playwright/test";

// The playground's answers come from the Rust library as WebAssembly. These
// are the same values the Rust tests check (src/matrix.rs), so a wrong build
// or a broken bridge shows up here.
type M = number[][];
type MX = { engine: { det(a: M): number; inverse(a: M): M | null; rref(a: M): M; rank(a: M): number; trace(a: M): number; transpose(a: M): M; mul(a: M, b: M): M; mulVec(a: M, v: number[]): number[] } };
const mx = <T>(page: Page, f: (e: MX["engine"]) => T) =>
  page.evaluate((src) => new Function("e", `return (${src})(e)`)((globalThis as unknown as { mx: MX }).mx.engine), f.toString()) as Promise<T>;
const round = (m: M) => m.map((r) => r.map((v) => Math.round(v * 1e4) / 1e4 + 0));

test.beforeEach(async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error" && !/fonts\.(googleapis|gstatic)/.test(m.text())) errors.push(m.text()); });
  (page as unknown as { errors: string[] }).errors = errors;
  await page.goto("demo/");
  await expect(page.locator("body")).toHaveAttribute("data-ready", "true");
});
test.afterEach(async ({ page }) => { expect((page as unknown as { errors: string[] }).errors).toEqual([]); });

test("the WebAssembly library gives the known answers", async ({ page }) => {
  expect(await mx(page, (e) => e.det([[2, 0, 0], [0, 2, 0], [0, 0, 2]]))).toBe(8);
  expect(await mx(page, (e) => e.det([[8, 5, -2, 4], [4, 2.5, 20, 4], [8, 5, 1, 4], [28, -4, 17, 1]]))).toBeCloseTo(1032, 2);
  expect(round((await mx(page, (e) => e.inverse([[4, 7], [2, 6]])))!)).toEqual([[0.6, -0.7], [-0.2, 0.4]]);
  expect(await mx(page, (e) => e.inverse([[1, 2], [2, 4]]))).toBeNull();
  expect(round(await mx(page, (e) => e.rref([[8, 5, -2], [4, 7, 20], [7, 6, 1], [21, 18, 7]])))).toEqual([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]);
  expect(await mx(page, (e) => e.rank([[1, 2, 0, 0], [2, 4, 0, 0], [-1, 2, 1, 1]]))).toBe(2);
  expect(await mx(page, (e) => e.trace([[-2, -8, 4], [1, -23, 4], [0, 6, 4]]))).toBe(-21);
  expect(await mx(page, (e) => e.transpose([[1, 2, 3], [4, 5, 6]]))).toEqual([[1, 4], [2, 5], [3, 6]]);
  expect(await mx(page, (e) => e.mul([[3, -5], [6, 8]], [[2, 1], [4, 2]]))).toEqual([[-14, -7], [44, 22]]);
  expect(await mx(page, (e) => e.mulVec([[2, -2], [-2, 2]], [4, 2]))).toEqual([4, -4]);
});

test("picking an operation shows its answer and a shareable link @mobile", async ({ page }) => {
  await page.getByRole("button", { name: "A⁻¹", exact: true }).click();
  const cell = (r: number, c: number) => page.getByRole("textbox", { name: `A row ${r} column ${c}`, exact: true });
  await cell(1, 1).fill("4"); await cell(1, 2).fill("7"); await cell(2, 1).fill("2"); await cell(2, 2).fill("6");
  await expect(page.locator("body")).toHaveAttribute("data-result", JSON.stringify([["0.6", "-0.7"], ["-0.2", "0.4"]]));
  await expect(page.locator("#result .mat span")).toHaveCount(4);
  expect(page.url()).toContain("op=inverse&a=4,7;2,6");

  await page.getByRole("button", { name: "det A", exact: true }).click();
  await expect(page.locator("#result")).toHaveText("10");
  await expect(page.locator("#note")).toContainText("area 10");
});

test("a singular matrix has no inverse", async ({ page }) => {
  await page.goto("demo/#op=inverse&a=1,2;2,4");
  await page.reload();
  await expect(page.locator("#result")).toHaveText("no inverse");
  await expect(page.locator("#note")).toContainText("singular");
});

test("A × B takes B's rows from A's columns", async ({ page }) => {
  await page.goto("demo/#op=mul&a=1,2,3;4,5,6&b=1,0;0,1;1,1");
  await page.reload();
  await expect(page.locator("#b-card")).toBeVisible();
  await expect(page.locator("#b input")).toHaveCount(6);
  await expect(page.locator("body")).toHaveAttribute("data-result", JSON.stringify([["4", "5"], ["10", "11"]]));
});

test("dragging î changes A and the determinant @mobile", async ({ page }) => {
  await page.goto("demo/#op=det&a=1,0;0,1");
  await page.reload();
  const canvas = page.locator("#plane");
  await canvas.scrollIntoViewIfNeeded();
  const box = (await canvas.boundingBox())!;
  const px = Math.min(box.width, box.height) / 6, cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  await page.mouse.move(cx + px, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 1.5 * px, cy, { steps: 4 });
  await page.mouse.move(cx + 2 * px, cy, { steps: 4 });
  await page.mouse.up();
  await expect(page.locator("#result")).toHaveText("2");
  expect(page.url()).toContain("a=2,0;0,1");

  // far-out columns zoom the view out (here to 12 units: the far corner is at (11, 8)) so the tips stay reachable
  await page.goto("demo/#op=det&a=4,7;2,6");
  await page.reload();
  await expect(page.locator("#result")).toHaveText("10");
  await canvas.scrollIntoViewIfNeeded();
  const b2 = (await canvas.boundingBox())!;
  const u = Math.min(b2.width, b2.height) / 24, x0 = b2.x + b2.width / 2, y0 = b2.y + b2.height / 2;
  await page.mouse.move(x0 + 7 * u, y0 - 6 * u);
  await page.mouse.down();
  await page.mouse.move(x0 + 8 * u, y0 - 6 * u, { steps: 6 });
  await page.mouse.up();
  await expect.poll(() => page.url()).toContain("a=4,8;2,6");
  await expect(page.locator("#result")).toHaveText("8");
});

test("version stamp", async ({ request }) => {
  const v = await (await request.get("demo/version.json")).json();
  expect(v.sha).toMatch(/^[0-9a-f]{7,40}$/);
  if (process.env.EXPECT_SHA) expect(v.sha).toBe(process.env.EXPECT_SHA);
});
