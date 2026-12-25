import { test, expect } from "@playwright/test";

test("search, empty state and resetting filters", async ({ page }) => {
  await page.goto("/");
  await expect(
    page.getByRole("region", { name: "Featured book" }),
  ).toBeVisible();
  const firstTitle = await page.locator(".book-card h3").first().innerText();
  const search = page.getByRole("searchbox");
  await search.fill(firstTitle);
  await search.press("Enter");
  await expect(page.locator(".book-card h3").first()).toHaveText(firstTitle);
  await search.fill("zzzxxyythisbookdoesnotexist");
  await search.press("Enter");
  await expect(
    page.getByRole("heading", { name: "No books on this path. Yet." }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Explore all books", exact: true })
    .click();
  await expect(page.locator(".book-card")).toHaveCount(16);
  const genre = page.locator(".genre-option").nth(1);
  await genre.click();
  await expect(genre).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".active-chip")).toHaveCount(1);
  await page.getByRole("button", { name: "Reset", exact: true }).click();
  await expect(page.locator(".active-chip")).toHaveCount(0);
});

test("saved books and favourites persist after reload", async ({ page }) => {
  await page.goto("/");
  const firstCard = page.locator(".book-card").first();
  const title = await firstCard.locator("h3").innerText();
  await firstCard
    .getByRole("button", { name: `Save ${title}`, exact: true })
    .click();
  await page.getByRole("button", { name: /My shelf/ }).click();
  await expect(page.locator(".book-card h3")).toHaveText(title);
  await page.reload();
  await page.getByRole("button", { name: /My shelf/ }).click();
  await expect(page.locator(".book-card h3")).toHaveText(title);
  await page
    .getByRole("button", { name: `Add ${title} to favourites`, exact: true })
    .click();
  await page.getByRole("button", { name: "Favourites 1", exact: true }).click();
  await expect(page.locator(".book-card h3")).toHaveText(title);
  await page
    .getByRole("button", { name: `View ${title}`, exact: true })
    .click();
  await page
    .getByRole("button", { name: "Hide this book from discovery", exact: true })
    .click();
  await page.getByRole("button", { name: "Hidden 1", exact: true }).click();
  await expect(page.locator(".book-card h3")).toHaveText(title);
  await page.getByRole("button", { name: "Restore", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "No books hidden away." }),
  ).toBeVisible();
});

test("book details restore keyboard focus and seed recommendations", async ({
  page,
}) => {
  await page.goto("/");
  const firstCard = page.locator(".book-card").first();
  const title = await firstCard.locator("h3").innerText();
  const opener = firstCard.getByRole("button", {
    name: `View ${title}`,
    exact: true,
  });
  await opener.click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(
    page.getByRole("dialog").getByRole("heading", { name: title, exact: true }),
  ).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(opener).toBeFocused();
  await opener.click();
  await page
    .getByRole("button", { name: "Close book details", exact: true })
    .click();
  await expect(opener).toBeFocused();
  await firstCard
    .getByRole("button", { name: `More like ${title}`, exact: true })
    .click();
  await expect(page.locator(".active-chip")).toContainText(
    `More like ${title}`,
  );
  await expect(
    page.locator(".book-card h3").filter({
      hasText: new RegExp(`^${title.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}$`),
    }),
  ).toHaveCount(0);
});

test("invalid saved state is harmless and layout fits the viewport", async ({
  page,
}) => {
  await page.addInitScript(() =>
    localStorage.setItem("leximind.reading-shelf.v1", "not-json"),
  );
  await page.goto("/");
  await expect(page.locator(".book-card")).toHaveCount(16);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= document.documentElement.clientWidth,
    ),
  ).toBe(true);
  await page.getByRole("button", { name: /My shelf/ }).click();
  await expect(
    page.getByRole("heading", { name: "A shelf full of possibilities." }),
  ).toBeVisible();
  await expect(page.locator(".storage-warning")).toContainText(
    "original data was left untouched",
  );
});

test("shareable book page has sources, related books and a real missing-page response", async ({
  page,
}) => {
  await page.goto("/");
  const title = await page.locator(".book-card h3").first().innerText();
  await page.locator(".book-card .cover-button").first().click();
  const source = await page
    .getByRole("dialog")
    .getByRole("link", { name: "View on Open Library" })
    .getAttribute("href");
  await page.getByRole("link", { name: "Open book page", exact: true }).click();
  await expect(page).toHaveURL(/\/books\/OL\d+W$/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(title);
  await expect(page).toHaveTitle(`${title} — LexiMind`);
  await expect(
    page.getByRole("link", { name: "View on Open Library" }),
  ).toHaveAttribute("href", source!);
  expect(
    await page.locator(".related-books .book-card").count(),
  ).toBeGreaterThan(0);
  await page
    .getByRole("link", { name: "Open in discovery", exact: true })
    .click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await expect(
    page.getByRole("dialog").getByRole("heading", { name: title, exact: true }),
  ).toBeVisible();
  const missing = await page.goto("/books/OL0W");
  expect(missing?.status()).toBe(404);
  await expect(
    page.getByRole("heading", { name: "This chapter is missing." }),
  ).toBeVisible();
});

test("shelf exports round-trip and imports merge without dropping unknown IDs", async ({
  page,
}) => {
  await page.goto("/");
  const card = page.locator(".book-card").first();
  const title = await card.locator("h3").innerText();
  await card
    .getByRole("button", { name: `Save ${title}`, exact: true })
    .click();
  await page.getByRole("button", { name: /My shelf/ }).click();
  await page.getByText("Back up or move your shelf", { exact: true }).click();
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export shelf", exact: true }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(
    /^leximind-shelf-\d{4}-\d{2}-\d{2}\.json$/,
  );
  const stream = await download.createReadStream();
  const chunks: Buffer[] = [];
  for await (const chunk of stream!) chunks.push(Buffer.from(chunk));
  const exported = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  expect(exported.format).toBe("leximind.reading-shelf");
  expect(exported.version).toBe(1);
  expect(exported.preferences.saved).toHaveLength(1);
  exported.preferences.saved.push("OL999999999W");
  await page
    .getByLabel("Choose a shelf export")
    .setInputFiles({
      name: "merge.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(exported)),
    });
  await expect(page.locator(".transfer-message")).toContainText(
    "Your existing shelf was kept",
  );
  await expect(page.locator(".unavailable-books summary")).toContainText(
    "1 book is outside this catalogue",
  );
  await expect(page.locator(".book-card h3")).toHaveText(title);
  const before = await page.evaluate(() =>
    localStorage.getItem("leximind.reading-shelf.v1"),
  );
  await page
    .getByLabel("Choose a shelf export")
    .setInputFiles({
      name: "invalid.json",
      mimeType: "application/json",
      buffer: Buffer.from('{"format":"leximind.reading-shelf","version":99}'),
    });
  await expect(page.locator(".transfer-error")).toContainText(
    "unsupported version",
  );
  expect(
    await page.evaluate(() =>
      localStorage.getItem("leximind.reading-shelf.v1"),
    ),
  ).toBe(before);
});

test("source subjects link into exact topic discovery and can be cleared", async ({
  page,
}) => {
  await page.goto("/");
  const total = parseInt(
    await page.getByText(/^\d+ books to get lost in$/).innerText(),
  );
  await page.locator(".book-card .cover-button").first().click();
  const topic = page.getByRole("dialog").locator(".subject-tags a").first();
  const subject = await topic.innerText();
  await topic.click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: `Remove topic ${subject}`, exact: true }),
  ).toBeVisible();
  const found = page.getByText(/^\d+ books? found$/);
  const count = parseInt(await found.innerText());
  expect(count).toBeGreaterThan(0);
  expect(count).toBeLessThan(total);
  await page
    .getByRole("button", { name: `Remove topic ${subject}`, exact: true })
    .click();
  await expect(page.locator(".active-chip")).toHaveCount(0);
  await page.goto(`/?subject=${encodeURIComponent(subject)}`);
  await expect(
    page.getByRole("button", { name: `Remove topic ${subject}`, exact: true }),
  ).toBeVisible();
});

test("another tab's storage clear updates the active shelf", async ({
  page,
  context,
}) => {
  await page.goto("/");
  const title = await page.locator(".book-card h3").first().innerText();
  await page
    .getByRole("button", { name: `Save ${title}`, exact: true })
    .click();
  await page.getByRole("button", { name: /My shelf/ }).click();
  await expect(page.locator(".book-card h3")).toHaveText(title);
  const other = await context.newPage();
  await other.goto("/");
  await other.evaluate(() => localStorage.clear());
  await expect(
    page.getByRole("heading", { name: "A shelf full of possibilities." }),
  ).toBeVisible();
  await other.close();
});

test("modern additions retain reviewed original-publication evidence on page and dialog", async ({ page }) => {
  await page.goto("/books/OL16239762W");
  await expect(page.getByRole("heading", { name: "Gone Girl", exact: true })).toBeVisible();
  await expect(page.getByText("First published 2012", { exact: false })).toBeVisible();
  const sourceName = "Publication history: Penguin Random House";
  const sourceUrl = "https://penguinrandomhouselibrary.com/book/?isbn=9780307588364";
  await expect(page.getByRole("link", { name: sourceName })).toHaveAttribute("href", sourceUrl);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= document.documentElement.clientWidth)).toBe(true);
  await page.goto("/");
  const search = page.getByRole("searchbox");
  await search.fill("Gone Girl");
  await search.press("Enter");
  await page.getByRole("button", { name: "View Gone Girl", exact: true }).click();
  await expect(page.getByRole("dialog").getByRole("link", { name: sourceName })).toHaveAttribute("href", sourceUrl);
});

test("dark is the default theme and a choice of light persists", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await page.getByRole("button", { name: "Switch to dark mode" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
});

test("theme changes reach other tabs and the browser's toolbar colour", async ({
  page,
  context,
}) => {
  await page.goto("/");
  const other = await context.newPage();
  await other.goto("/");
  await other.getByRole("button", { name: "Switch to light mode" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await expect(page.locator('meta[name="theme-color"]')).toHaveAttribute(
    "content",
    "#f5f1e8",
  );
});

test("a hidden book leaves the billboard", async ({ page }) => {
  await page.goto("/");
  const billboard = page.getByRole("region", { name: "Featured book" });
  const picks = billboard.getByRole("button", { name: /^Feature / });
  await expect(picks).toHaveCount(5);
  const label = (await picks.first().getAttribute("aria-label"))!;
  await billboard.getByRole("button", { name: "About this book" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByRole("heading").first()).toHaveText(
    label.replace("Feature ", ""),
  );
  await dialog
    .getByRole("button", { name: "Hide this book from discovery" })
    .click();
  await page.keyboard.press("Escape");
  await expect(
    billboard.getByRole("button", { name: label, exact: true }),
  ).toHaveCount(0);
  await expect(picks).toHaveCount(5);
});

test("covers that fail before the page is interactive show the fallback", async ({
  page,
}) => {
  await page.goto("/");
  // Two retries, 1.5 s and 3 s apart, come before the fallback.
  await expect(
    page.locator(".billboard .stage-book").first().locator(".cover-fallback"),
  ).toBeVisible({ timeout: 10_000 });
});

test("selecting text and letting go outside the dialog keeps it open", async ({
  page,
  isMobile,
}) => {
  test.skip(isMobile, "There is no backdrop to release on at this size.");
  await page.goto("/");
  await page.locator(".book-card .cover-button").first().click();
  const dialog = page.getByRole("dialog");
  const box = (await dialog.getByRole("heading").first().boundingBox())!;
  await page.mouse.move(box.x + 5, box.y + 5);
  await page.mouse.down();
  await page.mouse.move(5, 5);
  await page.mouse.up();
  await expect(dialog).toBeVisible();
  await page.mouse.click(5, 5);
  await expect(dialog).toHaveCount(0);
});
