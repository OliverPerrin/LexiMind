import assert from "node:assert/strict";
import test from "node:test";
import { books } from "./catalog";
import {
  FEATURED_COUNT,
  FEATURED_SINCE,
  featuredBooks,
  isStory,
  teaser,
} from "./featured";
import type { Book } from "./types";

const book = (id: string, overrides: Partial<Book> = {}): Book => ({
  ...books[0],
  id,
  title: `Book ${id}`,
  authors: [`Author ${id}`],
  description: "A description.",
  coverUrl: "https://covers.openlibrary.org/b/id/1-L.jpg",
  genres: [`Genre ${id}`, "Fiction"],
  firstPublished: 2020,
  readers: 0,
  ...overrides,
});
const ids = (picks: Book[]) => picks.map((pick) => pick.id);

test("the billboard shows current stories with a cover and a description", () => {
  const featured = featuredBooks(books);
  assert.equal(featured.length, FEATURED_COUNT);
  for (const pick of featured) {
    assert.ok(isStory(pick), `${pick.title} is not a story`);
    assert.ok(pick.coverUrl, `${pick.title} has no cover`);
    assert.ok(pick.description.trim(), `${pick.title} has no description`);
    assert.ok(
      (pick.firstPublished ?? 0) >= FEATURED_SINCE,
      `${pick.title} is not current`,
    );
  }
});

test("the billboard ranks by readers and repeats no author or genre", () => {
  const featured = featuredBooks(books);
  const readers = featured.map((pick) => pick.readers ?? 0);
  assert.deepEqual(
    readers,
    [...readers].sort((a, b) => b - a),
  );
  const authors = featured.flatMap((pick) => pick.authors);
  assert.equal(new Set(authors).size, authors.length);
  const genres = featured.flatMap((pick) => pick.genres);
  assert.equal(new Set(genres).size, genres.length);
});

test("advice and reference books are not stories, whatever their readers", () => {
  assert.ok(isStory(book("OL1W", { genres: ["Romance", "Humor"] })));
  assert.ok(!isStory(book("OL2W", { genres: ["Self-help", "Psychology"] })));
  assert.ok(!isStory(book("OL3W", { genres: ["Fiction", "Biography"] })));
  assert.ok(!isStory(book("OL4W", { genres: ["Poetry"] })));
  assert.ok(!isStory(book("OL5W", { genres: [] })));
  const featured = featuredBooks([
    book("OL1W", { readers: 90000, genres: ["Self-help"] }),
    book("OL2W", { readers: 10, genres: ["Mystery"] }),
  ]);
  assert.deepEqual(ids(featured), ["OL2W", "OL1W"]);
});

test("a more popular book of an already featured kind waits its turn", () => {
  const featured = featuredBooks([
    book("OL1W", { readers: 900, genres: ["Romance"] }),
    book("OL2W", { readers: 800, genres: ["Romance", "Thriller"] }),
    book("OL3W", { readers: 10, genres: ["Mystery"] }),
  ]);
  assert.deepEqual(ids(featured), ["OL1W", "OL3W", "OL2W"]);
});

test("books without a description or a cover never reach the billboard", () => {
  const featured = featuredBooks([
    book("OL1W", { readers: 900, description: "" }),
    book("OL2W", { readers: 800, coverUrl: null }),
    book("OL3W", { readers: 10 }),
  ]);
  assert.deepEqual(ids(featured), ["OL3W"]);
});

test("a second book by a featured author gives its place to someone else", () => {
  const featured = featuredBooks([
    book("OL1W", { readers: 900, authors: ["Same Author"] }),
    book("OL2W", { readers: 800, authors: ["Same Author"] }),
    book("OL3W", { readers: 10 }),
  ]);
  assert.deepEqual(ids(featured), ["OL1W", "OL3W"]);
});

test("older stories fill the billboard when too few current ones qualify", () => {
  const featured = featuredBooks([
    book("OL1W", { readers: 5 }),
    book("OL2W", { readers: 900, firstPublished: 1813 }),
  ]);
  assert.deepEqual(ids(featured), ["OL1W", "OL2W"]);
});

test("the billboard teaser is the first paragraph as plain text", () => {
  assert.equal(
    teaser("**Before it ended, it *started* with Atlas.**\r\n\r\nMore."),
    "Before it ended, it started with Atlas.",
  );
  assert.equal(
    teaser(
      "----------\n[1]: https://example.org\nSee [the series](https://example.org) and [notes][1].",
    ),
    "See the series and notes.",
  );
  assert.equal(
    teaser("A 5*4 grid, snake_case and 2 * 3 stay as written."),
    "A 5*4 grid, snake_case and 2 * 3 stay as written.",
  );
  assert.equal(teaser(""), "");
});
