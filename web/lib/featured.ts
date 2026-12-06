import type { Book } from "./types";

/** The billboard shows this many books. */
export const FEATURED_COUNT = 5;
/** "Current" means first published in this year or later. */
export const FEATURED_SINCE = 2015;

/** Genres that mark a book as a story rather than advice or reference. */
const STORY_GENRES = new Set([
  "Romance",
  "Fantasy",
  "Thriller",
  "Young adult",
  "Science fiction",
  "Mystery",
  "Horror",
  "Historical fiction",
  "Literary fiction",
  "Dystopian",
  "Adventure",
  "Children's books",
  "Fiction",
]);
const NONFICTION_GENRES = new Set([
  "Biography",
  "History",
  "Science",
  "Philosophy",
  "Essays",
  "True crime",
  "Psychology",
  "Self-help",
  "Business",
  "Cooking",
]);

/** Most readers first; ties go to the newer book, then to a stable ID order. */
export function byReaders(a: Book, b: Book): number {
  return (
    (b.readers ?? 0) - (a.readers ?? 0) ||
    (b.firstPublished ?? 0) - (a.firstPublished ?? 0) ||
    a.id.localeCompare(b.id)
  );
}

/** A story: shelved under a fiction genre and under no nonfiction one. */
export function isStory(book: Book): boolean {
  return (
    book.genres.some((genre) => STORY_GENRES.has(genre)) &&
    !book.genres.some((genre) => NONFICTION_GENRES.has(genre))
  );
}

/**
 * The billboard's picks: five different kinds of current, well-loved story.
 *
 * Rule: a story (see isStory) first published in FEATURED_SINCE or later, with
 * a cover and a description to show, ranked by Open Library readers (the
 * catalogue's `readers` count). No two picks share an author or a genre, so
 * the billboard is never five books of one kind. If too few books qualify, the
 * genre rule, then the date, then the story rule give way, in that order.
 */
export function featuredBooks(books: Book[]): Book[] {
  const ranked = books
    .filter((book) => book.coverUrl && book.description.trim())
    .sort(byReaders);
  const stories = ranked.filter(isStory);
  const current = stories.filter(
    (book) => (book.firstPublished ?? 0) >= FEATURED_SINCE,
  );
  const picks: Book[] = [];
  const authors = new Set<string>();
  const genres = new Set<string>();
  const take = (pool: Book[], distinctGenres: boolean) => {
    for (const book of pool) {
      if (picks.length >= FEATURED_COUNT) return;
      if (
        picks.includes(book) ||
        book.authors.some((author) => authors.has(author)) ||
        (distinctGenres && book.genres.some((genre) => genres.has(genre)))
      )
        continue;
      picks.push(book);
      for (const author of book.authors) authors.add(author);
      for (const genre of book.genres) genres.add(genre);
    }
  };
  take(current, true);
  take(current, false);
  take(stories, false);
  take(ranked, false);
  return picks;
}

/**
 * The billboard's one-paragraph teaser: the description's first paragraph as
 * plain text. Open Library descriptions may carry Markdown, which the
 * billboard does not render, so emphasis marks and link targets are removed.
 */
export function teaser(description: string): string {
  const paragraph =
    description
      .split(/\r?\n/)
      .map((line) => line.trim())
      .find((line) => line && !/^(-{3,}|\[[^\]]+\]:)/.test(line)) ?? "";
  return paragraph
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\[[^\]]*\]/g, "$1")
    .replace(/(\*\*|__)(.+?)\1/g, "$2")
    .replace(/(^|[\s(“"])[*_]([^*_\s][^*_]*)[*_](?=$|[\s).,;:!?”"])/g, "$1$2")
    .replace(/^#+\s*/, "")
    .trim();
}
