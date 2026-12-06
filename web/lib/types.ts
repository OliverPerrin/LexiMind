export interface Book {
  id: string;
  title: string;
  authors: string[];
  description: string;
  coverUrl: string | null;
  genres: string[];
  subjects: string[];
  /** Only independently sourced labels belong here, never sampled predictions. */
  moods: string[];
  firstPublished: number | null;
  firstPublishedSource?: { name: string; url: string };
  /** Open Library readers who shelved the work; a popularity signal, not a rating. */
  readers?: number;
  source: { name: string; url: string; retrievedAt: string };
  identifiers: { openLibraryWork: string; isbns: string[] };
  descriptionSource?: string | null;
}

export interface RecommendationOptions {
  query?: string;
  genres?: string[];
  subjects?: string[];
  moods?: string[];
  seedIds?: string[];
  savedIds?: string[];
  dismissedIds?: string[];
  limit?: number;
}

export interface Recommendation {
  book: Book;
  /** Relative ranking score; not a probability, rating, or quality assessment. */
  score: number;
  reasons: string[];
}

export interface SearchResults {
  items: Recommendation[];
  total: number;
}
