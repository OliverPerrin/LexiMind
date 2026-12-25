"use client";

import { memo, useCallback, useEffect, useRef, useState } from "react";
import type { Book } from "@/lib/types";
import { BookCover } from "./book-cover";
import { Icon } from "./icons";

/** One row of covers: a native sideways scroller with edge arrows. */
export const BookRail = memo(function BookRail({
  title,
  books,
  onOpen,
  onBrowseAll,
}: {
  title: string;
  books: Book[];
  onOpen: (book: Book) => void;
  onBrowseAll: (title: string) => void;
}) {
  const track = useRef<HTMLUListElement>(null);
  const [edges, setEdges] = useState({ start: true, end: false });
  const measure = useCallback(() => {
    const element = track.current;
    if (!element) return;
    const start = element.scrollLeft <= 4;
    const end =
      element.scrollLeft + element.clientWidth >= element.scrollWidth - 4;
    setEdges((previous) =>
      previous.start === start && previous.end === end
        ? previous
        : { start, end },
    );
  }, []);
  useEffect(() => {
    const element = track.current;
    if (!element) return;
    // Observing measures at once, so a longer or shorter list updates the arrows too.
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [measure, books]);
  function nudge(direction: 1 | -1) {
    const element = track.current;
    if (!element) return;
    element.scrollBy({
      left: direction * element.clientWidth * 0.85,
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "instant"
        : "smooth",
    });
  }
  return (
    <section className="rail" aria-label={`${title} shelf`}>
      <div className="rail-heading">
        <h2>{title}</h2>
        <button
          className="rail-all"
          onClick={() => onBrowseAll(title)}
          aria-label={`Browse all ${title}`}
        >
          Browse all
          <Icon name="chevron" width="14" height="14" />
        </button>
      </div>
      <div className="rail-viewport">
        {!edges.start && (
          <button
            className="rail-nudge rail-nudge-back"
            onClick={() => nudge(-1)}
            aria-label={`Scroll ${title} back`}
          >
            <Icon name="chevron" width="22" height="22" />
          </button>
        )}
        <ul className="rail-track" ref={track} onScroll={measure}>
          {books.map((book) => (
            <li key={book.id}>
              <button
                className="rail-book"
                onClick={() => onOpen(book)}
                title={book.title}
                aria-label={`Open ${book.title} by ${book.authors.join(", ")}`}
              >
                <BookCover book={book} />
              </button>
            </li>
          ))}
        </ul>
        {!edges.end && (
          <button
            className="rail-nudge rail-nudge-forward"
            onClick={() => nudge(1)}
            aria-label={`Scroll ${title} forward`}
          >
            <Icon name="chevron" width="22" height="22" />
          </button>
        )}
      </div>
    </section>
  );
});
