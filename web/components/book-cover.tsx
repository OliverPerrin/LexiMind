"use client";

import { memo, useEffect, useRef, useState } from "react";
import type { Book } from "@/lib/types";
import { Icon } from "./icons";

const MAX_RETRIES = 2;

export const BookCover = memo(function BookCover({
  book,
  eager = false,
}: {
  book: Book;
  eager?: boolean;
}) {
  // Open Library is occasionally slow under bursts; retry before falling back.
  const [attempt, setAttempt] = useState(0);
  const timer = useRef<number | undefined>(undefined);
  const image = useRef<HTMLImageElement>(null);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  useEffect(() => {
    // A cover can fail before React attaches onError; send that event again.
    const element = image.current;
    if (element?.complete && !element.naturalWidth)
      element.dispatchEvent(new Event("error"));
  }, [attempt]);
  const tone =
    Array.from(book.id).reduce((sum, letter) => sum + letter.charCodeAt(0), 0) %
    5;
  return (
    <div className={`book-cover cover-tone-${tone}`}>
      {book.coverUrl && attempt <= MAX_RETRIES ? (
        // Source covers are cached independently of Next's image service; fallback remains usable offline.
        // eslint-disable-next-line @next/next/no-img-element
        <img
          key={attempt}
          ref={image}
          src={book.coverUrl}
          alt=""
          loading={eager ? "eager" : "lazy"}
          decoding="async"
          onError={() => {
            window.clearTimeout(timer.current);
            timer.current = window.setTimeout(
              () => setAttempt(attempt + 1),
              attempt < MAX_RETRIES ? 1500 * (attempt + 1) : 0,
            );
          }}
        />
      ) : (
        <div className="cover-fallback" aria-hidden="true">
          <span className="cover-rule" />
          <Icon name="book" />
          <span className="cover-title">{book.title}</span>
          <span className="cover-author">{book.authors.join(" · ")}</span>
          <span className="cover-rule" />
        </div>
      )}
    </div>
  );
});
