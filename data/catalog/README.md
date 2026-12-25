# Book catalogue

`web/data/books.json` is the source-grounded work catalogue used by the website.
`manifest.json` records its coverage, selection queries, field provenance, rejected
records, and content hash. `raw/` preserves the exact Open Library API response
data, request URL, retrieval timestamp, and SHA-256 digest for each source.
`web/data/catalog-manifest.json` is the deployment receipt: it hashes the exact
catalogue bytes and the full source manifest. Website and Gradio loaders verify
the receipt before using the catalogue.

Rebuild without network access or model execution:

```sh
python3 scripts/build_book_catalog.py --offline
python3 -m pytest tests/test_catalog -q
```

The catalogue uses bounded subject searches and contains 501 works, 486 source
descriptions, and 26 mapped genres. It is a discovery selection, not a
balanced research dataset or a comprehensive catalogue.

Most works (381) come from the popularity selection: for each of 49 subjects in
`POPULAR_SUBJECTS`, the 20 works Open Library ranks highest by reading-log count
(`sort=readinglog`). It runs after the subject and modern selections, so it never
replaces their records and cannot readmit a work their reviews decided. A popular
work needs a cover; its year is the Open Library search year, without the
publication review the modern additions have. Popularity on Open Library reflects
that site's readers and includes adult romance and self-published titles.

Every work also carries `readers`, its Open Library reading-log count (want to
read, currently reading, already read), from cached batch lookups listed under
`readerCounts` in the manifest. The lookups cover every candidate work, admitted
or not, so a later review decision rebuilds offline. The count is a dated
popularity signal, not a rating.

The [modern review](modern_publication_review.json) pins six bounded 2000–2025
searches, work-response hashes, 18 inclusions and four exclusions. Every original
102-work ID remains present. Missing descriptions remain empty; one new Spanish
source description is preserved without translation. This is catalogue expansion,
not permission to train on modern copyrighted full text.

Queries require an English edition, but a work's original title or description
may be in another language. Source text is retained without generated translations.
The search chooses a work; its description comes only from
that same work ID. Search author IDs must agree with the work record. This is a
small discovery selection, not a balanced evaluation set or a comprehensive
catalogue. Community records may still contain errors; source links remain
visible so users can inspect them.

`selection_review.json` records source-hash-pinned exclusions: one duplicate work,
31 works with unresolved author/contributor attribution (26 of them from the
popularity selection, mostly translators or duplicate author records listed as
authors), two editorial exclusions from the popularity selection, and two
uninformative descriptions withheld from display. The raw responses remain intact. A changed source hash
aborts the build pending fresh review. Corrupt cache hashes, invalid source
timestamps, duplicate title/author identities, and malformed search responses
also abort before publication; ordinary missing work metadata is recorded as an
explicit rejection.

Descriptions are preserved, not model-generated. They are never joined from
Project Gutenberg or Goodreads by title alone. Some Open Library records use
Markdown or contain short descriptions; absent descriptions remain empty.
Genre filters are deterministic mappings from explicit Open Library subjects;
the original subjects remain available. Two labels give way to more specific
evidence on the same record: a work mapped to a fiction genre drops nonfiction
labels such as History or Psychology, and a work mapped to Young adult, Romance,
Thriller, Horror, or Dystopian leaves Children's books. Two author records with
one identical name are shown as one credit. Mood labels are empty because no
validated editorial mood source is available. The old social-media emotion
model is not treated as a literary atmosphere classifier.

Work IDs identify works, not editions. `firstPublished` values for the subject
and popularity selections come from the matching search record and can be wrong
for a recent work; nonpositive years are withheld. The 18 modern additions
have separate source-linked original-publication reviews and `firstPublishedSource`
attribution. Edition/reprint dates are not used as proof that a work is modern. Covers represent an available edition, not necessarily the first
edition. ISBNs remain empty until edition records can be represented separately.

The importer caches all responses, identifies itself, limits calls to no more
than one per second, and has bounded input sizes. There are no API calls in the
deployed website's recommendation flow. Repeated builds use the cache. Use
[Open Library data dumps](https://openlibrary.org/developers/dumps) for future
large-scale ingestion rather than expanding this small lookup script.

Sources: [API guidance](https://openlibrary.org/developers/api),
[Search API](https://openlibrary.org/dev/docs/api/search), and
[metadata licensing](https://openlibrary.org/developers/licensing).
Open Library does not assert additional rights over its database and notes that
individual contributions may retain existing rights. Catalogue metadata and
cover artwork are not re-licensed by this repository's software MIT licence.

## Publication and recovery

Cache and catalogue writes use temporary files and atomic replacement, so interrupted
serialization does not truncate the existing file. Catalogue publication stages
all three artifacts before replacing them, holds an advisory writer lock, and
publishes the catalogue last. An ordinary write failure rolls previous files back;
if rollback itself fails, the error names retained recovery files.
The writer lock uses `fcntl.flock` on POSIX and `msvcrt.locking` on Windows; missing
backends or acquisition failures abort publication. Windows contention that
outlasts the CRT retry window raises an error, allowing a later retry. The Windows
branch has controlled backend tests; native Windows execution has not been verified.

Multiple independent paths cannot be replaced atomically as a group. After an
abrupt process or power interruption between replacements, loaders reject a
catalogue whose byte hash disagrees with its receipt. Re-running the offline
builder restores a coherent generation. Repeated builds from unchanged cached
sources are byte-identical and perform no network requests. Custom `--output`
paths default to sibling manifests/receipts, avoiding accidental writes to the
canonical catalogue's metadata during isolated validation.
