import pytest

from scripts.build_book_catalog import (
    POPULAR_LIMIT,
    POPULAR_SUBJECTS,
    _add_popular_books,
    _add_reader_counts,
    build_catalogue,
)
from src.catalog.openlibrary import CatalogueIntegrityError, digest, genres_from_subjects
from tests.test_catalog.test_openlibrary import fixture_records

REVIEW = {"schemaVersion": 1, "excludedWorks": {}, "withheldDescriptions": {}}


def variant(work_id, title, *, cover=True):
    search, response = fixture_records()
    key = f"/works/{work_id}"
    search["key"] = key
    response["url"] = f"https://openlibrary.org{key}.json"
    response["data"].update(key=key, title=title)
    if not cover:
        response["data"]["covers"] = []
    response["sha256"] = digest(response["data"])
    return search, response


class Client:
    """Subject searches return one work; popular searches return three."""

    def __init__(self, counts=None):
        self.records = {
            "/works/OL1W.json": variant("OL1W", "A book"),
            "/works/OL5W.json": variant("OL5W", "A loved book"),
            "/works/OL6W.json": variant("OL6W", "A coverless book", cover=False),
        }
        self.counts = counts or [
            {"key": "/works/OL1W", "readinglog_count": 7},
            {"key": "/works/OL5W", "readinglog_count": 40},
        ]
        self.popular_queries = []
        self.work_lookups = []

    def get(self, path, params=None):
        if path != "/search.json":
            self.work_lookups.append(path)
            return self.records[path][1]
        if params["q"].startswith("key:("):
            docs = self.counts
        elif params.get("sort") == "readinglog":
            self.popular_queries.append(params)
            docs = [self.records[f"/works/OL{n}W.json"][0] for n in (5, 1, 6)]
        else:
            docs = [self.records["/works/OL1W.json"][0]]
        return {"data": {"docs": docs}, "url": "https://openlibrary.org/search.json", "sha256": "s"}


def test_popular_selection_adds_undecided_works_with_covers_and_reader_counts():
    client = Client()
    catalogue, manifest = build_catalogue(client, REVIEW)
    assert [(book["id"], book["readers"]) for book in catalogue] == [("OL1W", 7), ("OL5W", 40)]
    assert len(client.popular_queries) == len(POPULAR_SUBJECTS)
    assert all(query["limit"] == POPULAR_LIMIT for query in client.popular_queries)
    assert manifest["popularSelection"]["addedWorkIds"] == ["OL5W"]
    assert manifest["readerCounts"]["withReaders"] == 2
    assert {"work": "/works/OL6W", "reason": "No cover image for a popular selection"} in (
        manifest["rejected"]
    )
    # Each work is fetched once however many subjects list it.
    assert sorted(client.work_lookups) == [f"/works/OL{n}W.json" for n in (1, 5, 6)]


def test_popular_selection_cannot_readmit_a_work_an_earlier_review_decided():
    client, books, rejected = Client(), {}, []
    selection = _add_popular_books(client, REVIEW, books, {"/works/OL5W"}, rejected)
    assert "/works/OL5W" not in books
    assert "/works/OL5W.json" not in client.work_lookups
    assert selection["addedWorkIds"] == ["OL1W"]


def test_missing_reader_count_is_absent_not_zero():
    client = Client(counts=[{"key": "/works/OL1W", "readinglog_count": 7}])
    catalogue, manifest = build_catalogue(client, REVIEW)
    assert "readers" not in next(book for book in catalogue if book["id"] == "OL5W")
    assert manifest["readerCounts"]["withReaders"] == 1


def test_reader_count_lookup_returning_extra_works_aborts():
    client = Client(counts=[{"key": f"/works/OL{n}W", "readinglog_count": 1} for n in (1, 5, 9)])
    with pytest.raises(CatalogueIntegrityError, match="Reader-count lookup"):
        _add_reader_counts(client, {"/works/OL1W": {}}, {"/works/OL5W"})


@pytest.mark.parametrize(
    "subjects,genres",
    [
        # A novel's loose nonfiction tags do not shelve it as nonfiction.
        (["Historical fiction", "History", "Psychology"], ["Historical fiction"]),
        # Nonfiction keeps its shelves when no fiction genre is mapped.
        (["History", "Juvenile fiction"], ["History", "Children's books"]),
        (["Philosophy", "French fiction"], ["Philosophy"]),
        (["Fiction", "Biography"], ["Biography"]),
        (["Self-actualization (Psychology)"], ["Self-help"]),
        # Works for older readers leave the children's shelf.
        (["Juvenile fiction", "Young adult fiction"], ["Young adult"]),
        (["Children's fiction", "Romance"], ["Romance"]),
        (["Children's fiction", "Fantasy"], ["Fantasy", "Children's books"]),
    ],
)
def test_specific_subject_evidence_overrides_loose_shelving(subjects, genres):
    assert genres_from_subjects(subjects) == genres


def test_reader_counts_are_looked_up_for_rejected_candidates_but_not_recorded():
    client = Client(counts=[{"key": f"/works/OL{n}W", "readinglog_count": n} for n in (1, 5, 6)])
    books = {"/works/OL1W": {}, "/works/OL5W": {}}
    summary = _add_reader_counts(client, books, {"/works/OL6W"})
    assert books == {"/works/OL1W": {"readers": 1}, "/works/OL5W": {"readers": 5}}
    assert summary["withReaders"] == 2
