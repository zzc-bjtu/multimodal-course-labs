"""Tests for indexing, caching, topic filing, and collision handling.

Real ONNX encoders are replaced by small deterministic stand-ins here so the
tests are fast and do not need downloaded models. End-to-end model checks live
in scripts/validate.py (real dataset run).
"""
import shutil
import tempfile
import uuid
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from mma.organizer import add_paper, index_images, index_papers, organize_papers
from mma.pdf_utils import PdfDocument
from mma.store import LibraryStore


class FakeTextEncoder:
    """Keyword-count vectors: enough for deterministic topic sorting."""

    @staticmethod
    def _vectors(texts):
        rows = []
        for text in texts:
            low = text.lower()
            rows.append([1.0 + low.count("vision"), 1.0 + low.count("language"), 1.0])
        array = np.asarray(rows, dtype=np.float32)
        return array / np.linalg.norm(array, axis=1, keepdims=True)

    def encode_documents(self, texts):
        return self._vectors(list(texts))

    def encode_queries(self, texts):
        return self._vectors(list(texts))


class FakeImageEncoder:
    def __init__(self):
        self.batch_sizes = []

    def encode_images(self, images):
        images = list(images)
        self.batch_sizes.append(len(images))
        rows = []
        for image in images:
            a = np.asarray(image.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0) / 255.0
            rows.append([a[0], a[1], a[2], 1.0])
        return np.asarray(rows, dtype=np.float32)


VISION_TEXT = "Vision method learns vision representations. " * 30
LANGUAGE_TEXT = "Natural language and language modeling. " * 30


def make_doc(path, text=None, pages=None, title="Fixture Paper"):
    if pages is None:
        pages = [text or VISION_TEXT]
    return PdfDocument(page_texts=pages, metadata_title=title, num_pages=len(pages))


class OrganizerTests(unittest.TestCase):
    def setUp(self):
        # Avoid tempfile.mkdtemp here: its 0o700 directory rejects child
        # directories in the sandboxed Windows test environment.
        self.root = Path(tempfile.gettempdir()) / ("mma-unit-organizer-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.db = self.root / "index.sqlite"

    def _touch_pdf(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-fixture")
        return path

    def test_index_papers_caches_unchanged_files_and_force_reindexes(self):
        papers = self.root / "papers"
        a = self._touch_pdf(papers / "vision.pdf")
        b = self._touch_pdf(papers / "language.pdf")
        by_name = {a.name: [VISION_TEXT, "Second page with vision."], b.name: [LANGUAGE_TEXT]}
        with mock.patch("mma.organizer.extract_pdf", side_effect=lambda p: make_doc(p, pages=by_name[p.name])) as m:
            report = index_papers(papers, self.db, encoder=FakeTextEncoder())
            self.assertEqual((report["found"], report["indexed"], report["skipped"]), (2, 2, 0))
            self.assertEqual(report["failures"], [])
            self.assertEqual(m.call_count, 2)
            self.assertGreaterEqual(report["chunks"], 2)
            with LibraryStore(self.db) as store:
                self.assertEqual(store.stats()["papers"], 2)
                self.assertEqual(store.stats()["chunks"], report["chunks"])
                state = store.paper_state(a)
                self.assertEqual(state["page_count"], 2)
                self.assertEqual(state["title"], "Fixture Paper")
                self.assertGreater(state["chunk_count"], 0)

            second = index_papers(papers, self.db, encoder=FakeTextEncoder())
            self.assertEqual((second["indexed"], second["skipped"], second["chunks"]), (0, 2, 0))
            self.assertEqual(m.call_count, 2)  # cached PDFs were not extracted again

            forced = index_papers(papers, self.db, encoder=FakeTextEncoder(), force=True)
            self.assertEqual((forced["indexed"], forced["skipped"]), (2, 0))
            self.assertEqual(m.call_count, 4)
            with LibraryStore(self.db) as store:
                self.assertEqual(store.stats()["papers"], 2)

    def test_index_papers_records_one_failure_and_continues(self):
        papers = self.root / "papers"
        good = self._touch_pdf(papers / "good.pdf")
        self._touch_pdf(papers / "bad.pdf")

        def extract(path):
            if path.name == "bad.pdf":
                raise ValueError("broken PDF")
            return make_doc(path, text=VISION_TEXT)

        with mock.patch("mma.organizer.extract_pdf", side_effect=extract):
            report = index_papers(papers, self.db, encoder=FakeTextEncoder())
        self.assertEqual((report["found"], report["indexed"], report["skipped"]), (2, 1, 0))
        self.assertEqual(len(report["failures"]), 1)
        self.assertIn("broken PDF", report["failures"][0]["error"])
        with LibraryStore(self.db) as store:
            self.assertIsNotNone(store.paper_state(good))
            self.assertIsNone(store.paper_state(papers / "bad.pdf"))

    def test_index_papers_reports_pdf_without_text_and_missing_directory(self):
        papers = self.root / "papers"
        self._touch_pdf(papers / "empty.pdf")
        with mock.patch("mma.organizer.extract_pdf", return_value=PdfDocument([], "", 0)):
            report = index_papers(papers, self.db, encoder=FakeTextEncoder())
        self.assertEqual(report["indexed"], 0)
        self.assertIn("no extractable text", report["failures"][0]["error"])
        with self.assertRaises(FileNotFoundError):
            index_papers(self.root / "missing", self.db, encoder=FakeTextEncoder())

    def test_index_images_caches_by_file_state_and_records_dimensions(self):
        images = self.root / "images"
        images.mkdir()
        Image.new("RGB", (30, 20), (255, 0, 0)).save(images / "red.png")
        Image.new("RGB", (10, 44), (0, 0, 255)).save(images / "blue.jpg")
        encoder = FakeImageEncoder()

        report = index_images(images, self.db, encoder=encoder)
        self.assertEqual((report["found"], report["indexed"], report["skipped"]), (2, 2, 0))
        self.assertEqual(encoder.batch_sizes, [2])
        with LibraryStore(self.db) as store:
            red = store.image_state(images / "red.png")
            blue = store.image_state(images / "blue.jpg")
            self.assertEqual((red["width"], red["height"]), (30, 20))
            self.assertEqual((blue["width"], blue["height"]), (10, 44))
            self.assertEqual(store.stats()["images"], 2)

        again = index_images(images, self.db, encoder=encoder)
        self.assertEqual((again["indexed"], again["skipped"]), (0, 2))
        self.assertEqual(encoder.batch_sizes, [2])
        forced = index_images(images, self.db, encoder=encoder, force=True)
        self.assertEqual((forced["indexed"], forced["skipped"]), (2, 0))
        self.assertEqual(encoder.batch_sizes, [2, 2])

    def test_index_images_records_corrupt_file_and_continues(self):
        images = self.root / "images"
        images.mkdir()
        Image.new("RGB", (8, 8)).save(images / "good.png")
        (images / "broken.png").write_bytes(b"this is not a png")
        report = index_images(images, self.db, encoder=FakeImageEncoder())
        self.assertEqual((report["found"], report["indexed"], report["skipped"]), (2, 1, 0))
        self.assertEqual(len(report["failures"]), 1)
        self.assertIn("broken.png", report["failures"][0]["path"])

    def test_add_paper_classifies_indexes_and_moves_then_is_idempotent(self):
        papers = self.root / "papers"
        source = self._touch_pdf(papers / "incoming.pdf")
        with mock.patch("mma.organizer.extract_pdf", return_value=make_doc(source, VISION_TEXT)):
            result = add_paper(source, "Vision,Language", self.db, encoder=FakeTextEncoder())
        self.assertEqual(result["topic"], "Vision")
        self.assertTrue(result["moved"])
        destination = papers / "Vision" / "incoming.pdf"
        self.assertEqual(Path(result["path"]), destination)
        self.assertTrue(destination.exists())
        self.assertFalse(source.exists())
        self.assertEqual([x["topic"] for x in result["scores"]], ["Vision", "Language"])
        with LibraryStore(self.db) as store:
            self.assertIsNone(store.paper_state(source))
            self.assertIsNotNone(store.paper_state(destination))

        with mock.patch("mma.organizer.extract_pdf", side_effect=AssertionError("cached paper should not be re-read")):
            second = add_paper(destination, "Vision,Language", self.db, encoder=FakeTextEncoder())
        self.assertFalse(second["moved"])
        self.assertEqual(Path(second["path"]), destination)

    def test_add_paper_dry_run_does_not_move(self):
        papers = self.root / "papers"
        source = self._touch_pdf(papers / "draft.pdf")
        with mock.patch("mma.organizer.extract_pdf", return_value=make_doc(source, LANGUAGE_TEXT)):
            result = add_paper(source, "Vision,Language", self.db, encoder=FakeTextEncoder(), dry_run=True)
        self.assertEqual(result["topic"], "Language")
        self.assertFalse(result["moved"])
        self.assertTrue(result["dry_run"])
        self.assertTrue(source.exists())
        self.assertEqual(Path(result["path"]), papers / "Language" / "draft.pdf")
        self.assertFalse((papers / "Language").exists())
        with LibraryStore(self.db) as store:
            self.assertIsNotNone(store.paper_state(source))

    def test_organize_papers_moves_files_and_second_run_is_unchanged(self):
        papers = self.root / "papers"
        v = self._touch_pdf(papers / "v.pdf")
        l = self._touch_pdf(papers / "l.pdf")

        def extract(path):
            return make_doc(path, VISION_TEXT if path.name == "v.pdf" else LANGUAGE_TEXT)

        with mock.patch("mma.organizer.extract_pdf", side_effect=extract):
            report = organize_papers(papers, "Vision,Language", self.db, encoder=FakeTextEncoder())
            self.assertEqual((report["found"], report["moved"], report["unchanged"], report["failed"]), (2, 2, 0, 0))
            self.assertEqual(report["counts"], {"Vision": 1, "Language": 1})
            self.assertTrue((papers / "Vision" / "v.pdf").exists())
            self.assertTrue((papers / "Language" / "l.pdf").exists())
            self.assertFalse(v.exists())
            self.assertFalse(l.exists())
            self.assertEqual(set(item["path"] for item in report["items"]),
                             {str(papers / "Vision" / "v.pdf"), str(papers / "Language" / "l.pdf")})
            with LibraryStore(self.db) as store:
                self.assertEqual(store.stats()["papers"], 2)
                self.assertIsNotNone(store.paper_state(papers / "Vision" / "v.pdf"))

            second = organize_papers(papers, "Vision,Language", self.db, encoder=FakeTextEncoder())
        self.assertEqual((second["found"], second["moved"], second["unchanged"], second["failed"]), (2, 0, 2, 0))
        self.assertEqual(second["counts"], {"Vision": 1, "Language": 1})
        self.assertTrue((papers / "Vision" / "v.pdf").exists())

    def test_organize_papers_uses_unique_names_for_same_filename(self):
        papers = self.root / "papers"
        self._touch_pdf(papers / "one" / "same.pdf")
        self._touch_pdf(papers / "two" / "same.pdf")
        with mock.patch("mma.organizer.extract_pdf", side_effect=lambda p: make_doc(p, VISION_TEXT)):
            report = organize_papers(papers, "Vision,Language", self.db, encoder=FakeTextEncoder())
        self.assertEqual((report["moved"], report["failed"]), (2, 0))
        names = sorted(p.name for p in (papers / "Vision").glob("*.pdf"))
        self.assertEqual(names, ["same (2).pdf", "same.pdf"])
        with LibraryStore(self.db) as store:
            self.assertEqual(store.stats()["papers"], 2)
            self.assertTrue(all((papers / "Vision" / n).exists() for n in names))


if __name__ == "__main__":
    unittest.main()
