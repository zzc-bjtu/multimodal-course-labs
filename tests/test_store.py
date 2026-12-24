"""Unit tests for the SQLite metadata + vector store."""
import shutil
import tempfile
import uuid
import unittest
from pathlib import Path

import numpy as np

from mma.store import LibraryStore, make_snippet


class StoreTests(unittest.TestCase):
    def setUp(self):
        # Create the folder ourselves (mode 0o777): on Windows, Python 3.12's
        # tempfile.mkdtemp creates a directory this sandbox cannot write to.
        self.root = Path(tempfile.gettempdir()) / ("mma-unit-store-" + uuid.uuid4().hex)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.db = self.root / "index.sqlite"
        self.paper_a = self.root / "a.pdf"
        self.paper_b = self.root / "b.pdf"

    def test_empty_store_stats(self):
        with LibraryStore(self.db) as store:
            self.assertEqual(store.stats()["papers"], 0)
            self.assertEqual(store.stats()["chunks"], 0)
            self.assertEqual(store.stats()["images"], 0)
            self.assertIsNone(store.paper_state(self.paper_a))
            self.assertEqual(store.all_paper_paths(), [])

    def test_replace_and_search_papers_returns_best_chunk_per_paper(self):
        a_vectors = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        b_vectors = np.array([[0.8, 0.6, 0.0], [0.6, 0.8, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        with LibraryStore(self.db) as store:
            a_id = store.replace_paper(
                self.paper_a, "Paper A", 100, 111, 4, [1, 2],
                ["ordinary introduction", "quantum computing is the main topic"], a_vectors,
            )
            b_id = store.replace_paper(
                self.paper_b, "Paper B", 200, 222, 5, [1, 2, 3],
                ["quantum test on page one", "unrelated middle", "final page"], b_vectors,
            )
            self.assertNotEqual(a_id, b_id)

            results = store.search_papers(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=5, query="quantum")
            self.assertEqual([item["paper_id"] for item in results], [a_id, b_id])
            self.assertEqual(results[0]["page"], 2)  # best chunk, not first chunk
            self.assertEqual(results[1]["page"], 1)
            self.assertEqual(results[0]["title"], "Paper A")
            self.assertEqual(results[0]["page_count"], 4)
            self.assertEqual(results[0]["path"], str(self.paper_a))
            self.assertIn("quantum", results[0]["snippet"])
            self.assertAlmostEqual(results[0]["score"], 1.0, places=6)
            self.assertAlmostEqual(results[1]["score"], 0.8, places=6)
            self.assertEqual(len(results), 2)  # one result per paper, never one row per chunk
            self.assertEqual(len(store.search_papers(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=1)), 1)
            self.assertEqual(store.search_papers(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=0), [])

            self.assertEqual(store.chunk_embeddings(a_id).shape, (2, 3))
            self.assertEqual(store.chunk_texts(a_id)[1], "quantum computing is the main topic")

            # Replacing the same path must remove its old chunks.
            new_id = store.replace_paper(
                self.paper_a, "Paper A v2", 101, 112, 1, [1], ["replacement text"],
                np.array([[1.0, 0.0, 0.0]], dtype=np.float32),
            )
            self.assertNotEqual(new_id, a_id)
            self.assertEqual(store.paper_state(self.paper_a)["chunk_count"], 1)
            self.assertEqual(store.chunk_texts(new_id), ["replacement text"])
            self.assertEqual(store.stats()["papers"], 2)
            self.assertEqual(store.stats()["chunks"], 4)

            store.rename_paper_path(self.paper_a, self.root / "renamed.pdf")
            self.assertIsNone(store.paper_state(self.paper_a))
            self.assertEqual(store.paper_state(self.root / "renamed.pdf")["title"], "Paper A v2")
            with self.assertRaises(KeyError):
                store.rename_paper_path(self.paper_a, self.root / "x.pdf")

    def test_replace_paper_validates_lengths_and_non_finite_vectors(self):
        with LibraryStore(self.db) as store:
            with self.assertRaises(ValueError):
                store.replace_paper(self.paper_a, "A", 1, 1, 1, [1], ["one", "two"], np.ones((1, 3)))
            with self.assertRaises(ValueError):
                store.replace_paper(self.paper_a, "A", 1, 1, 1, [1], ["one"], np.array([[np.nan, 0.0, 0.0]]))

    def test_images_upsert_search_and_stats(self):
        with LibraryStore(self.db) as store:
            image_a = self.root / "a.png"
            image_b = self.root / "b.png"
            store.upsert_image(image_a, 10, 100, 30, 20, np.array([1.0, 0.0, 0.0]))
            store.upsert_image(image_b, 20, 200, 40, 50, np.array([0.0, 1.0, 0.0]))
            results = store.search_images(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2)
            self.assertEqual([item["path"] for item in results], [str(image_a), str(image_b)])
            self.assertAlmostEqual(results[0]["score"], 1.0)
            self.assertEqual((results[0]["width"], results[0]["height"]), (30, 20))

            # Upsert the same path: metadata and embedding change, row count does not.
            store.upsert_image(image_a, 11, 101, 31, 21, np.array([0.0, 1.0, 0.0]))
            self.assertEqual(store.stats()["images"], 2)
            state = store.image_state(image_a)
            self.assertEqual((state["width"], state["height"]), (31, 21))
            self.assertEqual(state["file_size"], 11)
            self.assertAlmostEqual(store.search_images(np.array([0.0, 1.0, 0.0]))[0]["score"], 1.0)
            self.assertEqual(store.search_images(np.array([1.0, 0.0, 0.0]), top_k=0), [])
            self.assertTrue(self.db.exists())

    def test_make_snippet_collapses_whitespace_and_centers_a_query(self):
        self.assertEqual(make_snippet("  some   text\n", None, max_chars=50), "some text")
        long = "alpha beta " * 80 + "quantum methods are interesting " + "gamma delta " * 80
        snippet = make_snippet(long, "quantum", max_chars=120)
        self.assertIn("quantum", snippet)
        self.assertLessEqual(len(snippet), 122)
        self.assertTrue(snippet.startswith("…") and snippet.endswith("…"))


if __name__ == "__main__":
    unittest.main()
