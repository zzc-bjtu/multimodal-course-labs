"""Unit tests for PDF text cleanup, chunking, and title inference."""
import unittest
from pathlib import Path

from mma.pdf_utils import (
    build_page_chunks,
    infer_title,
    is_pdf_path,
    normalize_pdf_text,
    split_text,
)


class PdfUtilsTests(unittest.TestCase):
    def test_normalize_cleans_artifacts_and_rejoins_hyphenation(self):
        raw = "A trans-\nformer model.\r\nNext   line\rNext\r\r\rEnd\u00ad\x00"
        self.assertEqual(
            normalize_pdf_text(raw),
            "A transformer model.\nNext line\nNext\n\nEnd",
        )

    def test_split_text_returns_short_text_whole_and_empty_for_blank(self):
        self.assertEqual(split_text("  short text  "), ["short text"])
        self.assertEqual(split_text(" \n "), [])
        with self.assertRaises(ValueError):
            split_text("word " * 500, chunk_chars=100, overlap_chars=100)

    def test_split_text_has_bounded_overlapping_chunks(self):
        text = " ".join(f"Sentence {i} talks about vision and learning." for i in range(40))
        chunks = split_text(text, chunk_chars=200, overlap_chars=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 200 for chunk in chunks))
        self.assertTrue(all(chunk == chunk.strip() for chunk in chunks))
        for left, right in zip(chunks, chunks[1:]):
            # The repeated context makes every chunk after the first overlap the previous one.
            self.assertIn(right.split()[0], left.split()[-12:])

    def test_build_page_chunks_is_one_based_and_restarts_index_per_page(self):
        p1 = "First sentence with vision. " * 30
        p2 = "Second page only."
        rows = build_page_chunks([p1, p2], chunk_chars=100, overlap_chars=20)
        page_one = [(page, index) for page, index, _ in rows if page == 1]
        self.assertGreater(len(page_one), 1)
        self.assertEqual(page_one, [(1, i) for i in range(len(page_one))])
        self.assertEqual(rows[-1], (2, 0, "Second page only."))

    def test_infer_title_prefers_known_title_then_metadata_then_first_page(self):
        known = {"1234.5678": "Known Title"}
        self.assertEqual(infer_title("1234.5678.pdf", known_titles=known), "Known Title")
        self.assertEqual(infer_title("1234.5678v2.pdf", known_titles=known), "Known Title")
        self.assertEqual(
            infer_title("x.pdf", metadata_title="  My   Metadata Title "),
            "My Metadata Title",
        )
        self.assertEqual(
            infer_title(
                "x.pdf",
                metadata_title="Untitled",
                first_page_text="arXiv:1234.5678\nA Great Paper About Things\nAuthors",
            ),
            "A Great Paper About Things",
        )
        self.assertEqual(infer_title("my_paper.pdf"), "my paper")

    def test_is_pdf_path(self):
        self.assertTrue(is_pdf_path(Path("A.PDF")))
        self.assertFalse(is_pdf_path("a.txt"))


if __name__ == "__main__":
    unittest.main()
