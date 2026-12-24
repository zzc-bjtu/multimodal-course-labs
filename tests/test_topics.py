"""Unit tests for topic parsing, folder names, and zero-shot scoring."""
import unittest

import numpy as np

from mma.topics import (
    encode_topics,
    parse_topics,
    rank_topics,
    safe_topic_folder,
    score_topics,
    topic_description,
)


class TopicTests(unittest.TestCase):
    def test_parse_topics_splits_trim_dedupes_and_rejects_empty(self):
        self.assertEqual(
            parse_topics(" Computer Vision , nlp; computer vision，RL\n"),
            ["Computer Vision", "nlp", "RL"],
        )
        self.assertEqual(parse_topics(["Graph Learning", "graph learning", "Robotics"]),
                         ["Graph Learning", "Robotics"])
        with self.assertRaises(ValueError):
            parse_topics(" , ; ")
        with self.assertRaises(ValueError):
            parse_topics([])
        with self.assertRaises(ValueError):
            parse_topics(["a/b", "a:b"])  # both sanitize to the same folder name

    def test_safe_topic_folder_replaces_illegal_characters_and_reserved_names(self):
        self.assertEqual(safe_topic_folder('  <bad>:name?  '), "_bad__name_")
        self.assertEqual(safe_topic_folder("CON"), "_CON")
        self.assertEqual(safe_topic_folder(" . "), "topic")
        self.assertLessEqual(len(safe_topic_folder("x" * 200)), 80)

    def test_topic_description_expands_known_hints_and_keeps_unknown(self):
        cv = topic_description("CV").lower()
        self.assertIn("computer vision", cv)
        self.assertIn("object detection", cv)
        self.assertEqual(topic_description("ecohydrology"), "ecohydrology")

    def test_encode_topics_uses_descriptions(self):
        class Recorder:
            def __init__(self):
                self.texts = None

            def encode_queries(self, texts):
                self.texts = list(texts)
                return np.eye(len(texts), dtype=np.float32)

        encoder = Recorder()
        vectors = encode_topics(["CV", "Ecohydrology"], encoder)
        self.assertEqual(vectors.shape, (2, 2))
        self.assertIn("computer vision", encoder.texts[0].lower())
        self.assertEqual(encoder.texts[1], "Ecohydrology")

    def test_score_topics_uses_mean_and_strongest_three_chunks(self):
        chunks = np.array(
            [[1.0, 0.0], [0.98, np.sqrt(1 - 0.98 ** 2)],
             [0.95, np.sqrt(1 - 0.95 ** 2)], [0.1, np.sqrt(1 - 0.1 ** 2)]],
            dtype=np.float32,
        )
        topics = np.eye(2, dtype=np.float32)
        sims = chunks @ topics.T
        expected = 0.55 * np.sort(sims, axis=0)[-3:].mean(axis=0) + 0.45 * sims.mean(axis=0)
        self.assertTrue(np.allclose(score_topics(chunks, topics), expected))
        ranking = rank_topics(chunks, topics, ["Vision", "Speech"])
        self.assertEqual(ranking[0]["topic"], "Vision")
        self.assertGreater(ranking[0]["score"], ranking[1]["score"])
        self.assertEqual(len(ranking), 2)

        with self.assertRaises(ValueError):
            score_topics(np.zeros((0, 2)), topics)
        with self.assertRaises(ValueError):
            rank_topics(chunks, topics, ["only one name"])


if __name__ == "__main__":
    unittest.main()
