import unittest
from unittest.mock import AsyncMock, patch

try:
    from baml_client.types import NERResult, TripleResult, Triple
    from hipporag.information_extraction.openie_baml import BAMLOpenIE
    BAML_AVAILABLE = True
except ImportError:
    BAML_AVAILABLE = False


@unittest.skipUnless(
    BAML_AVAILABLE,
    "baml-py / generated baml_client not installed (pip install -e '.[baml]')",
)
class TestBAMLOpenIE(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.baml_openie = BAMLOpenIE()

    async def test_async_batch_openie_success(self):
        chunks = {
            "chunk_1": {"content": "Radio City Music Hall is in New York City.", "num_tokens": 10, "chunk_order": [], "full_doc_ids": []},
            "chunk_2": {"content": "Albert Einstein was born in Ulm.", "num_tokens": 8, "chunk_order": [], "full_doc_ids": []},
        }

        ner_res_1 = NERResult(reasoning="Find entities", named_entities=["Radio City Music Hall", "New York City"])
        ner_res_2 = NERResult(reasoning="Find entities", named_entities=["Albert Einstein", "Ulm"])

        triple_res_1 = TripleResult(
            reasoning="Find relations",
            triples=[Triple(subject="Radio City Music Hall", predicate="is in", object="New York City")]
        )
        triple_res_2 = TripleResult(
            reasoning="Find relations",
            triples=[Triple(subject="Albert Einstein", predicate="was born in", object="Ulm")]
        )

        mock_extract_entities = AsyncMock(side_effect=[ner_res_1, ner_res_2])
        mock_extract_triples = AsyncMock(side_effect=[triple_res_1, triple_res_2])

        with patch("hipporag.information_extraction.openie_baml.b.ExtractEntities", mock_extract_entities), \
             patch("hipporag.information_extraction.openie_baml.b.ExtractTriples", mock_extract_triples):

            ner_results, triple_results = await self.baml_openie._async_batch_openie(chunks)

            self.assertIn("chunk_1", ner_results)
            self.assertEqual(ner_results["chunk_1"].unique_entities, ["Radio City Music Hall", "New York City"])
            self.assertIn("chunk_2", ner_results)
            self.assertEqual(ner_results["chunk_2"].unique_entities, ["Albert Einstein", "Ulm"])

            self.assertIn("chunk_1", triple_results)
            self.assertEqual(triple_results["chunk_1"].triples, [["Radio City Music Hall", "is in", "New York City"]])
            self.assertIn("chunk_2", triple_results)
            self.assertEqual(triple_results["chunk_2"].triples, [["Albert Einstein", "was born in", "Ulm"]])

    async def test_async_batch_openie_failure_handling(self):
        chunks = {
            "chunk_1": {"content": "Error passage", "num_tokens": 5, "chunk_order": [], "full_doc_ids": []},
        }

        mock_extract_entities = AsyncMock(side_effect=RuntimeError("NER API Error"))

        with patch("hipporag.information_extraction.openie_baml.b.ExtractEntities", mock_extract_entities):
            ner_results, triple_results = await self.baml_openie._async_batch_openie(chunks)

            self.assertEqual(ner_results["chunk_1"].unique_entities, [])
            self.assertIn("NER API Error", ner_results["chunk_1"].response)

    def test_sync_batch_openie(self):
        chunks = {
            "chunk_1": {"content": "Radio City Music Hall is in New York City.", "num_tokens": 10, "chunk_order": [], "full_doc_ids": []},
        }

        ner_res = NERResult(reasoning="Find entities", named_entities=["Radio City Music Hall", "New York City"])
        triple_res = TripleResult(
            reasoning="Find relations",
            triples=[Triple(subject="Radio City Music Hall", predicate="is in", object="New York City")]
        )

        mock_extract_entities = AsyncMock(return_value=ner_res)
        mock_extract_triples = AsyncMock(return_value=triple_res)

        with patch("hipporag.information_extraction.openie_baml.b.ExtractEntities", mock_extract_entities), \
             patch("hipporag.information_extraction.openie_baml.b.ExtractTriples", mock_extract_triples):

            ner_results, triple_results = self.baml_openie.batch_openie(chunks)

            self.assertEqual(ner_results["chunk_1"].unique_entities, ["Radio City Music Hall", "New York City"])
            self.assertEqual(triple_results["chunk_1"].triples, [["Radio City Music Hall", "is in", "New York City"]])


if __name__ == "__main__":
    unittest.main()
