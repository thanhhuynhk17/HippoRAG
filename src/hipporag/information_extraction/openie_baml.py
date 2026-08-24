import asyncio
from typing import Dict, Tuple, List, Any

from ..information_extraction import OpenIE
from .openie_openai import ChunkInfo
from ..utils.misc_utils import NerRawOutput, TripleRawOutput
from ..utils.logging_utils import get_logger

# Import the auto-generated BAML client. Import explicitly from `async_client`
# rather than the top-level `baml_client` package: the top-level `b` resolves
# to whichever client `default_client_mode` in the generator block picks, and
# this module always awaits calls, so it needs the async client unconditionally.
from baml_client.async_client import b

logger = get_logger(__name__)


class BAMLOpenIE(OpenIE):
    def __init__(self, global_config=None):
        self.global_config = global_config

    def ner(self, chunk_key: str, passage: str) -> NerRawOutput:
        results, _ = self.batch_openie({chunk_key: {"content": passage, "num_tokens": 0, "chunk_order": [], "full_doc_ids": []}})
        return results[chunk_key]

    def triple_extraction(self, chunk_key: str, passage: str, named_entities: List[str]) -> TripleRawOutput:
        async def _single_triple():
            try:
                res = await b.ExtractTriples(passage, named_entities)
                triples_formatted = [[t.subject, t.predicate, t.object] for t in res.triples]
                raw_response = res.model_dump_json()
                return TripleRawOutput(chunk_key, raw_response, triples_formatted, {})
            except Exception as e:
                logger.warning(f"BAML Triple Failed for {chunk_key}: {e}")
                return TripleRawOutput(chunk_key, str(e), [], {})

        return asyncio.run(_single_triple())

    def openie(self, chunk_key: str, passage: str) -> Dict[str, Any]:
        ner_output = self.ner(chunk_key=chunk_key, passage=passage)
        triple_output = self.triple_extraction(chunk_key=chunk_key, passage=passage, named_entities=ner_output.unique_entities)
        return {"ner": ner_output, "triplets": triple_output}

    def batch_openie(self, chunks: Dict[str, ChunkInfo]) -> Tuple[Dict[str, NerRawOutput], Dict[str, TripleRawOutput]]:
        """Synchronous wrapper for the async BAML extraction pipeline."""
        return asyncio.run(self._async_batch_openie(chunks))

    async def _async_batch_openie(self, chunks: Dict[str, ChunkInfo]):
        chunk_keys = list(chunks.keys())
        passages = [chunk["content"] for chunk in chunks.values()]

        # Step 1: Batch NER Extraction
        ner_tasks = [b.ExtractEntities(passage) for passage in passages]
        ner_results_raw = await asyncio.gather(*ner_tasks, return_exceptions=True)

        ner_results_dict = {}
        valid_entities_list = []

        for chunk_id, result in zip(chunk_keys, ner_results_raw):
            if isinstance(result, Exception):
                logger.warning(f"BAML NER Failed for {chunk_id}: {result}")
                entities = []
                raw_response = str(result)
            else:
                entities = result.named_entities
                raw_response = result.model_dump_json()

            ner_results_dict[chunk_id] = NerRawOutput(chunk_id, raw_response, entities, {})
            valid_entities_list.append(entities)

        # Step 2: Batch Triple Extraction (Conditioned on NER results)
        triple_tasks = [
            b.ExtractTriples(passage, entities)
            for passage, entities in zip(passages, valid_entities_list)
        ]
        triple_results_raw = await asyncio.gather(*triple_tasks, return_exceptions=True)

        triple_results_dict = {}

        for chunk_id, result in zip(chunk_keys, triple_results_raw):
            if isinstance(result, Exception):
                logger.warning(f"BAML Triple Failed for {chunk_id}: {result}")
                triples_formatted = []
                raw_response = str(result)
            else:
                triples_formatted = [[t.subject, t.predicate, t.object] for t in result.triples]
                raw_response = result.model_dump_json()

            triple_results_dict[chunk_id] = TripleRawOutput(chunk_id, raw_response, triples_formatted, {})

        return ner_results_dict, triple_results_dict
