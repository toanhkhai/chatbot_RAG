from math import nextafter

from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.retrievers.bm25 import BM25Retriever


# Ngưỡng dương nhỏ nhất: giữ điểm > 0.
bm25_score_filter = SimilarityPostprocessor(
    similarity_cutoff=nextafter(0.0, 1.0)
)


class FilteredBM25Retriever(BM25Retriever):
    def _retrieve(self, query_bundle):
        results = super()._retrieve(query_bundle)

        # LlamaIndex thực hiện việc lọc.
        return bm25_score_filter.postprocess_nodes(results)