"""Text embeddings. Default runs locally on CPU via fastembed (ONNX), no API key, no GPU."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)
        self.model_name = model_name
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed stored texts (memories, facts): symmetric, no instruction prefix."""
        if not texts:
            return []
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Embed a search question. BGE English models are trained with an instruction
        prefix on short retrieval queries; fastembed does not add it for these models."""
        if not texts:
            return []
        if "bge" in self.model_name.lower() and "-en" in self.model_name.lower():
            texts = [BGE_QUERY_INSTRUCTION + t for t in texts]
        return self.embed(texts)


BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
