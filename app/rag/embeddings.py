"""CPU embeddings using one pinned model for both documents and questions."""

from pathlib import Path

from huggingface_hub import hf_hub_download
from langchain_core.embeddings import Embeddings
from model2vec import StaticModel

MODEL = "minishlab/potion-base-8M"
REVISION = "bf8b056651a2c21b8d2565580b8569da283cab23"
DIMENSIONS = 256


class LocalEmbeddings(Embeddings):
    def __init__(self):
        # Fetch only the tokenizer and weights, then reuse the local HF cache.
        files = ("config.json", "tokenizer.json", "model.safetensors")
        for filename in files:
            path = hf_hub_download(MODEL, filename, revision=REVISION, token=False)
        self.model = StaticModel.from_pretrained(Path(path).parent, normalize=True)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Cannot embed blank text")
        vectors = self.model.encode(texts, max_length=None)
        if vectors.shape != (len(texts), DIMENSIONS):
            raise ValueError("Unexpected embedding dimensions")
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
