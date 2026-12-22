"""Local cross-encoder scoring for a bounded list of hybrid candidates."""

from collections.abc import Sequence
from math import isfinite

from app.rag.fusion import FusedHit

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class CrossEncoder:
    def __init__(self):
        try:
            from huggingface_hub import snapshot_download
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ValueError(
                "Run with uv run --extra rerank to enable scoring"
            ) from exc

        path = snapshot_download(
            MODEL,
            revision=REVISION,
            token=False,
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
                "model.safetensors",
            ],
        )
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, use_safetensors=True
        ).eval()

    def score(self, question: str, passages: list[str]) -> list[float]:
        import torch

        pairs = self.tokenizer(
            [question] * len(passages),
            passages,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.inference_mode():
            return self.model(**pairs).logits.squeeze(-1).tolist()

    def rerank(self, question: str, hits: Sequence[FusedHit]) -> list[FusedHit]:
        if not question.strip():
            raise ValueError("Enter a nonempty question")
        if not hits:
            return []
        scores = self.score(question, [hit.document.page_content for hit in hits])
        if len(scores) != len(hits) or not all(isfinite(score) for score in scores):
            raise ValueError("Expected one finite relevance score per passage")
        # Stable sorting keeps RRF order for ties. Preserve each hit's original RRF score.
        order = sorted(range(len(hits)), key=scores.__getitem__, reverse=True)
        return [hits[i] for i in order]
