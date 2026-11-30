from __future__ import annotations

import os
from typing import List, Sequence


class HuggingFaceCrossEncoder:
    """Minimal Transformers sequence-classification reranker.

    Imports are lazy so lexical baselines remain dependency-free.
    """

    def __init__(self, model_name: str, batch_size: int = 16, device: str = "auto"):
        try:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_FLAX", "0")
            import torch
            # This is a text-only model. Some Anaconda installations expose an
            # incompatible torchvision build, which newer Transformers versions
            # otherwise import even for BERT. Disable that optional backend before
            # resolving the lazy model class.
            import transformers.utils.import_utils as import_utils
            import_utils._torchvision_available = False
            import_utils._tf_available = False
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Cross-Encoder requires torch and transformers. Install the optional "
                "dependencies or run with --reranker none."
            ) from exc
        self.torch = torch
        self.batch_size = batch_size
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

    def score(self, query: str, passages: Sequence[str]) -> List[float]:
        scores: List[float] = []
        with self.torch.no_grad():
            for start in range(0, len(passages), self.batch_size):
                batch = passages[start : start + self.batch_size]
                encoded = self.tokenizer(
                    [query] * len(batch),
                    list(batch),
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self.model(**encoded).logits
                if logits.ndim == 2 and logits.shape[1] > 1:
                    values = logits[:, -1]
                else:
                    values = logits.reshape(-1)
                scores.extend(float(value) for value in values.detach().cpu())
        return scores

