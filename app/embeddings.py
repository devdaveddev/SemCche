"""
Embedding model wrapper.

Model choice: all-MiniLM-L6-v2  (sentence-transformers)
  • 384-dimensional embeddings — compact, fast to index and cluster.
  • Top-tier performance on the STS benchmark relative to its size.
  • Inference speed ~14k sentences/sec on GPU, ~2.5k/sec on CPU — fast enough
    to embed the full 20 Newsgroups corpus in minutes on CPU.
  • Community-standard model, well-tested and reproducible.

We intentionally avoid larger models (e.g. all-mpnet-base-v2 @ 768-dim)
because the downstream tasks (clustering + cache lookup) both benefit from
lower-dimensional vectors:  GMM covariance estimation is more stable, cosine
similarity comparisons are cheaper, and ChromaDB storage is halved.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL_NAME


class EmbeddingModel:
    """Thin wrapper around a sentence-transformer model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        print(f"🔧  Loading embedding model: {model_name} …")
        self.model = SentenceTransformer(model_name)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"✅  Embedding model ready  (dim={self.dim})")

    def encode(
        self,
        texts: list[str],
        batch_size: int = 256,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of texts into a (N, dim) float32 numpy array.

        Parameters
        ----------
        texts : list[str]
            Texts to embed.
        batch_size : int
            Batch size for the transformer forward pass.
        show_progress : bool
            Whether to display a progress bar.

        Returns
        -------
        np.ndarray of shape (len(texts), self.dim)
        """
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,   # unit-norm → cosine sim == dot product
        )
        return embeddings.astype(np.float32)
