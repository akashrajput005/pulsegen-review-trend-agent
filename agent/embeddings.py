from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict, Any, Tuple
import numpy.typing as npt

class EmbeddingManager:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """Initialize the embedding model.
        
        Args:
            model_name: Name of the SentenceTransformer model to use
        """
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
    
    def get_embedding(self, text: str) -> npt.NDArray[np.float32]:
        """Get embedding for a single text.
        
        Args:
            text: Input text to embed
            
        Returns:
            Numpy array containing the embedding vector
        """
        return self.model.encode(text, convert_to_numpy=True)
    
    def get_embeddings_batch(self, texts: List[str]) -> npt.NDArray[np.float32]:
        """Get embeddings for a batch of texts.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            2D numpy array where each row is an embedding vector
        """
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    
    def cosine_similarity(self, vec1: npt.NDArray, vec2: npt.NDArray) -> float:
        """Compute cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity between the two vectors
        """
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
    
    def find_most_similar(
        self, 
        query_embedding: npt.NDArray, 
        target_embeddings: npt.NDArray,
        threshold: float = 0.85
    ) -> Tuple[int, float]:
        """Find the most similar embedding to the query.
        
        Args:
            query_embedding: The query embedding vector
            target_embeddings: Matrix of target embeddings (one per row)
            threshold: Minimum similarity threshold to consider
            
        Returns:
            Tuple of (index of most similar, similarity score) or (-1, 0.0) if no match found
        """
        if len(target_embeddings) == 0:
            return -1, 0.0
            
        # Compute cosine similarities
        similarities = np.dot(target_embeddings, query_embedding) / (
            np.linalg.norm(target_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        max_idx = np.argmax(similarities)
        max_similarity = similarities[max_idx]
        
        if max_similarity >= threshold:
            return int(max_idx), float(max_similarity)
        return -1, 0.0
