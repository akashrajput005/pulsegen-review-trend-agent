import json
import os
from typing import Dict, List, Tuple, Set, Optional, Any
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass, asdict, field
import numpy as np
import pandas as pd

from .embeddings import EmbeddingManager

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class Topic:
    """Data class to represent a canonical topic."""
    id: str
    name: str
    description: str = ""
    review_ids: Set[str] = field(default_factory=set)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    last_updated: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        data = asdict(self)
        data['review_ids'] = list(self.review_ids)
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Topic':
        """Create from dictionary."""
        data['review_ids'] = set(data.get('review_ids', []))
        return cls(**data)

class TopicConsolidator:
    """Manages topic consolidation and trend analysis."""
    
    def __init__(self, storage_path: str = "data/topics.json", embedding_model: str = 'all-MiniLM-L6-v2'):
        """Initialize the topic consolidator.
        
        Args:
            storage_path: Path to store topic data
            embedding_model: Name of the sentence transformer model to use
        """
        self.storage_path = storage_path
        self.embedding_manager = EmbeddingManager(model_name=embedding_model)
        self.topics: Dict[str, Topic] = {}
        self.topic_embeddings: np.ndarray = np.array([])
        self._load_topics()
    
    def _load_topics(self) -> None:
        """Load topics from storage."""
        try:
            if os.path.exists(self.storage_path):
                with open(self.storage_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.topics = {tid: Topic.from_dict(t) for tid, t in data.get('topics', {}).items()}
                    self.topic_embeddings = np.array(data.get('embeddings', []))
                logger.info(f"Loaded {len(self.topics)} topics from {self.storage_path}")
            else:
                # Initialize empty data if file doesn't exist
                self.topics = {}
                self.topic_embeddings = np.array([])
                logger.info("No existing topics found, starting with empty topic store")
        except Exception as e:
            logger.error(f"Error loading topics: {e}")
            self.topics = {}
            self.topic_embeddings = np.array([])
    
    def _save_topics(self) -> None:
        """Save topics to storage."""
        try:
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            data = {
                'topics': {tid: t.to_dict() for tid, t in self.topics.items()},
                'embeddings': self.topic_embeddings.tolist()
            }
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Error saving topics: {e}")
    
    def _generate_topic_id(self, topic_name: str) -> str:
        """Generate a unique ID for a topic."""
        # Simple hash-based ID generation
        import hashlib
        return f"topic_{hashlib.md5(topic_name.encode('utf-8')).hexdigest()[:8]}"
    
    def find_similar_topic(self, topic_name: str, threshold: float = 0.85) -> Tuple[Optional[str], float]:
        """Find a similar existing topic.
        
        Args:
            topic_name: The topic name to find a match for
            threshold: Minimum similarity threshold
            
        Returns:
            Tuple of (topic_id, similarity_score) or (None, 0.0) if no match found
        """
        if not self.topics:
            return None, 0.0
            
        # Get embedding for the input topic
        try:
            topic_embedding = self.embedding_manager.get_embedding(topic_name)
            
            # Find most similar existing topic
            if len(self.topic_embeddings) > 0:
                idx, score = self.embedding_manager.find_most_similar(
                    topic_embedding, 
                    self.topic_embeddings,
                    threshold=threshold
                )
                
                if idx >= 0:
                    topic_id = list(self.topics.keys())[idx]
                    return topic_id, score
                    
        except Exception as e:
            logger.error(f"Error finding similar topic: {e}")
            
        return None, 0.0
    
    def add_or_merge_topic(self, topic_name: str, review_id: str) -> str:
        """Add a new topic or merge with existing similar topic.
        
        Args:
            topic_name: The topic name to add
            review_id: ID of the review associated with this topic
            
        Returns:
            ID of the (new or existing) topic
        """
        # Check for similar existing topic
        topic_id, similarity = self.find_similar_topic(topic_name)
        
        if topic_id is not None:
            # Merge with existing topic
            self.topics[topic_id].review_ids.add(review_id)
            self.topics[topic_id].last_updated = datetime.utcnow().isoformat()
            logger.debug(f"Merged topic '{topic_name}' with existing topic '{self.topics[topic_id].name}' (similarity: {similarity:.2f})")
            return topic_id
        else:
            # Create new topic
            topic_id = self._generate_topic_id(topic_name)
            self.topics[topic_id] = Topic(
                id=topic_id,
                name=topic_name,
                review_ids={review_id}
            )
            
            # Update embeddings
            topic_embedding = self.embedding_manager.get_embedding(topic_name)
            if len(self.topic_embeddings) == 0:
                self.topic_embeddings = np.array([topic_embedding])
            else:
                self.topic_embeddings = np.vstack([self.topic_embeddings, topic_embedding])
            
            logger.debug(f"Created new topic: {topic_name} (ID: {topic_id})")
            return topic_id
    
    def process_review_topics(self, review_id: str, topics: List[str]) -> List[str]:
        """Process topics for a single review.
        
        Args:
            review_id: ID of the review
            topics: List of topics extracted from the review
            
        Returns:
            List of topic IDs that were added or merged
        """
        topic_ids = []
        for topic in topics:
            topic_id = self.add_or_merge_topic(topic, review_id)
            topic_ids.append(topic_id)
        
        # Save after processing
        self._save_topics()
        return topic_ids
    
    def get_trends_dataframe(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Generate a trends dataframe for the specified date range.
        
        Args:
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
            
        Returns:
            DataFrame with topics as rows, dates as columns, and counts as values
        """
        # Generate date range
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        date_strs = [d.strftime('%Y-%m-%d') for d in date_range]
        
        # Initialize DataFrame with zeros
        trends_df = pd.DataFrame(
            0,
            index=pd.Index([], name='topic'),
            columns=pd.Index(date_strs, name='date')
        )
        
        # For now, return empty DataFrame with correct structure
        # Actual implementation will need review data with timestamps
        return trends_df
    
    def save_trends_to_csv(self, output_path: str, start_date: str, end_date: str) -> None:
        """Save trends data to a CSV file.
        
        Args:
            output_path: Path to save the CSV file
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format
        """
        trends_df = self.get_trends_dataframe(start_date, end_date)
        trends_df.to_csv(output_path)
        logger.info(f"Saved trends data to {output_path}")
        
    def get_topic_by_id(self, topic_id: str) -> Optional[Topic]:
        """Get a topic by its ID."""
        return self.topics.get(topic_id)
