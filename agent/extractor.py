from typing import List, Dict, Any, Optional
import re
import logging
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class Review:
    """Data class to hold review information."""
    review_id: str
    content: str
    score: int
    date: str
    
class TopicExtractor:
    """Extracts topics from app reviews using simple rule-based and LLM-based approaches."""
    
    def __init__(self, use_llm: bool = False):
        """Initialize the topic extractor.
        
        Args:
            use_llm: Whether to use LLM for topic extraction (more accurate but slower)
        """
        self.use_llm = use_llm
        if use_llm:
            try:
                from openai import OpenAI
                self.client = OpenAI()
            except ImportError:
                logger.warning("OpenAI not available. Falling back to rule-based extraction.")
                self.use_llm = False
    
    def extract_topics_llm(self, review_text: str) -> List[str]:
        """Extract topics using OpenAI's API.
        
        Args:
            review_text: The review text to extract topics from
            
        Returns:
            List of extracted topics as strings
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that extracts key topics from app reviews. For each review, extract 1-3 short, atomic noun phrases that represent the main issues, requests, or feedback. Each topic should be 2-4 words maximum. Return topics as a comma-separated list."},
                    {"role": "user", "content": f"Review: {review_text}"}
                ],
                temperature=0.3,
                max_tokens=50
            )
            
            topics_text = response.choices[0].message.content.strip()
            # Clean and split the response
            topics = [t.strip().lower() for t in re.split(r'[,\n]', topics_text) if t.strip()]
            return topics
            
        except Exception as e:
            logger.error(f"Error in LLM topic extraction: {e}")
            return []
    
    def extract_topics_rule_based(self, review_text: str) -> List[str]:
        """Extract topics using rule-based approach.
        
        Args:
            review_text: The review text to extract topics from
            
        Returns:
            List of extracted topics as strings
        """
        # Simple rule-based extraction - this can be enhanced
        # Look for common patterns in reviews
        patterns = [
            (r'(slow|laggy|freez|crash|buggy|glitch)', 'app performance issue'),
            (r'(login|sign in|signin|log in)', 'login issue'),
            (r'(update|upgrade|new version)', 'app update'),
            (r'(battery|drain|consum)', 'battery drain'),
            (r'(notification|alert|notify)', 'notification issue'),
            (r'(customer service|support|help)', 'customer service'),
            (r'(price|expensive|cost|money)', 'pricing issue'),
            (r'(install|download|update)', 'installation issue'),
        ]
        
        topics = set()
        for pattern, topic in patterns:
            if re.search(pattern, review_text, re.IGNORECASE):
                topics.add(topic)
        
        # If no patterns matched, return a generic topic
        if not topics:
            return ["general feedback"]
            
        return list(topics)
    
    def process_review(self, review: Review) -> List[str]:
        """Process a single review and extract topics.
        
        Args:
            review: Review object containing review data
            
        Returns:
            List of extracted topics
        """
        if self.use_llm:
            topics = self.extract_topics_llm(review.content)
        else:
            topics = self.extract_topics_rule_based(review.content)
            
        # Clean and normalize topics
        topics = [self._clean_topic(t) for t in topics]
        return topics
    
    def _clean_topic(self, topic: str) -> str:
        """Clean and normalize a topic string."""
        # Convert to lowercase and remove extra whitespace
        topic = topic.lower().strip()
        # Remove any trailing punctuation
        topic = re.sub(r'[^\w\s-]+$', '', topic)
        # Replace multiple spaces with single space
        topic = re.sub(r'\s+', ' ', topic)
        return topic
    
    def batch_process(self, reviews: List[Review]) -> Dict[str, List[str]]:
        """Process multiple reviews in batch.
        
        Args:
            reviews: List of Review objects
            
        Returns:
            Dictionary mapping review IDs to lists of topics
        """
        results = {}
        for review in reviews:
            try:
                topics = self.process_review(review)
                results[review.review_id] = topics
            except Exception as e:
                logger.error(f"Error processing review {review.review_id}: {e}")
                results[review.review_id] = ["error"]
        return results
