import os
import sys
import json
from datetime import datetime, timedelta
from agent.extractor import TopicExtractor, Review
from agent.consolidator import TopicConsolidator

def create_test_reviews():
    """Create a list of test reviews with different topics and dates."""
    base_date = datetime.now()
    
    reviews = [
        {
            'reviewId': '1',
            'content': 'The app keeps crashing when I try to place an order. Very frustrating!',
            'score': 2,
            'at': base_date - timedelta(days=1)
        },
        {
            'reviewId': '2',
            'content': 'Great food delivery service! The app is easy to use and delivery is always on time.',
            'score': 5,
            'at': base_date - timedelta(days=2)
        },
        {
            'reviewId': '3',
            'content': 'The app crashes frequently, especially when browsing restaurants.',
            'score': 1,
            'at': base_date - timedelta(days=3)
        },
        {
            'reviewId': '4',
            'content': 'Delivery was late and the food was cold. Disappointed with the service.',
            'score': 2,
            'at': base_date - timedelta(days=4)
        },
        {
            'reviewId': '5',
            'content': 'The app is user-friendly and the delivery partners are very professional.',
            'score': 5,
            'at': base_date - timedelta(days=5)
        },
    ]
    
    # Convert datetime objects to strings for JSON serialization
    for review in reviews:
        review['at'] = review['at'].isoformat()
    
    return reviews

def test_topic_extraction():
    """Test topic extraction from sample reviews."""
    print("Testing topic extraction...")
    
    # Create test reviews
    test_reviews = create_test_reviews()
    
    # Initialize extractor
    extractor = TopicExtractor(use_llm=False)  # Use rule-based extraction for testing
    
    # Convert to Review objects
    reviews = [
        Review(
            review_id=r['reviewId'],
            content=r['content'],
            score=r['score'],
            date=r['at']
        )
        for r in test_reviews
    ]
    
    # Extract topics
    review_topics = extractor.batch_process(reviews)
    
    # Print results
    print("\nExtracted Topics:")
    for review_id, topics in review_topics.items():
        review = next(r for r in test_reviews if r['reviewId'] == review_id)
        print(f"\nReview (Score: {review['score']}): {review['content']}")
        print(f"Topics: {', '.join(topics)}")

def test_topic_consolidation():
    """Test topic consolidation with sample reviews."""
    print("\nTesting topic consolidation...")
    
    # Create test reviews
    test_reviews = create_test_reviews()
    
    # Initialize extractor and consolidator
    extractor = TopicExtractor(use_llm=False)
    consolidator = TopicConsolidator(storage_path="test_topics.json")
    
    # Process each review
    for review_data in test_reviews:
        review = Review(
            review_id=review_data['reviewId'],
            content=review_data['content'],
            score=review_data['score'],
            date=review_data['at']
        )
        
        # Extract topics
        topics = extractor.process_review(review)
        
        # Consolidate topics
        consolidator.process_review_topics(review.review_id, topics)
    
    # Print consolidated topics
    print("\nConsolidated Topics:")
    for topic_id, topic in consolidator.topics.items():
        print(f"- {topic.name} (ID: {topic_id}, Reviews: {len(topic.review_ids)})")
    
    # Clean up test file
    if os.path.exists("test_topics.json"):
        os.remove("test_topics.json")

if __name__ == "__main__":
    print("Starting tests...\n")
    test_topic_extraction()
    test_topic_consolidation()
    print("\nTests completed!")
