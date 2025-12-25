import os
import json
from datetime import datetime, timedelta
import pandas as pd
from agent.extractor import TopicExtractor
from agent.consolidator import TopicConsolidator

def create_mock_reviews():
    """Create a list of mock reviews for testing."""
    base_date = datetime.now()
    reviews = []
    
    # Positive reviews
    for i in range(5):
        reviews.append({
            'reviewId': f'p{i}',
            'content': 'Great app! Very easy to use and fast delivery.',
            'score': 5,
            'at': (base_date - timedelta(days=i)).isoformat()
        })
    
    # Negative reviews
    for i in range(3):
        reviews.append({
            'reviewId': f'n{i}',
            'content': 'App keeps crashing when I try to check out. Very frustrating!',
            'score': 2,
            'at': (base_date - timedelta(days=i*2)).isoformat()
        })
    
    # Neutral reviews
    for i in range(2):
        reviews.append({
            'reviewId': f'u{i}',
            'content': 'The app is okay, but could use some improvements in the search function.',
            'score': 3,
            'at': (base_date - timedelta(days=i*3)).isoformat()
        })
    
    return reviews

def run_test_analysis():
    """Run analysis on mock data."""
    print("Starting test analysis with mock data...")
    
    # Create test data directory
    os.makedirs('test_data', exist_ok=True)
    
    # Initialize components
    extractor = TopicExtractor(use_llm=False)
    consolidator = TopicConsolidator(storage_path='test_data/test_topics.json')
    
    # Generate and save mock reviews
    reviews = create_mock_reviews()
    with open('test_data/test_reviews.json', 'w') as f:
        json.dump(reviews, f, indent=2)
    
    # Process reviews
    for review_data in reviews:
        review = {
            'review_id': review_data['reviewId'],
            'content': review_data['content'],
            'score': review_data['score'],
            'date': review_data['at']
        }
        
        # Extract topics
        topics = extractor.process_review(review)
        print(f"\nReview: {review['content']}")
        print(f"Extracted topics: {topics}")
        
        # Consolidate topics
        consolidator.process_review_topics(review['review_id'], topics)
    
    # Print consolidated topics
    print("\nConsolidated Topics:")
    for topic_id, topic in consolidator.topics.items():
        print(f"- {topic.name} (ID: {topic_id}, Reviews: {len(topic.review_ids)})")
    
    # Save results
    consolidator.save_topics()
    print("\nTest analysis complete! Check the 'test_data' directory for results.")

if __name__ == "__main__":
    run_test_analysis()
