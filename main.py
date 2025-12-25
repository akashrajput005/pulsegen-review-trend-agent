#!/usr/bin/env python3
"""
Google Play Store Review Trend Analyzer

This script analyzes trends in Google Play Store reviews by extracting and consolidating topics
from user reviews over time.
"""
import os
import sys
import logging
import argparse
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
from google_play_scraper import app, Sort, reviews_all

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from agent.extractor import TopicExtractor, Review
from agent.consolidator import TopicConsolidator
from agent.embeddings import EmbeddingManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('review_analysis.log')
    ]
)
logger = logging.getLogger(__name__)

class ReviewAnalyzer:
    """Main class for analyzing Google Play Store reviews."""
    
    def __init__(self, app_id: str, storage_dir: str = "data"):
        """Initialize the analyzer.
        
        Args:
            app_id: Google Play Store app ID (e.g., 'com.swiggy.android')
            storage_dir: Directory to store data and results
        """
        self.app_id = app_id
        self.storage_dir = storage_dir
        
        # Create storage directory if it doesn't exist
        os.makedirs(storage_dir, exist_ok=True)
        
        self.reviews_file = os.path.join(storage_dir, f"{app_id}_reviews.json")
        self.topics_file = os.path.join(storage_dir, f"{app_id}_topics.json")
        self.trends_file = os.path.join(storage_dir, f"{app_id}_trends.csv")
        
        # Create storage directory if it doesn't exist
        os.makedirs(storage_dir, exist_ok=True)
        
        # Initialize components
        self.extractor = TopicExtractor(use_llm=False)  # Set to True for better accuracy
        self.consolidator = TopicConsolidator(storage_path=self.topics_file)
    
    def fetch_reviews(self, days: int = 30, lang: str = 'en', country: str = 'us') -> List[Dict[str, Any]]:
        """Fetch reviews from Google Play Store.
        
        Args:
            days: Number of days of reviews to fetch
            lang: Language code (e.g., 'en')
            country: Country code (e.g., 'us')
            
        Returns:
            List of review dictionaries
        """
        logger.info(f"Fetching reviews for app: {self.app_id}")
        
        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days)
        
        try:
            # Fetch reviews
            reviews = reviews_all(
                self.app_id,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                filter_score_with=None,  # Get all scores
            )
            
            # Filter by date
            filtered_reviews = [
                r for r in reviews 
                if start_date.timestamp() <= r['at'].timestamp() <= end_date.timestamp()
            ]
            
            logger.info(f"Fetched {len(filtered_reviews)} reviews from {start_date.date()} to {end_date.date()}")
            return filtered_reviews
            
        except Exception as e:
            logger.error(f"Error fetching reviews: {e}")
            return []
    
    def process_reviews(self, reviews_data: List[Dict[str, Any]]) -> None:
        """Process reviews and extract/consolidate topics.
        
        Args:
            reviews_data: List of review dictionaries from the Play Store
        """
        logger.info("Processing reviews and extracting topics...")
        
        # Convert to Review objects
        reviews = [
            Review(
                review_id=str(r['reviewId']),
                content=r['content'],
                score=r['score'],
                date=r['at'].strftime('%Y-%m-%d')
            )
            for r in reviews_data
        ]
        
        # Process in batches (to handle memory for large datasets)
        batch_size = 100
        for i in range(0, len(reviews), batch_size):
            batch = reviews[i:i + batch_size]
            
            # Extract topics
            review_topics = self.extractor.batch_process(batch)
            
            # Consolidate topics
            for review_id, topics in review_topics.items():
                self.consolidator.process_review_topics(review_id, topics)
            
            logger.info(f"Processed {min(i + batch_size, len(reviews))}/{len(reviews)} reviews")
    
    def generate_trends_report(self, days: int = 30) -> pd.DataFrame:
        """Generate a trends report for the specified number of days.
        
        Args:
            days: Number of days to include in the report
            
        Returns:
            DataFrame with the trends data
        """
        end_date = datetime.now().strftime('%Y-%m-%d')
        start_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
        
        logger.info(f"Generating trends report from {start_date} to {end_date}")
        
        # Generate and save trends
        self.consolidator.save_trends_to_csv(self.trends_file, start_date, end_date)
        
        # Load and return the trends data
        if os.path.exists(self.trends_file):
            return pd.read_csv(self.trends_file, index_col=0)
        return pd.DataFrame()
    
    def run_analysis(self, days: int = 30, force_refresh: bool = False) -> None:
        """Run the complete analysis pipeline.
        
        Args:
            days: Number of days of reviews to analyze
            force_refresh: If True, fetch fresh data even if cached data exists
        """
        # Check if we have cached reviews
        reviews_data = None
        if not force_refresh and os.path.exists(self.reviews_file):
            try:
                import json
                with open(self.reviews_file, 'r', encoding='utf-8') as f:
                    reviews_data = json.load(f)
                logger.info(f"Loaded {len(reviews_data)} reviews from cache")
            except Exception as e:
                logger.warning(f"Error loading cached reviews: {e}")
        
        # Fetch fresh reviews if needed
        if reviews_data is None:
            reviews_data = self.fetch_reviews(days=days)
            # Cache the reviews
            if reviews_data:
                import json
                with open(self.reviews_file, 'w', encoding='utf-8') as f:
                    json.dump(reviews_data, f, default=str, ensure_ascii=False, indent=2)
        
        if not reviews_data:
            logger.error("No reviews to process")
            return
        
        # Process reviews and generate trends
        self.process_reviews(reviews_data)
        trends_df = self.generate_trends_report(days)
        
        # Print summary
        if not trends_df.empty:
            print("\nTrends Summary:")
            print("-" * 50)
            print(trends_df.tail(10))  # Show most recent trends
            print(f"\nFull report saved to: {os.path.abspath(self.trends_file)}")

def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Analyze Google Play Store review trends.')
    parser.add_argument('app_id', help='Google Play Store app ID (e.g., com.swiggy.android)')
    parser.add_argument('--days', type=int, default=30, help='Number of days of reviews to analyze (default: 30)')
    parser.add_argument('--force-refresh', action='store_true', help='Force refresh of cached data')
    parser.add_argument('--output-dir', default='data', help='Directory to store output files')
    return parser.parse_args()

def main() -> None:
    """Main entry point."""
    args = parse_arguments()
    
    logger.info(f"Starting analysis for app: {args.app_id}")
    
    try:
        analyzer = ReviewAnalyzer(args.app_id, storage_dir=args.output_dir)
        analyzer.run_analysis(days=args.days, force_refresh=args.force_refresh)
        logger.info("Analysis completed successfully")
    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
