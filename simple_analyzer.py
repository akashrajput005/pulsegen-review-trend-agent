import os
import json
from datetime import datetime, timedelta
from collections import defaultdict
import spacy

class SimpleReviewAnalyzer:
    def __init__(self):
        print("Loading language model...")
        self.nlp = spacy.load('en_core_web_sm')
        self.topics = defaultdict(list)
        
    def extract_topics(self, review_text):
        """Extract simple noun phrases as topics"""
        doc = self.nlp(review_text.lower())
        topics = []
        
        # Simple noun phrase extraction
        for chunk in doc.noun_chunks:
            if len(chunk.text.split()) > 1:  # Only multi-word phrases
                topics.append(chunk.text)
                
        return list(set(topics))  # Remove duplicates
    
    def analyze_reviews(self, reviews):
        """Analyze a list of reviews and group by topics"""
        print(f"Analyzing {len(reviews)} reviews...")
        for review in reviews:
            review_text = review.get('content', '')
            review_id = review.get('reviewId', str(hash(review_text)))
            
            topics = self.extract_topics(review_text)
            for topic in topics:
                self.topics[topic].append({
                    'review_id': review_id,
                    'text': review_text,
                    'score': review.get('score', 0),
                    'date': review.get('at', datetime.now().isoformat())
                })
        
        return self.topics
    
    def generate_report(self, output_dir="output"):
        """Generate a simple report of topics and their counts"""
        print("Generating report...")
        os.makedirs(output_dir, exist_ok=True)
        
        # Sort topics by number of occurrences
        sorted_topics = sorted(self.topics.items(), 
                             key=lambda x: len(x[1]), 
                             reverse=True)
        
        report = {
            "generated_at": datetime.now().isoformat(),
            "total_reviews": sum(len(reviews) for _, reviews in self.topics.items()),
            "unique_topics": len(self.topics),
            "topics": []
        }
        
        for topic, reviews in sorted_topics:
            avg_score = sum(r['score'] for r in reviews) / len(reviews) if reviews else 0
            report["topics"].append({
                "topic": topic,
                "count": len(reviews),
                "average_score": round(avg_score, 2),
                "example_review": reviews[0]['text'] if reviews else ""
            })
        
        # Save report
        report_path = os.path.join(output_dir, "analysis_report.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
            
        print(f"\nAnalysis complete! Report saved to {report_path}")
        return report_path

def create_sample_reviews():
    """Create sample review data for testing"""
    base_date = datetime.now()
    reviews = []
    
    sample_reviews = [
        ("Great app! Very easy to use and fast delivery.", 5),
        ("App keeps crashing when I try to check out.", 2),
        ("The user interface is very intuitive.", 4),
        ("Delivery was late and food was cold.", 1),
        ("Excellent customer service and quick response.", 5),
        ("The app is slow and unresponsive.", 2),
        ("Love the new update with dark mode!", 5),
        ("Can't log in after the latest update.", 1),
        ("Best food delivery app I've used so far.", 5),
        ("Order was incorrect and customer service was unhelpful.", 1)
    ]
    
    for i, (text, score) in enumerate(sample_reviews):
        reviews.append({
            "reviewId": f"rev_{i}",
            "content": text,
            "score": score,
            "at": (base_date - timedelta(days=i)).isoformat()
        })
    
    return reviews

def main():
    print("=== Simple Review Analyzer ===\n")
    
    # Create analyzer instance
    analyzer = SimpleReviewAnalyzer()
    
    # Generate sample reviews
    print("Generating sample review data...")
    reviews = create_sample_reviews()
    
    # Analyze reviews
    analyzer.analyze_reviews(reviews)
    
    # Generate and save report
    report_path = analyzer.generate_report()
    
    # Print summary
    print("\n=== Analysis Summary ===")
    with open(report_path, 'r') as f:
        report = json.load(f)
        print(f"\nTotal Reviews: {report['total_reviews']}")
        print(f"Unique Topics Found: {report['unique_topics']}\n")
        
        print("Top 5 Most Common Topics:")
        print("-" * 50)
        for i, topic in enumerate(report['topics'][:5], 1):
            print(f"{i}. {topic['topic']}")
            print(f"   Reviews: {topic['count']}")
            print(f"   Avg. Score: {topic['average_score']}/5")
            print(f"   Example: {topic['example_review'][:80]}...")
            print("-" * 50)

if __name__ == "__main__":
    main()
