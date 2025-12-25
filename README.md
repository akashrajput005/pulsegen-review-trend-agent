# Google Play Store Review Trend Analyzer

An AI-powered tool for analyzing trends in Google Play Store reviews. This tool extracts topics from app reviews, consolidates similar topics using semantic similarity, and generates trend reports over time.

## Features

- **Topic Extraction**: Extracts key topics from app reviews using rule-based and LLM-based approaches
- **Semantic Consolidation**: Uses sentence embeddings to group similar topics together
- **Trend Analysis**: Generates time-series data of topic frequencies
- **Efficient Processing**: Handles large volumes of reviews with batch processing
- **Persistence**: Saves review data and topic models for future analysis

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/play-store-review-analyzer.git
   cd play-store-review-analyzer
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage

Analyze reviews for a specific app (e.g., Swiggy):

```bash
python main.py com.swiggy.android --days 30
```

### Command Line Arguments

- `app_id`: (Required) Google Play Store app ID (e.g., `com.swiggy.android`)
- `--days`: Number of days of reviews to analyze (default: 30)
- `--force-refresh`: Force refresh of cached review data
- `--output-dir`: Directory to store output files (default: 'data')

### Example: Analyze Zomato Reviews

```bash
python main.py com.application.zomato --days 60 --output-dir ./zomato_data
```

## Output

The tool generates the following output files:

- `data/{app_id}_reviews.json`: Raw review data from the Play Store
- `data/{app_id}_topics.json`: Consolidated topics and their metadata
- `data/{app_id}_trends.csv`: Time-series data of topic frequencies
- `review_analysis.log`: Log file with detailed processing information

## How It Works

1. **Data Collection**: Fetches reviews from the Google Play Store using `google-play-scraper`
2. **Topic Extraction**: Identifies key topics in each review using rule-based patterns
3. **Topic Consolidation**: Uses sentence embeddings to group similar topics together
4. **Trend Analysis**: Computes daily frequencies for each topic category
5. **Reporting**: Generates a CSV file with the trend data

## Advanced Configuration

### Using LLM for Topic Extraction

For more accurate topic extraction, you can enable the LLM-based approach by modifying `main.py`:

```python
# In main.py, change this line:
self.extractor = TopicExtractor(use_llm=True)  # Set to True for better accuracy
```

Note: This requires an OpenAI API key set in your environment variables as `OPENAI_API_KEY`.

### Adjusting Topic Similarity Threshold

To change how aggressively topics are merged, modify the threshold in `agent/consolidator.py`:

```python
# In TopicConsolidator class
def find_similar_topic(self, topic_name: str, threshold: float = 0.85):
    # Higher threshold = more similar topics required for merging
    # Lower threshold = more aggressive merging
```

## Dependencies

- python >= 3.8
- google-play-scraper
- sentence-transformers
- pandas
- numpy
- tqdm
- openai (optional, for LLM-based extraction)

## License

MIT License - See [LICENSE](LICENSE) for details.
