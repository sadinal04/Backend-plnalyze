from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
import importlib.util
import pandas as pd
from datetime import datetime
import json

# --- Import backend 1 (Serpo/Evaluasi) ---
backend1_path = os.path.join(os.path.dirname(__file__), 'backend', 'api_inference.py')
spec1 = importlib.util.spec_from_file_location('backend1', backend1_path)
backend1 = importlib.util.module_from_spec(spec1)
sys.modules['backend1'] = backend1
spec1.loader.exec_module(backend1)

# --- Import backend 2 (Forecasting) ---
forecasting_path = os.path.join(os.path.dirname(__file__), 'Forecast-PLN', 'app', 'main.py')
spec2 = importlib.util.spec_from_file_location('forecasting', forecasting_path)
forecasting = importlib.util.module_from_spec(spec2)
sys.modules['forecasting'] = forecasting
spec2.loader.exec_module(forecasting)

app = FastAPI(title="PLN Backend Unified API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount backend 1 (serpo/evaluasi)
app.mount("/serpo", backend1.app)

# Mount backend 2 (forecasting)
app.mount("/forecasting", forecasting.app)

@app.get("/")
def root():
    return {"message": "PLN Backend API is running. Access /serpo or /forecasting for each service."}

@app.get("/sentiment-analysis")
def get_sentiment_analysis():
    try:
        # Load CSV data
        csv_path = os.path.join(os.path.dirname(__file__), 'pln_reviews_classified_results.csv')
        df = pd.read_csv(csv_path)
        
        # Convert 'at' column to datetime
        df['at'] = pd.to_datetime(df['at'])
        df['year'] = df['at'].dt.year
        df['month'] = df['at'].dt.month
        
        # Overall sentiment distribution
        sentiment_counts = df['sentiment_label'].value_counts()
        total_reviews = len(df)
        
        # Sentiment by year
        sentiment_by_year = df.groupby(['year', 'sentiment_label']).size().unstack(fill_value=0)
        yearly_data = []
        for year in sentiment_by_year.index:
            yearly_data.append({
                'year': int(year),
                'positive': int(sentiment_by_year.loc[year].get('positive', 0)),
                'negative': int(sentiment_by_year.loc[year].get('negative', 0))
            })
        
        # Category distribution dengan breakdown sentiment
        category_counts = df['predicted_category_label'].value_counts()
        categories = []
        for category, count in category_counts.items():
            category_df = df[df['predicted_category_label'] == category]
            positive_count = len(category_df[category_df['sentiment_label'] == 'positive'])
            negative_count = len(category_df[category_df['sentiment_label'] == 'negative'])
            
            categories.append({
                'name': category,
                'count': int(count),
                'percentage': round((count / total_reviews) * 100, 2),
                'positive_count': positive_count,
                'negative_count': negative_count,
                'positive_percentage': round((positive_count / count) * 100, 1) if count > 0 else 0,
                'negative_percentage': round((negative_count / count) * 100, 1) if count > 0 else 0
            })
        
        # Get sample texts for each sentiment and category
        samples = {}
        for sentiment in ['positive', 'negative']:
            sentiment_df = df[df['sentiment_label'] == sentiment]
            samples[sentiment] = sentiment_df['text'].head(10).tolist()
        
        # Category samples dengan lebih banyak data
        category_samples = {}
        for category in df['predicted_category_label'].unique():
            category_df = df[df['predicted_category_label'] == category]
            # Ambil 50 sample untuk setiap kategori (25 positive, 25 negative jika ada)
            positive_samples = category_df[category_df['sentiment_label'] == 'positive'][['text', 'sentiment_label']].head(25)
            negative_samples = category_df[category_df['sentiment_label'] == 'negative'][['text', 'sentiment_label']].head(25)
            
            # Gabungkan dan acak
            all_samples = pd.concat([positive_samples, negative_samples])
            category_samples[category] = all_samples.sample(frac=1).to_dict('records')
        
        return {
            'total_reviews': total_reviews,
            'sentiment_distribution': {
                'positive': int(sentiment_counts.get('positive', 0)),
                'negative': int(sentiment_counts.get('negative', 0))
            },
            'yearly_trends': yearly_data,
            'categories': categories,
            'samples': samples,
            'category_samples': category_samples
        }
        
    except Exception as e:
        return {
            'error': str(e),
            'total_reviews': 0,
            'sentiment_distribution': {'positive': 0, 'negative': 0},
            'yearly_trends': [],
            'categories': [],
            'samples': {'positive': [], 'negative': []},
            'category_samples': {}
        }
