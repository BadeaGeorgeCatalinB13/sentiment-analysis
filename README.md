# sentiment-analysis

A Logistic Regression classifier that labels movie reviews as positive or negative, trained on TF-IDF features.

## How it works

- Loads review text and sentiment labels (see Dataset below).
- Splits the data 80/20 into train/test sets.
- Vectorizes the text with scikit-learn's `TfidfVectorizer` (English stop words removed, `max_df=0.7`).
- Trains a `LogisticRegression` model on the TF-IDF features.
- Evaluates on the held-out test set and prints accuracy + a full classification report.
- Persists the fitted vectorizer and model with `joblib` (`tfidf_vectorizer.pkl`, `logistic_regression_model.pkl`) and demonstrates reloading them to predict on new sample reviews.

## Dataset

The notebook first tries to download the [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) from Kaggle via `kagglehub`. This requires your own Kaggle API credentials in `~/.kaggle/kaggle.json` (see [Kaggle API docs](https://www.kaggle.com/docs/api)) — no credentials are included in this repo.

If the Kaggle download fails or no credentials are configured, the notebook automatically falls back to NLTK's built-in `movie_reviews` corpus (2,000 reviews), which `nltk.download('movie_reviews')` fetches on first run.

## Headline result

On the 50K IMDB dataset (20% test split, 10,000 reviews): **accuracy 0.894**.

```
              precision    recall  f1-score   support

    negative       0.91      0.88      0.89      4961
    positive       0.88      0.91      0.90      5039

    accuracy                           0.89     10000
   macro avg       0.89      0.89      0.89     10000
weighted avg       0.89      0.89      0.89     10000
```

## Requirements

- Python 3
- `pandas`, `numpy`, `nltk`, `scikit-learn`, `joblib`
- `kagglehub` (optional, only needed for the Kaggle-hosted dataset)

```bash
pip install pandas numpy nltk scikit-learn joblib kagglehub
```

## Usage

1. (Optional) Set up Kaggle API credentials at `~/.kaggle/kaggle.json` to use the full 50K-review dataset. Without it, the notebook uses the smaller NLTK corpus automatically.
2. Run `SENTIMENT-ANALYSIS.ipynb` top to bottom.
3. The notebook prints accuracy and a classification report on the test set, then saves `tfidf_vectorizer.pkl` and `logistic_regression_model.pkl` to the working directory (both are generated artifacts, not tracked in this repo — see `.gitignore`).
4. The last cells reload the saved vectorizer/model and predict sentiment for two sample reviews, demonstrating the save/reload cycle works.
