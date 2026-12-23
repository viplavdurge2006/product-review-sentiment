# Product Review Sentiment Classifier

A Python/Scikit-learn application that classifies product reviews as **Positive** or **Negative** using TF-IDF features and Logistic Regression.

## Project files

- `sentiment_app.py` — training, evaluation, model saving, and prediction
- `requirements.txt` — Python dependencies
- `Product_Review_Sentiment.ipynb` — Google Colab notebook

## Setup

```bash
python -m pip install -r requirements.txt
python sentiment_app.py
```

## Use a custom CSV

Your CSV should contain two columns:

| review | sentiment |
|---|---|
| The product is excellent | positive |
| It stopped working quickly | negative |

Sentiment can also use numeric values: `1` for positive and `0` for negative.

```bash
python sentiment_app.py --csv reviews.csv
```

The trained pipeline is saved to `sentiment_model.joblib`.

## Google Colab

Open `Product_Review_Sentiment.ipynb` in Google Colab and run all cells. Upload a CSV containing `review` and `sentiment` columns when prompted, or run the notebook with the included sample data.
