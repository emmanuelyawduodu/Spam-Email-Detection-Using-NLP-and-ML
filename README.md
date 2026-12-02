<p align="center"><img src="assets/banner.png" alt="MailGuard banner"/></p>

# 🛡️ MailGuard - Email Spam Protection 

An end-to-end machine-learning app that classifies messages as **spam or ham**, explains *why*, and ships as a polished Streamlit dashboard.

## ✨ Features
- Real-time result with spam probability and a progress gauge
- Explainability: highlights the words pushing a message toward spam, plus heuristic red flags (links, long numbers, money, CAPS)
- Model Insights tab: metrics, model comparison, confusion matrix, top spam terms
- Reproducible training script (`train.py`) and saved pipeline (`model.joblib`)

## 🧠 Approach
| Step | Choice |
|---|---|
| Data | SMS Spam Collection, 5,169 unique messages after de-duplication (~13% spam) |
| Features | TF-IDF, 1-2 grams, English stop-words, sublinear TF, `min_df=2` |
| Models | Multinomial Naive Bayes vs Logistic Regression (balanced) |
| Validation | Stratified 80/20 split + 5-fold cross-validated F1 |

## 📈 Results (Naive Bayes)
| Metric | Score |
|---|---|
| Accuracy | 98.3% |
| Precision (spam) | 97.5% |
| Recall (spam) | 88.5% |
| F1 | 0.928 |
| 5-fold CV F1 | 0.937 |

Duplicates were removed before splitting to avoid train/test leakage, so these numbers are more honest than a raw split. Only 3 legitimate messages were wrongly flagged in the test set.

<p align="center"><img src="assets/confusion_matrix.png" width="320"/></p>

## 🚀 Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
# optional: retrain
python train.py
```

## ☁️ Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **New app**, pick the repo, main file `app.py`.
3. In **Advanced settings**, choose Python 3.12 (newer versions may not have scikit-learn builds).
4. Deploy. The pinned `scikit-learn` version matches the saved model.

## 📁 Structure
```
app.py  train.py  model.joblib  metrics.json  spam.csv
requirements.txt  .streamlit/config.toml  assets/
```

## ⚠️ Limitations & next steps
- Trained on English SMS; real email needs a dataset such as Enron/SpamAssassin.
- Ideas: transformer embeddings (DistilBERT), threshold tuning, URL/header features, FastAPI endpoint, Docker.

## 👤 Author
Based on the original project by Emmanuel Duodu; redesigned and extended. Add your name and links here.
