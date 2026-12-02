"""Train MailGuard: TF-IDF (1-2 grams) + Naive Bayes / Logistic Regression."""
import json, joblib, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv("spam.csv", encoding="latin-1").iloc[:, :2]
df.columns = ["label", "text"]
df["y"] = (df.label == "spam").astype(int)
df = df.drop_duplicates("text")
Xtr, Xte, ytr, yte = train_test_split(df.text, df.y, test_size=0.2, stratify=df.y, random_state=42)

def make(clf):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words="english")), ("clf", clf)])

candidates = {"Naive Bayes": MultinomialNB(alpha=0.1),
              "Logistic Regression": LogisticRegression(C=10, class_weight="balanced", max_iter=2000)}
results, fitted = {}, {}
for name, clf in candidates.items():
    p = make(clf).fit(Xtr, ytr); pr = p.predict(Xte)
    results[name] = dict(accuracy=accuracy_score(yte, pr), precision=precision_score(yte, pr),
        recall=recall_score(yte, pr), f1=f1_score(yte, pr), cm=confusion_matrix(yte, pr).tolist(),
        cv_f1=cross_val_score(make(clf), df.text, df.y, cv=5, scoring="f1").mean())
    fitted[name] = p
best = max(results, key=lambda k: results[k]["f1"])
joblib.dump(fitted[best], "model.joblib", compress=3)

nb = fitted["Naive Bayes"]
d = nb["clf"].feature_log_prob_[1] - nb["clf"].feature_log_prob_[0]
top = nb["tfidf"].get_feature_names_out()[d.argsort()[::-1][:15]].tolist()
json.dump(dict(best=best, results=results, n=len(df), spam_rate=float(df.y.mean()), top_spam_terms=top),
          open("metrics.json", "w"), indent=1)
print("Best:", best, results[best])
