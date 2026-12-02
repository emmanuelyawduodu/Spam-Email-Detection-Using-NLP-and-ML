import json, re
from pathlib import Path
import joblib, pandas as pd, streamlit as st

BASE = Path(__file__).parent
st.set_page_config(page_title="MailGuard | Spam Detector", page_icon="🛡️", layout="wide")

@st.cache_resource
def load():
    return joblib.load(BASE / "model.joblib"), json.loads((BASE / "metrics.json").read_text())
model, M = load()
best = M["results"][M["best"]]

def top_spam_terms(n=15):
    tf, clf = model["tfidf"], model["clf"]
    if hasattr(clf, "feature_log_prob_"):
        w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        w = clf.coef_[0]
    return list(tf.get_feature_names_out()[w.argsort()[::-1][:n]])

st.markdown("""<style>
.block-container{padding-top:1.5rem;max-width:1100px}
.result{border-radius:16px;padding:1.4rem 1.6rem;color:#fff;margin:.5rem 0 1rem}
.spam{background:linear-gradient(135deg,#dc2626,#9f1239)}
.ham{background:linear-gradient(135deg,#059669,#0e7490)}
.result h2{margin:0;color:#fff}
.chip{display:inline-block;padding:2px 10px;margin:2px;border-radius:99px;background:#fee2e2;color:#991b1b;font-size:.85rem}
</style>""", unsafe_allow_html=True)

st.image(str(BASE / "assets" / "banner.png"), use_container_width=True)
tab1, tab2, tab3 = st.tabs(["🔍 Detector", "📊 Model Insights", "ℹ️ About"])

EXAMPLES = {
 "Prize scam": "WINNER!! You have been selected to receive a £900 prize reward. Call 09061701461 now to claim. Claim code KL341.",
 "Friendly message": "Hey, are we still meeting for lunch tomorrow? I'll bring the notes from class.",
 "Free ringtone": "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121 to receive entry question. T&Cs apply.",
 "Work update": "Hi team, the report is attached. Let's review it during Thursday's meeting at 10am.",
}

with tab1:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.subheader("Paste a message")
        pick = st.selectbox("Try an example", ["(none)"] + list(EXAMPLES))
        text = st.text_area("Message text", value=EXAMPLES.get(pick, ""), height=180, placeholder="Paste an email or SMS here...")
        go = st.button("Analyze message", type="primary", use_container_width=True)
    with c2:
        st.subheader("Result")
        if go and text.strip():
            p = float(model.predict_proba([text])[0][1])
            spam = p >= 0.5
            cls, label, icon = ("spam", "SPAM DETECTED", "🚨") if spam else ("ham", "LOOKS SAFE (HAM)", "✅")
            st.markdown(f'<div class="result {cls}"><h2>{icon} {label}</h2><p>Spam probability: <b>{p:.1%}</b></p></div>', unsafe_allow_html=True)
            st.progress(min(max(p, 0.0), 1.0))
            tf, clf = model["tfidf"], model["clf"]
            X = tf.transform([text]); names = tf.get_feature_names_out()
            idx = X.nonzero()[1]
            w = clf.feature_log_prob_[1] - clf.feature_log_prob_[0] if hasattr(clf, "feature_log_prob_") else clf.coef_[0]
            hits = sorted(((names[i], float(w[i] * X[0, i])) for i in idx), key=lambda t: -t[1])
            hot = [h for h in hits if h[1] > 0][:8]
            if hot:
                st.caption("Words pushing toward spam")
                st.markdown(" ".join(f'<span class="chip">{k}</span>' for k, _ in hot), unsafe_allow_html=True)
            flags = []
            if re.search(r"https?://|www\.", text, re.I): flags.append("contains a link")
            if re.search(r"\d{5,}", text): flags.append("long number / phone code")
            if re.search(r"[£$€]\s?\d", text): flags.append("money amount")
            if sum(c.isupper() for c in text) > 0.3 * max(1, len(text)): flags.append("excessive CAPS")
            if flags: st.warning("Heuristic red flags: " + ", ".join(flags))
        elif go:
            st.info("Enter some text first.")
        else:
            st.info("Results appear here.")

with tab2:
    st.subheader(f"Best model: {M['best']}")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{best['accuracy']:.1%}"); b.metric("Precision", f"{best['precision']:.1%}")
    c.metric("Recall", f"{best['recall']:.1%}"); d.metric("F1 (5-fold CV)", f"{best['cv_f1']:.1%}")
    l, r = st.columns(2)
    with l:
        st.markdown("**Model comparison**")
        st.dataframe(pd.DataFrame(M["results"]).T[["accuracy", "precision", "recall", "f1", "cv_f1"]].astype(float).style.format("{:.3f}"), use_container_width=True)
        st.markdown("**Top spam-indicating terms**")
        st.write(", ".join(M.get("top_spam_terms") or top_spam_terms()))
    with r:
        st.image(str(BASE / "assets" / "confusion_matrix.png"))
    st.caption(f"{M.get('n', 0):,} unique messages, {M.get('spam_rate', 0):.1%} spam, stratified 80/20 split.")

with tab3:
    st.markdown("""
**Pipeline:** text → TF-IDF (1-2 grams, stop-words removed, sublinear TF) → Multinomial Naive Bayes.

**Limits:** trained on the SMS Spam Collection (English SMS), so it can underperform on long, HTML-heavy email or phishing that uses polite language. Treat it as a learning/demo project, not a production filter.
""")
