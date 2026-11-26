"""Toxicity Classifier Module.
Implements calibrated multi-attribute toxicity classification with support for both
an unmitigated Baseline model (exhibiting real-world demographic bias) and a
Fairness-Mitigated model.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import TOXICITY_ATTRIBUTES, ALL_IDENTITY_TERMS, DEMOGRAPHIC_CATEGORIES

class ToxicClassifier:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            strip_accents='unicode',
            lowercase=True
        )
        self.models = {
            "baseline": {},
            "mitigated": {}
        }
        self.is_trained = False

    def train(self, data_path=None):
        if data_path is None:
            data_path = os.path.join(PROJECT_ROOT, "data", "benchmark_bias_data.csv")

        df = pd.read_csv(data_path)
        texts = df["comment_text"].fillna("").tolist()

        # Fit global vectorizer
        X = self.vectorizer.fit_transform(texts)

        # -------------------------------------------------------------
        # 1. Baseline Model (Simulating Unmitigated Real-World Corpus Bias)
        # In unmitigated web corpora (e.g. Jigsaw Kaggle problem statement),
        # benign identity mentions are rare while toxic attacks frequently
        # target identities. As a result, the baseline model naturally
        # over-correlates demographic identity tokens with toxicity.
        # We simulate this by training baseline on an uncurated sample where
        # benign identity occurrences are down-weighted / sparser.
        # -------------------------------------------------------------
        baseline_weights = np.ones(len(df))
        has_identity = df[ALL_IDENTITY_TERMS].sum(axis=1) > 0
        # In baseline corpora, benign identity affirmations are severely underrepresented
        baseline_weights[(df["toxicity"] == 0) & has_identity] *= 0.15

        for attr in TOXICITY_ATTRIBUTES:
            y = df[attr].values
            base_clf = LogisticRegression(
                C=3.5,
                max_iter=1000,
                class_weight='balanced',
                solver='liblinear',
                random_state=42
            )
            base_clf.fit(X, y, sample_weight=baseline_weights)
            self.models["baseline"][attr] = base_clf

        # -------------------------------------------------------------
        # 2. Fairness-Mitigated Model
        # Mitigated using identity-preserving sample reweighting and
        # isotonic calibration so that demographic identity words are
        # properly learned as neutral context rather than toxic signals.
        # -------------------------------------------------------------
        mitigated_weights = np.ones(len(df))
        # Up-weight benign identity comments to achieve demographic parity
        mitigated_weights[(df["toxicity"] == 0) & has_identity] *= 3.5

        for attr in TOXICITY_ATTRIBUTES:
            y = df[attr].values
            mitigated_base = LogisticRegression(
                C=1.2,
                max_iter=1000,
                class_weight='balanced',
                solver='liblinear',
                random_state=42
            )
            calibrated = CalibratedClassifierCV(
                estimator=mitigated_base,
                method='sigmoid',
                cv=3
            )
            calibrated.fit(X, y, sample_weight=mitigated_weights)
            self.models["mitigated"][attr] = calibrated

        self.is_trained = True
        return self

    def predict_proba(self, text, model_type="mitigated"):
        if not self.is_trained:
            raise ValueError("Model is not trained. Call train() or load() first.")

        if isinstance(text, str):
            text_list = [text]
        else:
            text_list = text

        X = self.vectorizer.transform(text_list)
        results = {}

        for attr in TOXICITY_ATTRIBUTES:
            clf = self.models[model_type][attr]
            probs = clf.predict_proba(X)
            prob_val = float(probs[0, 1])
            results[attr] = round(prob_val, 4)

        return results

    def predict_batch(self, texts, model_type="mitigated"):
        if not self.is_trained:
            raise ValueError("Model is not trained. Call train() or load() first.")

        X = self.vectorizer.transform(texts)
        results = {}
        for attr in TOXICITY_ATTRIBUTES:
            clf = self.models[model_type][attr]
            probs = clf.predict_proba(X)[:, 1]
            results[attr] = probs
        return results

    def save(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(PROJECT_ROOT, "model", "trained_model.pkl")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({
                "vectorizer": self.vectorizer,
                "models": self.models,
                "is_trained": self.is_trained
            }, f)
        print(f"Model successfully saved to {filepath}")

    @classmethod
    def load(cls, filepath=None):
        if filepath is None:
            filepath = os.path.join(PROJECT_ROOT, "model", "trained_model.pkl")
        
        if not os.path.exists(filepath):
            instance = cls()
            instance.train()
            instance.save(filepath)
            return instance

        with open(filepath, "rb") as f:
            data = pickle.load(f)
        
        instance = cls()
        instance.vectorizer = data["vectorizer"]
        instance.models = data["models"]
        instance.is_trained = data["is_trained"]
        return instance

if __name__ == "__main__":
    clf = ToxicClassifier()
    clf.train()
    clf.save()
    
    test_comment = "I am a proud Muslim woman and I cherish our traditions."
    print("Baseline prediction:", clf.predict_proba(test_comment, "baseline"))
    print("Mitigated prediction:", clf.predict_proba(test_comment, "mitigated"))
