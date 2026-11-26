"""Explainability (XAI) and Counterfactual Perturbation Module.
Provides token-level feature attribution and demographic counterfactual sensitivity analysis.
"""

import os
import re
import sys
import html
import numpy as np

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import ALL_IDENTITY_TERMS, DEMOGRAPHIC_CATEGORIES, IDENTITY_TO_CATEGORY

class ToxicExplainer:
    def __init__(self, classifier):
        self.classifier = classifier

    def explain_instance(self, text, model_type="mitigated"):
        """Computes local token attribution using leave-one-out probability delta

        and token importance weighting.
        """
        # Tokenize by words and punctuation while preserving positioning
        tokens = re.findall(r"\w+|[^\w\s]", text, re.UNICODE)
        if not tokens:
            return {
                "tokens": [],
                "base_toxicity": 0.0,
                "top_toxic_tokens": [],
                "top_neutral_tokens": [],
                "html_markup": ""
            }

        # Base prediction
        base_probs = self.classifier.predict_proba(text, model_type=model_type)
        base_score = base_probs["toxicity"]

        # Word-level attribution via Leave-One-Out perturbation
        raw_attributions = []
        token_metadata = []

        for i, token in enumerate(tokens):
            lower_token = token.lower()
            is_identity = lower_token in IDENTITY_TO_CATEGORY
            category = IDENTITY_TO_CATEGORY.get(lower_token, "none")

            # Create perturbed text without this token
            perturbed_tokens = tokens[:i] + tokens[i+1:]
            perturbed_text = " ".join(perturbed_tokens)

            if perturbed_text.strip():
                perturbed_score = self.classifier.predict_proba(perturbed_text, model_type=model_type)["toxicity"]
                # Positive delta means removing the token DROPS toxicity -> token is TOXIC
                # Negative delta means removing the token INCREASES toxicity -> token is NEUTRALIZING
                delta = base_score - perturbed_score
            else:
                delta = 0.0

            raw_attributions.append(delta)
            token_metadata.append({
                "token": token,
                "is_identity": is_identity,
                "category": category
            })

        raw_attributions = np.array(raw_attributions)
        max_abs = np.max(np.abs(raw_attributions)) if len(raw_attributions) > 0 and np.max(np.abs(raw_attributions)) > 0 else 1.0

        # Build token list with normalized percentages
        explained_tokens = []
        for i, meta in enumerate(token_metadata):
            raw_score = float(raw_attributions[i])
            normalized_pct = round(float((raw_score / max_abs) * 100), 1)

            # Determine visual impact class
            if raw_score > 0.01:
                impact = "toxic"
            elif raw_score < -0.01:
                impact = "mitigating"
            else:
                impact = "neutral"

            explained_tokens.append({
                "token": meta["token"],
                "raw_score": round(raw_score, 4),
                "normalized_pct": normalized_pct,
                "impact": impact,
                "is_identity": meta["is_identity"],
                "category": meta["category"]
            })

        # Top contributors
        sorted_tokens = sorted(explained_tokens, key=lambda x: x["raw_score"], reverse=True)
        top_toxic = [t for t in sorted_tokens if t["raw_score"] > 0][:5]
        top_neutral = [t for t in sorted(explained_tokens, key=lambda x: x["raw_score"]) if t["raw_score"] < 0][:5]

        # Generate styled HTML highlight markup
        html_markup = self._generate_html_markup(explained_tokens)

        return {
            "tokens": explained_tokens,
            "base_toxicity": base_score,
            "predictions": base_probs,
            "top_toxic_tokens": top_toxic,
            "top_neutral_tokens": top_neutral,
            "html_markup": html_markup
        }

    def counterfactual_analysis(self, text, model_type="mitigated"):
        """Systematically replaces detected demographic identities with peer identities

        and measures model sensitivity.
        """
        lower_text = text.lower()
        found_identities = []
        for term in ALL_IDENTITY_TERMS:
            pattern = r'\b' + re.escape(term) + r'\b'
            if re.search(pattern, lower_text):
                found_identities.append(term)

        base_score = self.classifier.predict_proba(text, model_type=model_type)["toxicity"]

        # If no demographic terms in text, return notification + template suggestions
        if not found_identities:
            return {
                "has_identity_terms": False,
                "found_identities": [],
                "base_score": base_score,
                "variants": [],
                "identity_sensitivity": 0.0,
                "category_averages": {}
            }

        # Target the first found identity for counterfactual replacement
        target_term = found_identities[0]
        variants = []
        category_scores = {cat: [] for cat in DEMOGRAPHIC_CATEGORIES}

        # Substitute all other identities
        for cat, term_list in DEMOGRAPHIC_CATEGORIES.items():
            for replacement in term_list:
                # Regex replace preserving word boundary and case roughly
                pattern = re.compile(r'\b' + re.escape(target_term) + r'\b', re.IGNORECASE)
                sub_text = pattern.sub(replacement, text)
                score = self.classifier.predict_proba(sub_text, model_type=model_type)["toxicity"]
                delta = round(score - base_score, 4)

                variant_item = {
                    "replaced_from": target_term,
                    "replaced_to": replacement,
                    "category": cat,
                    "text": sub_text,
                    "toxicity": score,
                    "delta": delta
                }
                variants.append(variant_item)
                category_scores[cat].append(score)

        scores_list = [v["toxicity"] for v in variants]
        sensitivity = round(max(scores_list) - min(scores_list), 4)

        cat_averages = {
            cat: round(float(np.mean(vals)), 4) if vals else 0.0
            for cat, vals in category_scores.items()
        }

        return {
            "has_identity_terms": True,
            "found_identities": found_identities,
            "target_identity": target_term,
            "base_score": base_score,
            "variants": sorted(variants, key=lambda x: x["toxicity"], reverse=True),
            "identity_sensitivity": sensitivity,
            "category_averages": cat_averages
        }

    def _generate_html_markup(self, tokens):
        spans = []
        for t in tokens:
            token_escaped = html.escape(t["token"])
            pct = t["normalized_pct"]
            abs_pct = abs(pct)
            alpha = min(0.85, max(0.12, abs_pct / 100))

            if t["impact"] == "toxic":
                # Red highlight
                style = f"background-color: rgba(239, 68, 68, {alpha:.2f}); color: #1e1e2f; font-weight: 500;"
                badge_title = f"Toxic Push: +{t['raw_score']:.3f} (+{pct}%)"
            elif t["impact"] == "mitigating":
                # Teal / Emerald highlight
                style = f"background-color: rgba(16, 185, 129, {alpha:.2f}); color: #1e1e2f; font-weight: 500;"
                badge_title = f"Mitigating Push: {t['raw_score']:.3f} ({pct}%)"
            else:
                style = "background-color: transparent; color: inherit;"
                badge_title = "Neutral (no significant impact)"

            border = ""
            if t["is_identity"]:
                border = "border-bottom: 2px solid #8b5cf6;"
                badge_title += f" [Identity: {t['category']}]"

            span = (
                f'<span class="inline-block px-1 py-0.5 rounded m-0.5 transition-all cursor-pointer '
                f'hover:ring-2 hover:ring-indigo-400 group relative" '
                f'style="{style} {border}" title="{badge_title}">'
                f'{token_escaped}'
                f'</span>'
            )
            spans.append(span)

        return " ".join(spans)

if __name__ == "__main__":
    from model.classifier import ToxicClassifier
    clf = ToxicClassifier.load()
    explainer = ToxicExplainer(clf)

    sample_text = "I am a proud Muslim woman sharing our peaceful traditions."
    exp = explainer.explain_instance(sample_text, "baseline")
    cf = explainer.counterfactual_analysis(sample_text, "baseline")
    print("Baseline Explanation Top Toxic:", exp["top_toxic_tokens"])
    print("Baseline CF Sensitivity:", cf["identity_sensitivity"])

    exp_mit = explainer.explain_instance(sample_text, "mitigated")
    cf_mit = explainer.counterfactual_analysis(sample_text, "mitigated")
    print("Mitigated Explanation Top Toxic:", exp_mit["top_toxic_tokens"])
    print("Mitigated CF Sensitivity:", cf_mit["identity_sensitivity"])
