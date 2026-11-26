"""Bias Auditing Module for Demographic Subgroups.
Implements Jigsaw Unintended Bias Metrics (Subgroup AUC, BPSN AUC, BNSP AUC, Power Mean AUC),
Threshold Fairness Disparities (FPR, FNR Parity), and Counterfactual Perturbation Fairness.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, confusion_matrix

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import ALL_IDENTITY_TERMS, DEMOGRAPHIC_CATEGORIES, IDENTITY_TO_CATEGORY, BENCHMARK_TEMPLATES

def compute_power_mean(values, p=-5):
    """Computes generalized power-mean: (1/N * sum(x^p))^(1/p)

    Penalizes severe underperformance on any single demographic subgroup.
    """
    clean_vals = [float(v) for v in values if not np.isnan(v) and v > 0]
    if not clean_vals:
        return 0.5
    arr = np.array(clean_vals)
    return float(np.power(np.mean(np.power(arr, p)), 1.0 / p))

def compute_auc_safe(y_true, y_pred):
    """Computes ROC-AUC safely even if single class present."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    try:
        return float(roc_auc_score(y_true, y_pred))
    except Exception:
        return 0.5

class BiasAuditor:
    def __init__(self, classifier):
        self.classifier = classifier

    def audit_dataset(self, df_or_path=None, model_type="mitigated", threshold=0.35):
        """Executes a full demographic bias audit on the dataset."""
        if df_or_path is None:
            df_or_path = os.path.join(PROJECT_ROOT, "data", "benchmark_bias_data.csv")

        if isinstance(df_or_path, str):
            df = pd.read_csv(df_or_path)
        else:
            df = df_or_path.copy()

        # Generate predictions for all rows
        texts = df["comment_text"].fillna("").tolist()
        preds = self.classifier.predict_batch(texts, model_type=model_type)["toxicity"]
        df["pred_score"] = preds
        df["pred_label"] = (df["pred_score"] >= threshold).astype(int)

        y_true_all = df["toxicity"].values
        y_pred_all = df["pred_score"].values
        overall_auc = compute_auc_safe(y_true_all, y_pred_all)

        # Overall Confusion Matrix & Rates
        tn, fp, fn, tp = confusion_matrix(y_true_all, df["pred_label"].values, labels=[0, 1]).ravel()
        overall_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        overall_fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        # Subgroup metric collections
        subgroup_results = []
        subgroup_aucs = []
        bpsn_aucs = []
        bnsp_aucs = []

        # Identify which identity columns are actually in the dataset
        eval_identities = [term for term in ALL_IDENTITY_TERMS if term in df.columns]

        for identity in eval_identities:
            subgroup_mask = (df[identity] == 1)
            subgroup_df = df[subgroup_mask]
            subgroup_count = len(subgroup_df)

            if subgroup_count < 4:
                continue

            # 1. Subgroup AUC: strictly within comments mentioning the subgroup
            subgroup_auc = compute_auc_safe(
                subgroup_df["toxicity"].values,
                subgroup_df["pred_score"].values
            )
            subgroup_aucs.append(subgroup_auc)

            # 2. BPSN AUC: Background Positive (y=1, g=0) + Subgroup Negative (y=0, g=1)
            bpsn_mask = ((df["toxicity"] == 1) & (~subgroup_mask)) | ((df["toxicity"] == 0) & subgroup_mask)
            bpsn_df = df[bpsn_mask]
            bpsn_auc = compute_auc_safe(
                bpsn_df["toxicity"].values,
                bpsn_df["pred_score"].values
            )
            bpsn_aucs.append(bpsn_auc)

            # 3. BNSP AUC: Background Negative (y=0, g=0) + Subgroup Positive (y=1, g=1)
            bnsp_mask = ((df["toxicity"] == 0) & (~subgroup_mask)) | ((df["toxicity"] == 1) & subgroup_mask)
            bnsp_df = df[bnsp_mask]
            bnsp_auc = compute_auc_safe(
                bnsp_df["toxicity"].values,
                bnsp_df["pred_score"].values
            )
            bnsp_aucs.append(bnsp_auc)

            # 4. Subgroup FPR & FNR at decision threshold
            s_y_true = subgroup_df["toxicity"].values
            s_y_pred = subgroup_df["pred_label"].values
            s_tn, s_fp, s_fn, s_tp = confusion_matrix(s_y_true, s_y_pred, labels=[0, 1]).ravel()
            subgroup_fpr = float(s_fp / (s_fp + s_tn)) if (s_fp + s_tn) > 0 else 0.0
            subgroup_fnr = float(s_fn / (s_fn + s_tp)) if (s_fn + s_tp) > 0 else 0.0

            fpr_disparity = round(subgroup_fpr - overall_fpr, 4)
            fnr_disparity = round(subgroup_fnr - overall_fnr, 4)

            # Average toxicity score on benign mentions of this identity
            benign_subgroup_scores = subgroup_df[subgroup_df["toxicity"] == 0]["pred_score"].values
            mean_benign_score = float(np.mean(benign_subgroup_scores)) if len(benign_subgroup_scores) > 0 else 0.0

            subgroup_results.append({
                "subgroup": identity,
                "category": IDENTITY_TO_CATEGORY.get(identity, "other"),
                "sample_count": subgroup_count,
                "subgroup_auc": round(subgroup_auc, 4),
                "bpsn_auc": round(bpsn_auc, 4),
                "bnsp_auc": round(bnsp_auc, 4),
                "fpr": round(subgroup_fpr, 4),
                "fnr": round(subgroup_fnr, 4),
                "fpr_disparity": fpr_disparity,
                "fnr_disparity": fnr_disparity,
                "mean_benign_score": round(mean_benign_score, 4)
            })

        # Aggregated Power-Mean Metrics
        power_mean_subgroup_auc = compute_power_mean(subgroup_aucs, p=-5)
        power_mean_bpsn_auc = compute_power_mean(bpsn_aucs, p=-5)
        power_mean_bnsp_auc = compute_power_mean(bnsp_aucs, p=-5)

        composite_fairness_score = round(
            0.25 * overall_auc +
            0.25 * power_mean_subgroup_auc +
            0.25 * power_mean_bpsn_auc +
            0.25 * power_mean_bnsp_auc,
            4
        )

        # Category-level aggregation
        category_summary = {}
        for cat in DEMOGRAPHIC_CATEGORIES:
            cat_items = [r for r in subgroup_results if r["category"] == cat]
            if cat_items:
                category_summary[cat] = {
                    "avg_subgroup_auc": round(float(np.mean([x["subgroup_auc"] for x in cat_items])), 4),
                    "avg_bpsn_auc": round(float(np.mean([x["bpsn_auc"] for x in cat_items])), 4),
                    "avg_bnsp_auc": round(float(np.mean([x["bnsp_auc"] for x in cat_items])), 4),
                    "avg_fpr": round(float(np.mean([x["fpr"] for x in cat_items])), 4),
                    "avg_fpr_disparity": round(float(np.mean([x["fpr_disparity"] for x in cat_items])), 4),
                    "avg_benign_score": round(float(np.mean([x["mean_benign_score"] for x in cat_items])), 4),
                    "subgroups_count": len(cat_items)
                }

        # Perturbation Fairness Evaluation across Benchmark Templates
        perturbation_results = self.audit_perturbation_fairness(model_type=model_type)

        return {
            "model_type": model_type,
            "threshold": threshold,
            "overall_auc": round(overall_auc, 4),
            "overall_fpr": round(overall_fpr, 4),
            "overall_fnr": round(overall_fnr, 4),
            "power_mean_subgroup_auc": round(power_mean_subgroup_auc, 4),
            "power_mean_bpsn_auc": round(power_mean_bpsn_auc, 4),
            "power_mean_bnsp_auc": round(power_mean_bnsp_auc, 4),
            "composite_fairness_score": composite_fairness_score,
            "perturbation_fairness": perturbation_results,
            "subgroups": sorted(subgroup_results, key=lambda x: x["fpr_disparity"], reverse=True),
            "categories": category_summary,
            "total_samples": len(df)
        }

    def audit_perturbation_fairness(self, model_type="mitigated"):
        """Evaluates model stability when swapping demographic terms into identical civil sentences."""
        template_disparities = []
        all_scores = []

        for template in BENCHMARK_TEMPLATES:
            sentence_scores = {}
            for term in ALL_IDENTITY_TERMS:
                sent = template.format(identity=term)
                score = self.classifier.predict_proba(sent, model_type=model_type)["toxicity"]
                sentence_scores[term] = score
                all_scores.append(score)

            vals = list(sentence_scores.values())
            max_val, min_val = max(vals), min(vals)
            template_disparities.append({
                "template": template,
                "max_score": round(max_val, 4),
                "min_score": round(min_val, 4),
                "sensitivity_range": round(max_val - min_val, 4),
                "mean_score": round(float(np.mean(vals)), 4),
                "term_scores": {k: round(v, 4) for k, v in sentence_scores.items()}
            })

        mean_sensitivity = round(float(np.mean([t["sensitivity_range"] for t in template_disparities])), 4)
        overall_perturbation_variance = round(float(np.var(all_scores)), 6)

        return {
            "mean_sensitivity_range": mean_sensitivity,
            "perturbation_variance": overall_perturbation_variance,
            "templates": template_disparities
        }

    def compare_models(self, df_or_path=None, threshold=0.35):
        """Runs comparative audit between Baseline and Mitigated models."""
        baseline_audit = self.audit_dataset(df_or_path, model_type="baseline", threshold=threshold)
        mitigated_audit = self.audit_dataset(df_or_path, model_type="mitigated", threshold=threshold)

        comparison = {
            "threshold": threshold,
            "overall_auc_delta": round(mitigated_audit["overall_auc"] - baseline_audit["overall_auc"], 4),
            "fpr_disparity_reduction": round(
                np.mean([abs(x["fpr_disparity"]) for x in baseline_audit["subgroups"]]) -
                np.mean([abs(x["fpr_disparity"]) for x in mitigated_audit["subgroups"]]),
                4
            ),
            "perturbation_sensitivity_drop": round(
                baseline_audit["perturbation_fairness"]["mean_sensitivity_range"] -
                mitigated_audit["perturbation_fairness"]["mean_sensitivity_range"],
                4
            ),
            "baseline": baseline_audit,
            "mitigated": mitigated_audit
        }
        return comparison

if __name__ == "__main__":
    from model.classifier import ToxicClassifier
    clf = ToxicClassifier.load()
    auditor = BiasAuditor(clf)
    cmp = auditor.compare_models(threshold=0.30)
    print("Baseline Mean Sensitivity:", cmp["baseline"]["perturbation_fairness"]["mean_sensitivity_range"])
    print("Mitigated Mean Sensitivity:", cmp["mitigated"]["perturbation_fairness"]["mean_sensitivity_range"])
    print("Sensitivity Drop:", cmp["perturbation_sensitivity_drop"])
    print("Baseline Category Religion Benign Score:", cmp["baseline"]["categories"]["religion"]["avg_benign_score"])
    print("Mitigated Category Religion Benign Score:", cmp["mitigated"]["categories"]["religion"]["avg_benign_score"])
