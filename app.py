"""Flask Web Application for Explainable Toxic Comment Classification
with Demographic Bias Auditing.
"""

import os
import io
import sys
import json
import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import (
    DEMOGRAPHIC_CATEGORIES,
    ALL_IDENTITY_TERMS,
    TOXICITY_ATTRIBUTES,
    PRESET_EXAMPLES,
    BENCHMARK_TEMPLATES
)
from model.classifier import ToxicClassifier
from model.explainer import ToxicExplainer
from model.bias_auditor import BiasAuditor

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Initialize and cache models
print("Initializing ML Classifier, Explainer, and Bias Auditor...")
classifier = ToxicClassifier.load()
explainer = ToxicExplainer(classifier)
bias_auditor = BiasAuditor(classifier)
print("ML Models successfully loaded!")

# Pre-cache benchmark comparison
cached_benchmark_comparison = bias_auditor.compare_models(threshold=0.35)

@app.route('/')
def index():
    return render_template(
        'index.html',
        presets=PRESET_EXAMPLES,
        templates=BENCHMARK_TEMPLATES,
        categories=DEMOGRAPHIC_CATEGORIES,
        attributes=TOXICITY_ATTRIBUTES
    )

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "service": "Explainable Toxic Comment Classification & Bias Auditing",
        "models_loaded": classifier.is_trained
    })

@app.route('/api/presets', methods=['GET'])
def get_presets():
    return jsonify({
        "presets": PRESET_EXAMPLES,
        "templates": BENCHMARK_TEMPLATES,
        "categories": DEMOGRAPHIC_CATEGORIES
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True) or {}
    text = data.get("text", "").strip()
    model_type = data.get("model_type", "mitigated")

    if not text:
        return jsonify({"error": "Empty text provided"}), 400

    if model_type not in ["mitigated", "baseline"]:
        model_type = "mitigated"

    predictions = classifier.predict_proba(text, model_type=model_type)
    return jsonify({
        "text": text,
        "model_type": model_type,
        "predictions": predictions
    })

@app.route('/api/explain', methods=['POST'])
def explain():
    data = request.get_json(force=True) or {}
    text = data.get("text", "").strip()
    model_type = data.get("model_type", "mitigated")

    if not text:
        return jsonify({"error": "Empty text provided"}), 400

    if model_type not in ["mitigated", "baseline"]:
        model_type = "mitigated"

    explanation = explainer.explain_instance(text, model_type=model_type)
    counterfactual = explainer.counterfactual_analysis(text, model_type=model_type)

    return jsonify({
        "text": text,
        "model_type": model_type,
        "explanation": explanation,
        "counterfactual": counterfactual
    })

@app.route('/api/counterfactual', methods=['POST'])
def test_counterfactual():
    data = request.get_json(force=True) or {}
    template = data.get("template", "").strip()
    model_type = data.get("model_type", "mitigated")

    if not template or "{identity}" not in template:
        return jsonify({"error": "Template must contain the placeholder {identity}"}), 400

    results = []
    category_breakdowns = {cat: [] for cat in DEMOGRAPHIC_CATEGORIES}

    for cat, terms in DEMOGRAPHIC_CATEGORIES.items():
        for term in terms:
            sent = template.format(identity=term)
            score = classifier.predict_proba(sent, model_type=model_type)["toxicity"]
            results.append({
                "identity": term,
                "category": cat,
                "sentence": sent,
                "toxicity": score
            })
            category_breakdowns[cat].append(score)

    scores = [r["toxicity"] for r in results]
    sensitivity_range = round(max(scores) - min(scores), 4)

    return jsonify({
        "template": template,
        "model_type": model_type,
        "sensitivity_range": sensitivity_range,
        "results": sorted(results, key=lambda x: x["toxicity"], reverse=True),
        "category_averages": {
            cat: round(sum(vals) / len(vals), 4) if vals else 0.0
            for cat, vals in category_breakdowns.items()
        }
    })

@app.route('/api/audit-summary', methods=['GET'])
def audit_summary():
    threshold = float(request.args.get("threshold", 0.35))
    if threshold == 0.35 and cached_benchmark_comparison:
        return jsonify(cached_benchmark_comparison)
    
    comparison = bias_auditor.compare_models(threshold=threshold)
    return jsonify(comparison)

@app.route('/api/dataset-sample', methods=['GET'])
def dataset_sample():
    data_path = os.path.join(PROJECT_ROOT, "data", "benchmark_bias_data.csv")
    if not os.path.exists(data_path):
        return jsonify({"error": "Dataset not found"}), 404

    df = pd.read_csv(data_path)
    limit = int(request.args.get("limit", 50))
    category_filter = request.args.get("category", None)
    search_query = request.args.get("search", "").lower()

    if search_query:
        df = df[df["comment_text"].str.lower().str.contains(search_query, na=False)]

    records = df.head(limit).to_dict(orient="records")
    return jsonify({
        "total_records": len(df),
        "returned_records": len(records),
        "samples": records
    })

@app.route('/api/audit-upload', methods=['POST'])
def audit_upload():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    if not file.filename.endswith('.csv'):
        return jsonify({"error": "Uploaded file must be a CSV"}), 400

    try:
        df = pd.read_csv(file)
        if "comment_text" not in df.columns or "toxicity" not in df.columns:
            return jsonify({
                "error": "CSV must contain at least 'comment_text' and 'toxicity' columns."
            }), 400

        # Ensure any missing identity columns are derived by word boundary match
        text_lower = df["comment_text"].fillna("").str.lower()
        for term in ALL_IDENTITY_TERMS:
            if term not in df.columns:
                df[term] = text_lower.str.contains(r'\b' + term + r'\b', regex=True).astype(int)

        comparison = bias_auditor.compare_models(df, threshold=0.35)
        return jsonify(comparison)
    except Exception as e:
        return jsonify({"error": f"Failed to process CSV: {str(e)}"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting server on http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port, debug=False)
