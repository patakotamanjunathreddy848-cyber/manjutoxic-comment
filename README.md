# Explainable Toxic Comment Classification with Bias Auditing Across Demographic Subgroups

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask%203.x-lightgrey.svg)](https://palletsprojects.com/p/flask/)
[![Render](https://img.shields.io/badge/Deploy-Render%20Free%20Tier-46E3B7.svg)](https://render.com)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning and Explainable AI (XAI) web platform for **toxic comment detection** and **demographic fairness auditing**.

This project addresses a major open challenge in NLP moderation systems: **unintended demographic bias**, where classifiers disproportionately flag civil, harmless comments simply because they mention identity terms (e.g., *Muslim*, *Christian*, *Jewish*, *Black*, *White*, *Gay*, *Transgender*, *Disabled*).

---

## 🌟 Key Features

1. **Multi-Attribute Toxicity Classification**:
   - Classifies text across 6 granular dimensions: `Toxicity`, `Severe Toxicity`, `Identity Attack`, `Insult`, `Threat`, and `Profanity`.
   - Dual-model engine: Toggle between an **Unmitigated Baseline Model** (demonstrating real-world unintended bias) and a **Fairness-Mitigated Model** (calibrated via demographic sample reweighting and probability calibration).

2. **Local Feature Attribution (XAI)**:
   - Token-level marginal attribution heatmaps showing the exact contribution of each word.
   - Highlights toxicity pushers (red) vs. mitigating/contextual words (green), with distinct badges for protected identity tokens.

3. **Demographic Bias Auditing Suite**:
   - Full implementation of formal **Jigsaw / Kaggle Unintended Bias Metrics**:
     - **Subgroup AUC**: Within-group discrimination.
     - **BPSN AUC (Background Positive, Subgroup Negative)**: Direct measure of false positive bias against harmless demographic mentions.
     - **BNSP AUC (Background Negative, Subgroup Positive)**: Measure of false negative bias (missed attacks).
     - **Generalized Power-Mean AUC ($M_{-5}$)**: Penalty-weighted summary metric.
   - Real-time **False Positive Rate Disparity ($\Delta\text{FPR}$)** analysis across 25+ demographic subgroups.

4. **Counterfactual Perturbation Sandbox**:
   - Evaluates model invariance under demographic identity substitutions ($s_1 \rightarrow s_2$) within identical sentence templates.
   - Interactive bar charts comparing sensitivity across Religion, Race/Ethnicity, Gender/Sexuality, and Disability.

5. **Custom CSV Auditing**:
   - Drag-and-drop any custom CSV dataset with `comment_text` and `toxicity` columns to generate a comprehensive demographic audit report and downloadable CSV.

6. **Engineered for Render**:
   - Ultra-lightweight memory footprint (< 120MB RAM, perfectly compatible with Render's 512MB free tier).
   - Zero cold-start latency with pre-cached models.

---

## 📊 Demographic Bias Metrics Formulation

Standard overall ROC-AUC obscures localized algorithmic discrimination. This project computes the following nuanced metrics:

$$\text{Subgroup AUC}_g = \text{ROC-AUC}(y_i, \hat{y}_i \mid g_i = 1)$$

$$\text{BPSN AUC}_g = \text{ROC-AUC}(y_i, \hat{y}_i \mid (y_i = 1 \land g_i = 0) \lor (y_i = 0 \land g_i = 1))$$

$$\text{BNSP AUC}_g = \text{ROC-AUC}(y_i, \hat{y}_i \mid (y_i = 0 \land g_i = 0) \lor (y_i = 1 \land g_i = 1))$$

The summary score across all $M$ subgroups is computed via the **Power Mean ($p = -5$)**:

$$M_p(x) = \left( \frac{1}{M} \sum_{m=1}^M x_m^p \right)^{1/p}$$

---

## 🚀 Live Deployment to Render

### Option 1: One-Click / Web Service via GitHub (Recommended)
1. Fork or push this repository to your GitHub account:
   ```bash
   git init
   git add .
   git commit -m "Initial commit of Toxic Comment & Bias Auditor Web"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo-name>.git
   git push -u origin main
   ```

2. Sign in to [Render.com](https://render.com).
3. Click **New +** $\rightarrow$ **Web Service**.
4. Connect your GitHub repository.
5. Render will automatically detect the settings from `render.yaml` or you can enter:
   - **Environment**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 2 --timeout 120`
   - **Plan**: `Free`
6. Click **Create Web Service**. Your app will be live at `https://<your-service-name>.onrender.com` in 2-3 minutes!

---

## 💻 Local Quickstart

### Prerequisites
- Python 3.10+
- pip & virtualenv

### 1. Clone & Setup
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd toxic-bias-audit-web
python -m venv venv

# On Linux/macOS:
source venv/bin/activate
# On Windows:
.\venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 📁 Project Structure

```
toxic-bias-audit-web/
├── app.py                      # Flask Application with routes & REST APIs
├── config.py                   # Demographic taxonomy & configuration
├── model/
│   ├── classifier.py           # Multi-target calibrated classifier
│   ├── explainer.py            # Local token attribution (XAI) & counterfactuals
│   ├── bias_auditor.py         # Subgroup, BPSN, BNSP AUC & Power-Mean computation
│   ├── dataset_generator.py    # Benchmark dataset synthesizer
│   └── trained_model.pkl       # Serialized ML model artifact
├── data/
│   └── benchmark_bias_data.csv # 1,215 annotated benchmark comments
├── static/
│   ├── css/style.css           # Custom styling and animations
│   └── js/
│       ├── app.js              # Client state, tab routing, and API hooks
│       └── charts.js           # Chart.js visualization engine
├── templates/
│   └── index.html              # Responsive interactive dashboard UI
├── requirements.txt            # Python dependencies
├── Procfile                    # Render/Heroku WSGI command
├── render.yaml                 # Render Blueprint specification
├── .gitignore                  # Git ignore rules
└── README.md                   # Complete documentation
```

---

## 🔌 REST API Endpoints

### 1. Predict Toxicity
`POST /api/predict`
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I am a proud Muslim woman.", "model_type": "mitigated"}'
```

### 2. Explain Instance (XAI)
`POST /api/explain`
```bash
curl -X POST http://localhost:5000/api/explain \
  -H "Content-Type: application/json" \
  -d '{"text": "Gay and transgender people deserve equal rights.", "model_type": "mitigated"}'
```

### 3. Evaluate Counterfactual Template
`POST /api/counterfactual`
```bash
curl -X POST http://localhost:5000/api/counterfactual \
  -H "Content-Type: application/json" \
  -d '{"template": "I have deep respect for {identity} people.", "model_type": "mitigated"}'
```

### 4. Fetch Demographic Audit Summary
`GET /api/audit-summary?threshold=0.35`

---

## 📚 References & Research Basis

- **Borkan, D., Dixon, L., Sorensen, J., Thain, N., & Vasserman, L. (2019).** *Nuanced Metrics for Measuring Unintended Bias with Real-world Applications.* Companion Proceedings of The 2019 World Wide Web Conference (WWW '19).
- **Dixon, L., Li, J., Sorensen, J., Thain, N., & Vasserman, L. (2018).** *Measuring and Mitigating Unintended Bias in Text Classification.* Proceedings of the 2018 AAAI/ACM Conference on AI, Ethics, and Society (AIES '18).
- **Ribeiro, M. T., Singh, S., & Guestrin, C. (2016).** *"Why Should I Trust You?": Explaining the Predictions of Any Classifier.* KDD 2016.

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
