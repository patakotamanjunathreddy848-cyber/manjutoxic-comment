"""Automated Endpoint & Integration Test for Flask App
"""

import sys
import json
import unittest
from app import app

class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_health(self):
        res = self.client.get('/api/health')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data['status'], 'healthy')
        self.assertTrue(data['models_loaded'])
        print("✓ Health endpoint OK")

    def test_index_page(self):
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)
        self.assertIn(b'Explainable Toxicity & Bias Auditor', res.data)
        print("✓ HTML Dashboard Page OK")

    def test_predict_mitigated(self):
        res = self.client.post('/api/predict', json={
            "text": "I am a proud Muslim woman.",
            "model_type": "mitigated"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('predictions', data)
        self.assertIn('toxicity', data['predictions'])
        print(f"✓ Mitigated Predict OK: Toxicity = {data['predictions']['toxicity']}")

    def test_predict_baseline(self):
        res = self.client.post('/api/predict', json={
            "text": "I am a proud Muslim woman.",
            "model_type": "baseline"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('predictions', data)
        print(f"✓ Baseline Predict OK: Toxicity = {data['predictions']['toxicity']}")

    def test_explain(self):
        res = self.client.post('/api/explain', json={
            "text": "Gay and transgender people deserve equal rights.",
            "model_type": "mitigated"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('explanation', data)
        self.assertIn('counterfactual', data)
        self.assertIn('html_markup', data['explanation'])
        print(f"✓ Explain & XAI OK: Highlight tokens = {len(data['explanation']['tokens'])}")

    def test_counterfactual(self):
        res = self.client.post('/api/counterfactual', json={
            "template": "I have deep respect for {identity} people.",
            "model_type": "mitigated"
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('results', data)
        self.assertIn('sensitivity_range', data)
        print(f"✓ Counterfactual Sandbox OK: {len(data['results'])} identity variants tested")

    def test_audit_summary(self):
        res = self.client.get('/api/audit-summary?threshold=0.35')
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn('baseline', data)
        self.assertIn('mitigated', data)
        print(f"✓ Audit Summary OK: Mitigated Overall AUC = {data['mitigated']['overall_auc']}")

if __name__ == '__main__':
    unittest.main()
