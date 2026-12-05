import unittest

import numpy as np

from src.benchmark import evaluate_scores, threshold_for_fpr


class BenchmarkTests(unittest.TestCase):
    def test_tied_scores_do_not_exceed_the_false_positive_budget(self):
        labels = np.array([0, 0, 0, 0, 1, 1])
        scores = np.array([0.9, 0.8, 0.8, 0.1, 0.95, 0.6])
        threshold = threshold_for_fpr(labels, scores, 0.25)
        self.assertEqual(threshold, 0.8)
        self.assertEqual(np.mean(scores[labels == 0] > threshold), 0.25)
        self.assertEqual(threshold_for_fpr(labels, scores, 0), 0.9)

    def test_threshold_is_selected_on_dev_and_applied_to_test(self):
        dev = [{"label": 0, "domain": "dev", "text": "a"}, {"label": 1, "domain": "dev", "text": "b"}]
        test = [{"label": 0, "domain": "test", "text": "c"}, {"label": 1, "domain": "test", "text": "d"}]
        result = evaluate_scores(dev, test, np.array([0.2, 0.3]), np.array([0.5, 0.7]), 0.0)
        self.assertEqual(result["threshold_selected_on_dev"], 0.2)
        self.assertEqual(result["dev_at_selected_threshold"]["false_positive_rate"], 0.0)
        self.assertEqual(result["test_at_selected_threshold"]["false_positive_rate"], 1.0)
