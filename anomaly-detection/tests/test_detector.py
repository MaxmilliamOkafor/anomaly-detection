import pytest
import numpy as np
from src.detector import HybridAnomalyDetector, generate_sample_data

def test_anomaly_detection():
    X_train, train_ids = generate_sample_data(100)
    
    detector = HybridAnomalyDetector()
    detector.train(X_train, epochs=5)
    
    X_test, test_ids = generate_sample_data(20)
    results = detector.predict(X_test, test_ids)
    
    assert len(results) == 20
    assert all(hasattr(r, 'is_anomaly') for r in results)
