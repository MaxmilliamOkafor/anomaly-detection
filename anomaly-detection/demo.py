#!/usr/bin/env python3
"""Demo: Anomaly Detection"""

from src.detector import HybridAnomalyDetector, generate_sample_data
import numpy as np

print("=" * 60)
print("ANOMALY DETECTION - DEMO")
print("=" * 60)

print("
1. Generating training data (normal behavior)...")
X_train, _ = generate_sample_data(1000)

print("
2. Training hybrid detector...")
detector = HybridAnomalyDetector()
detector.train(X_train, epochs=20)

print("
3. Generating test data with anomalies...")
X_test, sensor_ids = generate_sample_data(50)

# Inject anomalies
X_test[5, 0] = 150   # High temperature
X_test[15, 2] = 5.0  # High vibration  
X_test[25, 4] = 100  # Low voltage

print("
4. Detecting anomalies...")
results = detector.predict(X_test, sensor_ids)

print("
5. Detection Results:")
anomalies = [r for r in results if r.is_anomaly]
print(f"   Total Sensors: {len(results)}")
print(f"   Anomalies Detected: {len(anomalies)}")

print("
6. Critical Alerts:")
for result in anomalies:
    if result.severity in ['high', 'critical']:
        print(f"   🚨 {result.sensor_id}: {result.severity.upper()}")
        print(f"      Score: {result.anomaly_score:.3f}")
        print(f"      Action: {result.recommended_action}")

print("
✅ Demo complete!")
