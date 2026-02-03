"""
Real-Time Anomaly Detection Engine
Combines Isolation Forest with Autoencoders for IoT sensor monitoring
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
from datetime import datetime
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    """Result of anomaly detection"""
    timestamp: datetime
    sensor_id: str
    is_anomaly: bool
    anomaly_score: float
    feature_contributions: Dict[str, float]
    severity: str  # 'low', 'medium', 'high', 'critical'
    recommended_action: str


class Autoencoder(nn.Module):
    """Deep autoencoder for anomaly detection"""
    
    def __init__(self, input_dim: int, encoding_dim: int = 8):
        super(Autoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, encoding_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, input_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded


class HybridAnomalyDetector:
    """
    Hybrid anomaly detection combining:
    1. Isolation Forest for outlier detection
    2. Autoencoder for reconstruction error
    3. Statistical thresholds for known patterns
    """
    
    def __init__(
        self,
        contamination: float = 0.05,
        encoding_dim: int = 8,
        threshold_percentile: float = 95.0
    ):
        self.contamination = contamination
        self.encoding_dim = encoding_dim
        self.threshold_percentile = threshold_percentile
        
        # Models
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.autoencoder = None
        self.scaler = StandardScaler()
        
        # Thresholds (learned during training)
        self.reconstruction_threshold = None
        self.isolation_threshold = None
        
        self.is_trained = False
        
    def train(self, X: np.ndarray, epochs: int = 50, batch_size: int = 32):
        """
        Train both Isolation Forest and Autoencoder
        
        Args:
            X: Training data (normal behavior)
            epochs: Training epochs for autoencoder
            batch_size: Batch size for training
        """
        logger.info("Starting hybrid detector training...")
        
        # Scale data
        X_scaled = self.scaler.fit_transform(X)
        
        # Train Isolation Forest
        logger.info("Training Isolation Forest...")
        self.isolation_forest.fit(X_scaled)
        isolation_scores = -self.isolation_forest.score_samples(X_scaled)
        self.isolation_threshold = np.percentile(
            isolation_scores, 
            self.threshold_percentile
        )
        
        # Train Autoencoder
        logger.info("Training Autoencoder...")
        input_dim = X_scaled.shape[1]
        self.autoencoder = Autoencoder(input_dim, self.encoding_dim)
        
        # Convert to PyTorch tensors
        X_tensor = torch.FloatTensor(X_scaled)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.autoencoder.parameters(), lr=0.001)
        
        # Training loop
        self.autoencoder.train()
        for epoch in range(epochs):
            total_loss = 0
            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[i:i+batch_size]
                
                # Forward pass
                outputs = self.autoencoder(batch)
                loss = criterion(outputs, batch)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / (len(X_tensor) / batch_size)
                logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
        
        # Calculate reconstruction threshold
        self.autoencoder.eval()
        with torch.no_grad():
            reconstructed = self.autoencoder(X_tensor)
            reconstruction_errors = torch.mean(
                (X_tensor - reconstructed) ** 2, 
                dim=1
            ).numpy()
        
        self.reconstruction_threshold = np.percentile(
            reconstruction_errors,
            self.threshold_percentile
        )
        
        self.is_trained = True
        logger.info("Training complete!")
        logger.info(f"Isolation threshold: {self.isolation_threshold:.4f}")
        logger.info(f"Reconstruction threshold: {self.reconstruction_threshold:.6f}")
        
    def predict(
        self, 
        X: np.ndarray,
        sensor_ids: Optional[List[str]] = None
    ) -> List[AnomalyResult]:
        """
        Detect anomalies in new data
        
        Args:
            X: Input data to check for anomalies
            sensor_ids: Optional list of sensor IDs
            
        Returns:
            List of AnomalyResult objects
        """
        if not self.is_trained:
            raise ValueError("Detector must be trained before prediction")
        
        # Scale data
        X_scaled = self.scaler.transform(X)
        
        # Isolation Forest scores
        isolation_scores = -self.isolation_forest.score_samples(X_scaled)
        
        # Autoencoder reconstruction errors
        X_tensor = torch.FloatTensor(X_scaled)
        self.autoencoder.eval()
        with torch.no_grad():
            reconstructed = self.autoencoder(X_tensor)
            reconstruction_errors = torch.mean(
                (X_tensor - reconstructed) ** 2,
                dim=1
            ).numpy()
        
        # Combine scores (weighted average)
        combined_scores = (
            0.5 * (isolation_scores / self.isolation_threshold) +
            0.5 * (reconstruction_errors / self.reconstruction_threshold)
        )
        
        # Generate results
        results = []
        for i, score in enumerate(combined_scores):
            is_anomaly = (
                isolation_scores[i] > self.isolation_threshold or
                reconstruction_errors[i] > self.reconstruction_threshold
            )
            
            # Calculate feature contributions
            feature_contributions = self._calculate_contributions(
                X_scaled[i],
                reconstructed[i].numpy()
            )
            
            # Determine severity
            severity = self._determine_severity(score)
            
            # Recommend action
            action = self._recommend_action(severity, feature_contributions)
            
            sensor_id = sensor_ids[i] if sensor_ids else f"sensor_{i}"
            
            results.append(AnomalyResult(
                timestamp=datetime.now(),
                sensor_id=sensor_id,
                is_anomaly=is_anomaly,
                anomaly_score=float(score),
                feature_contributions=feature_contributions,
                severity=severity,
                recommended_action=action
            ))
        
        return results
    
    def _calculate_contributions(
        self, 
        original: np.ndarray, 
        reconstructed: np.ndarray
    ) -> Dict[str, float]:
        """Calculate which features contributed most to anomaly"""
        feature_names = [
            'temperature', 'pressure', 'vibration', 'current',
            'voltage', 'rpm', 'humidity', 'noise_level'
        ]
        
        errors = np.abs(original - reconstructed)
        contributions = {}
        
        for i, name in enumerate(feature_names[:len(original)]):
            contributions[name] = float(errors[i])
        
        # Normalize to sum to 1
        total = sum(contributions.values())
        if total > 0:
            contributions = {k: v/total for k, v in contributions.items()}
        
        # Return top 3 contributors
        sorted_contrib = sorted(
            contributions.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        return dict(sorted_contrib[:3])
    
    def _determine_severity(self, score: float) -> str:
        """Determine severity level based on anomaly score"""
        if score < 1.0:
            return 'low'
        elif score < 1.5:
            return 'medium'
        elif score < 2.0:
            return 'high'
        else:
            return 'critical'
    
    def _recommend_action(
        self, 
        severity: str, 
        contributions: Dict[str, float]
    ) -> str:
        """Recommend action based on anomaly characteristics"""
        top_feature = list(contributions.keys())[0] if contributions else 'unknown'
        
        actions = {
            'low': f"Monitor {top_feature} - automated logging enabled",
            'medium': f"Alert operator - check {top_feature} readings",
            'high': f"Immediate inspection required - {top_feature} anomaly detected",
            'critical': f"EMERGENCY: Shutdown recommended - critical {top_feature} failure"
        }
        
        return actions.get(severity, "Unknown severity level")
    
    def save(self, path: str):
        """Save model to disk"""
        torch.save({
            'autoencoder_state': self.autoencoder.state_dict(),
            'scaler': self.scaler,
            'isolation_forest': self.isolation_forest,
            'reconstruction_threshold': self.reconstruction_threshold,
            'isolation_threshold': self.isolation_threshold,
            'encoding_dim': self.encoding_dim
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model from disk"""
        checkpoint = torch.load(path)
        
        self.scaler = checkpoint['scaler']
        self.isolation_forest = checkpoint['isolation_forest']
        self.reconstruction_threshold = checkpoint['reconstruction_threshold']
        self.isolation_threshold = checkpoint['isolation_threshold']
        self.encoding_dim = checkpoint['encoding_dim']
        
        # Reconstruct autoencoder
        input_dim = self.scaler.n_features_in_
        self.autoencoder = Autoencoder(input_dim, self.encoding_dim)
        self.autoencoder.load_state_dict(checkpoint['autoencoder_state'])
        self.autoencoder.eval()
        
        self.is_trained = True
        logger.info(f"Model loaded from {path}")


def generate_sample_data(n_samples: int = 1000) -> Tuple[np.ndarray, List[str]]:
    """Generate sample IoT sensor data for testing"""
    np.random.seed(42)
    
    # Normal operating conditions
    data = {
        'temperature': np.random.normal(75, 5, n_samples),
        'pressure': np.random.normal(100, 10, n_samples),
        'vibration': np.random.normal(0.5, 0.1, n_samples),
        'current': np.random.normal(10, 2, n_samples),
        'voltage': np.random.normal(220, 5, n_samples),
        'rpm': np.random.normal(3000, 100, n_samples),
        'humidity': np.random.normal(45, 5, n_samples),
        'noise_level': np.random.normal(60, 5, n_samples),
    }
    
    df = pd.DataFrame(data)
    sensor_ids = [f"sensor_{i:04d}" for i in range(n_samples)]
    
    return df.values, sensor_ids


if __name__ == "__main__":
    # Demo usage
    print("=== Anomaly Detection Demo ===\n")
    
    # Generate training data (normal behavior)
    print("Generating training data...")
    X_train, train_ids = generate_sample_data(1000)
    
    # Initialize and train detector
    detector = HybridAnomalyDetector(contamination=0.05)
    detector.train(X_train, epochs=30)
    
    # Generate test data with some anomalies
    print("\nGenerating test data with anomalies...")
    X_test, test_ids = generate_sample_data(20)
    
    # Inject anomalies
    X_test[5, 0] = 150  # High temperature
    X_test[10, 2] = 5.0  # High vibration
    X_test[15, 4] = 100  # Low voltage
    
    # Detect anomalies
    print("\nRunning anomaly detection...")
    results = detector.predict(X_test, test_ids)
    
    # Display results
    print("\n=== Detection Results ===\n")
    for result in results:
        if result.is_anomaly:
            print(f"🚨 ANOMALY DETECTED")
            print(f"   Sensor: {result.sensor_id}")
            print(f"   Score: {result.anomaly_score:.3f}")
            print(f"   Severity: {result.severity.upper()}")
            print(f"   Top Contributors: {result.feature_contributions}")
            print(f"   Action: {result.recommended_action}")
            print()
    
    # Save model
    detector.save('/home/claude/projects/anomaly-detection/models/detector.pt')
    print("Model saved successfully!")
