"""
SSA-SVM Classifier for Person Identification
Combines Sparrow Search Algorithm optimized SVM with MobileNet features
Part of Fan et al. 2025 methodology
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple
import logging
from cryptography.fernet import Fernet

from .ssa_optimizer import SSAOptimizer


class SSASVMClassifier:
    """
    SVM classifier with SSA-optimized hyperparameters
    Identifies persons based on MobileNet features
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize SSA-SVM classifier
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['identification']
        self.svm_threshold = self.config.get('svm_threshold', 0.7)
        self.unknown_threshold = self.config.get('unknown_threshold', 0.5)
        
        # Initialize logger first
        self.logger = logging.getLogger('SSASVMClassifier')
        
        # Encryption settings
        self.encrypt_embeddings = self.config.get('encrypt_embeddings', True)
        self.encryption_key_file = self.config.get('encryption_key_file', 'config/encryption.key')
        
        # Models
        self.svm = None
        self.label_encoder = LabelEncoder()
        self.best_params = None
        
        # Encryption
        self.cipher = self._initialize_encryption()
    
    def _initialize_encryption(self):
        """Initialize encryption for storing embeddings"""
        if not self.encrypt_embeddings:
            return None
        
        key_path = Path(self.encryption_key_file)
        
        if key_path.exists():
            # Load existing key
            with open(key_path, 'rb') as f:
                key = f.read()
        else:
            # Generate new key
            key = Fernet.generate_key()
            key_path.parent.mkdir(parents=True, exist_ok=True)
            with open(key_path, 'wb') as f:
                f.write(key)
            self.logger.info(f"Generated new encryption key: {key_path}")
        
        return Fernet(key)
    
    def train(self, features: np.ndarray, labels: np.ndarray, 
             use_ssa: bool = True, manual_params: Dict[str, Any] = None,
             verbose: bool = True) -> Dict[str, Any]:
        """
        Train SVM classifier with SSA optimization
        
        Args:
            features: Feature matrix [N, D]
            labels: Label array [N]
            use_ssa: Whether to use SSA for optimization
            manual_params: Manual SVM parameters (if not using SSA)
            verbose: Print training progress
        
        Returns:
            Training results
        """
        self.logger.info(f"Training SSA-SVM with {len(features)} samples, {len(np.unique(labels))} classes")
        
        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(labels)
        
        if use_ssa:
            # Optimize hyperparameters with SSA
            optimizer = SSAOptimizer({'identification': {'ssa': self.config['ssa']}})
            ssa_result = optimizer.optimize(features, labels_encoded, verbose=verbose)
            
            self.best_params = {
                'C': ssa_result['C'],
                'gamma': ssa_result['gamma'],
                'kernel': ssa_result['kernel']
            }
        else:
            # Use manual parameters
            if manual_params is None:
                manual_params = {'C': 1.0, 'gamma': 'scale', 'kernel': 'rbf'}
            self.best_params = manual_params
        
        # Train final SVM
        if self.best_params['kernel'] == 'linear':
            self.svm = SVC(
                C=self.best_params['C'],
                kernel=self.best_params['kernel'],
                probability=True,
                random_state=42
            )
        else:
            self.svm = SVC(
                C=self.best_params['C'],
                gamma=self.best_params['gamma'],
                kernel=self.best_params['kernel'],
                probability=True,
                random_state=42
            )
        
        self.svm.fit(features, labels_encoded)
        
        # Training accuracy
        train_acc = self.svm.score(features, labels_encoded)
        
        result = {
            'best_params': self.best_params,
            'train_accuracy': train_acc,
            'num_classes': len(np.unique(labels)),
            'num_samples': len(features)
        }
        
        if verbose:
            print(f"\nTraining complete!")
            print(f"Parameters: {self.best_params}")
            print(f"Training accuracy: {train_acc:.4f}")
            print(f"Classes: {self.label_encoder.classes_}")
        
        return result
    
    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Predict class for single feature vector
        
        Args:
            features: Feature vector [D]
        
        Returns:
            (predicted_label, confidence)
        """
        if self.svm is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Reshape if needed
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Get probabilities
        probas = self.svm.predict_proba(features)[0]
        predicted_idx = np.argmax(probas)
        confidence = probas[predicted_idx]
        
        # Check threshold
        if confidence < self.unknown_threshold:
            return "Unknown", confidence
        elif confidence < self.svm_threshold:
            return self.label_encoder.classes_[predicted_idx] + "?", confidence
        else:
            return self.label_encoder.classes_[predicted_idx], confidence
    
    def predict_batch(self, features: np.ndarray) -> List[Tuple[str, float]]:
        """
        Predict classes for batch of features
        
        Args:
            features: Feature matrix [N, D]
        
        Returns:
            List of (label, confidence) tuples
        """
        if self.svm is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Get probabilities
        probas = self.svm.predict_proba(features)
        
        results = []
        for proba in probas:
            predicted_idx = np.argmax(proba)
            confidence = proba[predicted_idx]
            
            if confidence < self.unknown_threshold:
                label = "Unknown"
            elif confidence < self.svm_threshold:
                label = self.label_encoder.classes_[predicted_idx] + "?"
            else:
                label = self.label_encoder.classes_[predicted_idx]
            
            results.append((label, confidence))
        
        return results
    
    def save_model(self, filepath: str):
        """Save trained model to file"""
        if self.svm is None:
            raise ValueError("No model to save. Train first.")
        
        model_data = {
            'svm': self.svm,
            'label_encoder': self.label_encoder,
            'best_params': self.best_params
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model from file"""
        model_data = joblib.load(filepath)
        
        self.svm = model_data['svm']
        self.label_encoder = model_data['label_encoder']
        self.best_params = model_data['best_params']
        
        self.logger.info(f"Model loaded from {filepath}")
        self.logger.info(f"Classes: {self.label_encoder.classes_}")
    
    def add_new_class(self, new_features: np.ndarray, new_label: str, 
                     old_features: np.ndarray, old_labels: np.ndarray) -> Dict[str, Any]:
        """
        Incrementally add new class (student) to existing model
        
        Args:
            new_features: New student features [M, D]
            new_label: New student label
            old_features: Existing features [N, D]
            old_labels: Existing labels [N]
        
        Returns:
            Retraining results
        """
        # Combine old and new data
        all_features = np.vstack([old_features, new_features])
        all_labels = np.concatenate([old_labels, [new_label] * len(new_features)])
        
        # Retrain
        result = self.train(all_features, all_labels, use_ssa=False, 
                          manual_params=self.best_params, verbose=False)
        
        self.logger.info(f"Added new class: {new_label}")
        
        return result


# Test function
def test_svm_classifier():
    """Test SSA-SVM classifier"""
    from sklearn.datasets import make_classification
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config
    
    # Create synthetic dataset
    X, y = make_classification(n_samples=300, n_features=128, n_classes=5,
                               n_informative=100, n_clusters_per_class=1, random_state=42)
    
    # Convert to string labels
    label_names = ['Alice', 'Bob', 'Charlie', 'David', 'Eve']
    y_labels = np.array([label_names[i] for i in y])
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(y_labels))} classes")
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize classifier
    classifier = SSASVMClassifier(config)
    
    # Train
    result = classifier.train(X[:250], y_labels[:250], use_ssa=True, verbose=True)
    
    # Test predictions
    predictions = classifier.predict_batch(X[250:260])
    
    print("\nTest predictions:")
    for i, (pred_label, conf) in enumerate(predictions):
        true_label = y_labels[250 + i]
        match = "✓" if pred_label.replace("?", "") == true_label else "✗"
        print(f"{match} True: {true_label}, Predicted: {pred_label}, Confidence: {conf:.3f}")
    
    # Save and load test
    model_path = 'data/models/test_svm.pkl'
    classifier.save_model(model_path)
    print(f"\nModel saved to {model_path}")
    
    # Load
    classifier2 = SSASVMClassifier(config)
    classifier2.load_model(model_path)
    print("Model loaded successfully")


if __name__ == '__main__':
    test_svm_classifier()
