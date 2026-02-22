"""
Activity Classifier using Random Forest
Classifies student activities based on pose features
Detects: sleeping, using_mobile, reading, writing, standing, hand_raising
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path
from typing import Dict, Any, List, Tuple
import logging


class ActivityClassifier:
    """
    Activity classifier using Random Forest
    Classifies activities from 24-dim pose features
    """
    
    ACTIVITY_CATEGORIES = [
        'sleeping',
        'using_mobile',
        'reading',
        'writing',
        'sitting',
        'hand_raising'
    ]
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize activity classifier
        
        Args:
            config: Configuration dictionary
        """
        self.config = config['engagement']
        self.categories = self.config.get('categories', self.ACTIVITY_CATEGORIES)
        
        # Random Forest config
        rf_config = self.config.get('random_forest', {})
        self.n_estimators = rf_config.get('n_estimators', 100)
        self.max_depth = rf_config.get('max_depth', 15)
        self.min_samples_split = rf_config.get('min_samples_split', 5)
        
        # Model
        self.model = None
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        
        self.logger = logging.getLogger('ActivityClassifier')
    
    def train(self, features: np.ndarray, labels: np.ndarray, 
             verbose: bool = True) -> Dict[str, Any]:
        """
        Train activity classifier
        
        Args:
            features: Feature matrix [N, 24]
            labels: Label array [N] (activity categories)
            verbose: Print training info
        
        Returns:
            Training results
        """
        self.logger.info(f"Training activity classifier with {len(features)} samples")
        
        # Encode labels
        labels_encoded = self.label_encoder.fit_transform(labels)
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            random_state=42,
            n_jobs=-1
        )
        
        self.model.fit(features, labels_encoded)
        self.is_trained = True
        
        # Training accuracy
        train_acc = self.model.score(features, labels_encoded)
        
        result = {
            'train_accuracy': train_acc,
            'num_samples': len(features),
            'num_classes': len(np.unique(labels)),
            'classes': self.label_encoder.classes_.tolist()
        }
        
        if verbose:
            print(f"\nActivity Classifier Training Complete!")
            print(f"Training accuracy: {train_acc:.4f}")
            print(f"Classes: {self.label_encoder.classes_}")
        
        return result
    
    def predict(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Predict activity for single feature vector
        
        Args:
            features: Feature vector [24]
        
        Returns:
            (activity_class, confidence)
        """
        if not self.is_trained:
            # Use rule-based heuristics if not trained
            return self._rule_based_prediction(features)
        
        # Reshape if needed
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Get probabilities
        probas = self.model.predict_proba(features)[0]
        predicted_idx = np.argmax(probas)
        confidence = probas[predicted_idx]
        
        activity_class = self.label_encoder.classes_[predicted_idx]
        
        return activity_class, confidence
    
    def predict_batch(self, features: np.ndarray) -> List[Tuple[str, float]]:
        """
        Predict activity for batch of features
        
        Args:
            features: Feature matrix [N, 24]
        
        Returns:
            List of (class, confidence) tuples
        """
        if not self.is_trained:
            # Use rule-based for each
            return [self._rule_based_prediction(f) for f in features]
        
        # Get probabilities
        probas = self.model.predict_proba(features)
        
        results = []
        for proba in probas:
            predicted_idx = np.argmax(proba)
            confidence = proba[predicted_idx]
            activity_class = self.label_encoder.classes_[predicted_idx]
            results.append((activity_class, confidence))
        
        return results
    
    def _rule_based_prediction(self, features: np.ndarray) -> Tuple[str, float]:
        """
        Rule-based activity prediction (fallback if not trained)
        Based on pose feature analysis
        
        Args:
            features: Feature vector [24]
        
        Returns:
            (activity_class, confidence)
        """
        # Feature indices (from pose_features.py)
        # Head pose features [0-3]
        head_pitch = features[0]
        looking_down = features[2]
        looking_up = features[3]
        
        # Body posture features [4-7]
        torso_lean = features[5]
        forward_lean = features[6]
        slouching = features[7]
        
        # Hand activity features [8-15]
        left_hand_raised = features[8]
        right_hand_raised = features[9]
        hand_on_face = max(features[10], features[11])
        writing = max(features[12], features[13])
        phone_usage = features[14]
        
        # Temporal features [16-23]
        pose_stability = features[16]
        movement_freq = features[17]
        activity_level = features[23]
        
        # Rule-based classification with priority order
        
        # 1. Hand Raising (highest priority for classroom interaction)
        hand_raised = max(left_hand_raised, right_hand_raised)
        if hand_raised > 0.5:
            return 'hand_raising', 0.90
        
        # 2. Using Mobile - Primary check (phone_usage feature)
        if phone_usage > 0.3:  # Lowered threshold from 0.5
            return 'using_mobile', 0.85
        
        # 2b. Using Mobile - Backup check (looking down + hands together)
        # This catches cases where hands are at chest/face level
        hands_clasped = features[15]  # hands_clasped feature
        if looking_down > 0.5 and hands_clasped > 0.5:
            return 'using_mobile', 0.80
        
        # 3. Sleeping (head down on desk with high stability)
        if looking_down > 0.7 and slouching > 0.6 and pose_stability > 0.7:
            return 'sleeping', 0.85
        
        # Alternative sleeping: head on desk (hand on face + very stable + looking down)
        if hand_on_face > 0.6 and pose_stability > 0.8 and looking_down > 0.5:
            return 'sleeping', 0.80
        
        # 4. Writing (active hand movement at desk level)
        if writing > 0.5 and pose_stability > 0.6:
            return 'writing', 0.80
        
        # 5. Reading (looking down but not writing, stable posture)
        if looking_down > 0.5 and pose_stability > 0.6 and writing < 0.3:
            return 'reading', 0.75
        
        # Default fallback: determine most likely activity based on posture
        # If looking down with some stability -> reading
        if looking_down > 0.4:
            return 'reading', 0.65
        
        # Default for neutral sitting posture (upright, not doing specific activity)
        # This covers normal sitting, paying attention, or neutral posture
        return 'sitting', 0.60
    
    def get_activity_confidence(self, activity_class: str) -> float:
        """
        Get baseline confidence for activity type (for weighting/filtering)
        
        Args:
            activity_class: Activity category
        
        Returns:
            Confidence baseline (0-1)
        """
        confidence_map = {
            'hand_raising': 0.9,     # Very confident when detected
            'using_mobile': 0.85,    # High confidence
            'sleeping': 0.85,        # High confidence
            'writing': 0.80,         # Good confidence
            'reading': 0.75,         # Moderate confidence
            'sitting': 0.70          # Moderate confidence
        }
        
        return confidence_map.get(activity_class, 0.5)
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if not self.is_trained:
            raise ValueError("Model not trained yet")
        
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder
        }
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.is_trained = True
        
        self.logger.info(f"Model loaded from {filepath}")


# Test function
def test_activity_classifier():
    """Test activity classifier with synthetic data"""
    import sys
    sys.path.append('.')
    from src.utils.utils import load_config
    
    # Load config
    config = load_config('config/config.yaml')
    
    # Initialize classifier
    classifier = ActivityClassifier(config)
    
    print("Testing with rule-based predictions (no training)...\n")
    
    # Create test scenarios
    # Format: [head_pitch, yaw, looking_down, looking_up, shoulder_angle, torso_lean, 
    #          forward_lean, slouching, left_hand_raised, right_hand_raised, 
    #          left_hand_on_face, right_hand_on_face, left_writing, right_writing, 
    #          phone_usage, hands_clasped, pose_stability, movement_freq, 
    #          static_duration, fidgeting, head_var, hand_var, torso_var, activity_level]
    
    scenarios = [
        ("Hand raised", np.array([0, 0, 0, 0, 0, 90, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0.7, 0.2, 1, 0, 5, 10, 3, 0.1])),
        ("Writing", np.array([20, 0, 0.6, 0, 0, 85, 0.8, 0, 0, 0, 0, 0, 0, 0.8, 0, 0, 0.7, 0.3, 1, 0, 8, 15, 5, 0.2])),
        ("Reading", np.array([25, 0, 0.7, 0, 0, 85, 0.7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8, 0.1, 1, 0, 3, 5, 2, 0.1])),
        ("Using mobile", np.array([30, 0, 0.8, 0, 0, 95, 0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0, 0.7, 0.2, 1, 0, 5, 8, 4, 0.15])),
        ("Sleeping", np.array([50, 0, 1.0, 0, 0, 120, 0, 0.9, 0, 0, 0, 0, 0, 0, 0, 0, 0.9, 0.05, 1, 0, 1, 2, 1, 0.05])),
        ("Standing", np.array([0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.7, 0.2, 1, 0, 5, 8, 3, 0.15])),
    ]
    
    for desc, features in scenarios:
        activity, conf = classifier.predict(features)
        baseline_conf = classifier.get_activity_confidence(activity)
        print(f"{desc:20s} → {activity:15s} (conf: {conf:.2f}, baseline: {baseline_conf:.2f})")


if __name__ == '__main__':
    test_activity_classifier()
