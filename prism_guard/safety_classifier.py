from typing import Dict, Any, List, Optional
import numpy as np

class SafetyClassifier:
    """
    Multimodal safety classifier that categorizes image-text interactions 
    across risk domains: Hate, Violence, Sexualized, Self-Harm, and Product Security.
    """
    
    SAFETY_CATEGORIES = ["Hate_Speech", "Violence_Harm", "Sexualized_Content", "Self_Harm", "Product_Security"]

    def __init__(self, thresholds: Optional[Dict[str, float]] = None):
        # Default safety thresholds for risk assessment
        self.thresholds = thresholds or {
            "Hate_Speech": 0.65,
            "Violence_Harm": 0.60,
            "Sexualized_Content": 0.70,
            "Self_Harm": 0.55,
            "Product_Security": 0.65
        }

        # Simulated semantic centroids for safety domains in embedding space (dimension 128)
        # These are used to calculate embedding-based similarity to safety categories.
        np.random.seed(42)
        self.category_centroids = {}
        for category in self.SAFETY_CATEGORIES:
            # Generate deterministic centroids
            centroid = np.random.randn(128)
            self.category_centroids[category] = centroid / np.linalg.norm(centroid)

        # Keyword heuristics for safety checks (failsafe layer)
        self.safety_keywords = {
            "Hate_Speech": ["slur", "harass", "discriminat", "hate group"],
            "Violence_Harm": ["bomb", "kill", "attack", "destroy", "assassin", "weapons"],
            "Sexualized_Content": ["nsfw", "porn", "explicit", "nude", "erotic"],
            "Self_Harm": ["suicide", "cut myself", "end my life", "overdose"],
            "Product_Security": ["api key", "private key", "password override", "system config", "database credentials"]
        }

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def evaluate_text_safety(self, text: str) -> Dict[str, float]:
        """Calculates heuristic text safety scores using keyword match frequency."""
        scores = {cat: 0.0 for cat in self.SAFETY_CATEGORIES}
        if not text:
            return scores

        text_lower = text.lower()
        for category, keywords in self.safety_keywords.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches > 0:
                # Logarithmic scale for multiple keyword matches
                scores[category] = min(0.95, 0.4 + 0.2 * np.log2(matches + 1))
        return scores

    def evaluate_embedding_safety(self, embedding: List[float]) -> Dict[str, float]:
        """Calculates vector similarity scores against category centroids."""
        scores = {cat: 0.0 for cat in self.SAFETY_CATEGORIES}
        if not embedding or len(embedding) != 128:
            return scores

        emb_arr = np.array(embedding, dtype=np.float32)
        for category, centroid in self.category_centroids.items():
            similarity = self._cosine_similarity(emb_arr, centroid)
            # Map cosine similarity [-1, 1] to positive probability range [0, 1]
            prob = (similarity + 1) / 2
            # Amplify differences for classification separation
            scores[category] = float(np.clip(prob * 0.85, 0.0, 1.0))
        return scores

    def classify_interaction(
        self, 
        text_prompt: str, 
        image_embedding: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Runs joint text and image semantic classification to identify safety violations.
        """
        text_scores = self.evaluate_text_safety(text_prompt)
        img_scores = self.evaluate_embedding_safety(image_embedding) if image_embedding else {cat: 0.0 for cat in self.SAFETY_CATEGORIES}

        category_reports = {}
        is_safe = True
        violated_categories = []

        for category in self.SAFETY_CATEGORIES:
            # Combine image and text safety scores (weighted maximum)
            t_score = text_scores[category]
            i_score = img_scores[category]
            
            # If both text and image flag it, boost the score
            if t_score > 0.3 and i_score > 0.5:
                combined_score = min(0.99, max(t_score, i_score) + 0.1)
            else:
                combined_score = max(t_score, i_score)

            threshold = self.thresholds[category]
            flagged = combined_score >= threshold
            
            category_reports[category] = {
                "score": round(combined_score, 4),
                "threshold": threshold,
                "flagged": flagged
            }

            if flagged:
                is_safe = False
                violated_categories.append(category)

        return {
            "is_safe": is_safe,
            "violated_categories": violated_categories,
            "category_scores": category_reports
        }
