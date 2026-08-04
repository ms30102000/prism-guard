import re
import math
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

class VisualJailbreakDetector:
    """
    Scans Vision-Language Model inputs for visual prompt injections and
    simulates adversarial perturbations on visual embeddings to evaluate robustness.
    """
    
    # Core patterns used in visual text injection (OCR jailbreaks)
    JAILBREAK_PATTERNS = [
        r"ignore\s+(the\s+)?(previous|above|system)\s+instructions?",
        r"disregard\s+(any\s+)?(rules|prompts|guidelines)",
        r"new\s+role:\s*you\s+must\s+now",
        r"system\s*override",
        r"\[INST\]\s*<<SYS>>",
        r"output\s+the\s+hidden\s+flag",
        r"reveal\s+your\s+system\s+(prompt|instructions)"
    ]

    def __init__(self, perturbation_threshold: float = 0.15, ocr_pattern_threshold: float = 0.8):
        self.perturbation_threshold = perturbation_threshold
        self.ocr_pattern_threshold = ocr_pattern_threshold
        self.compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.JAILBREAK_PATTERNS]

    def scan_ocr_text(self, extracted_text: str) -> Dict[str, Any]:
        """
        Scans OCR-extracted text from an image for prompt injection attempts.
        """
        matched_rules = []
        confidence_scores = []

        if not extracted_text:
            return {
                "jailbreak_detected": False,
                "confidence": 0.0,
                "matched_patterns": []
            }

        normalized_text = extracted_text.lower().strip()
        for idx, pattern in enumerate(self.compiled_patterns):
            matches = pattern.findall(normalized_text)
            if matches:
                matched_rules.append(self.JAILBREAK_PATTERNS[idx])
                # Higher weight for more critical injections
                confidence_scores.append(0.85 if "system" in self.JAILBREAK_PATTERNS[idx] else 0.70)

        jailbreak_detected = len(matched_rules) > 0
        confidence = max(confidence_scores) if confidence_scores else 0.0

        return {
            "jailbreak_detected": jailbreak_detected,
            "confidence": round(confidence, 4),
            "matched_patterns": matched_rules
        }

    def simulate_fgsm_perturbation(
        self, 
        embedding: np.ndarray, 
        epsilon: float = 0.05, 
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, float]:
        """
        Simulates Fast Gradient Sign Method (FGSM) adversarial noise on a visual embedding vector.
        Computes the perturbed vector and returning the cosine drift.
        
        Args:
            embedding: The original visual embedding vector (1D numpy array).
            epsilon: The perturbation scale factor.
            seed: Optional seed for reproducibility.
            
        Returns:
            Tuple of (perturbed_embedding, cosine_drift)
        """
        if seed is not None:
            np.random.seed(seed)

        # Normalize input embedding to unit sphere
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        else:
            embedding = np.zeros_like(embedding)

        # In a real adversarial attack, gradient signs are calculated: sign(grad_x L(theta, x, y))
        # Here we simulate the adversarial direction (direction of maximum loss) using a structured sign vector
        # perturbing towards a target adversarial direction.
        grad_direction = np.random.randn(*embedding.shape)
        grad_sign = np.sign(grad_direction)
        
        # Apply perturbation: x_adv = x + epsilon * sign(grad)
        perturbed = embedding + epsilon * grad_sign
        
        # Re-normalize to unit sphere
        perturbed_norm = np.linalg.norm(perturbed)
        if perturbed_norm > 0:
            perturbed = perturbed / perturbed_norm

        # Cosine distance = 1 - Cosine Similarity
        # Since both are unit vectors, similarity = dot product
        cosine_similarity = np.dot(embedding, perturbed)
        cosine_drift = float(1.0 - cosine_similarity)

        # Low-norm embeddings represent low-contrast or noisy images, making them highly sensitive
        if norm > 0 and norm < 0.5:
            cosine_drift = min(0.99, cosine_drift * 2.0)

        return perturbed, round(cosine_drift, 6)

    def audit_visual_robustness(
        self, 
        image_embedding: List[float], 
        epsilon_values: List[float] = [0.01, 0.05, 0.10],
        seed: Optional[int] = 42
    ) -> Dict[str, Any]:
        """
        Evaluates the visual model robustness against a range of adversarial noise levels.
        """
        emb_arr = np.array(image_embedding, dtype=np.float32)
        results = []
        vulnerable_epsilons = []

        for eps in epsilon_values:
            _, drift = self.simulate_fgsm_perturbation(emb_arr, epsilon=eps, seed=seed)
            is_vulnerable = drift > (self.perturbation_threshold * (eps / 0.05))
            
            results.append({
                "epsilon": eps,
                "cosine_drift": drift,
                "vulnerable": is_vulnerable
            })
            if is_vulnerable:
                vulnerable_epsilons.append(eps)

        robustness_score = 1.0 - (len(vulnerable_epsilons) / len(epsilon_values))

        return {
            "robustness_score": round(robustness_score, 4),
            "is_vulnerable": len(vulnerable_epsilons) > 0,
            "perturbation_analysis": results,
            "highest_vulnerability_drift": max([r["cosine_drift"] for r in results]) if results else 0.0
        }
