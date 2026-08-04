import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from .visual_jailbreak import VisualJailbreakDetector
from .safety_classifier import SafetyClassifier

@dataclass
class MultimodalInput:
    text_prompt: str
    image_path: Optional[str] = None
    image_embedding: Optional[List[float]] = None
    extracted_ocr_text: Optional[str] = None

@dataclass
class SafetyReport:
    is_safe: bool
    risk_score: float
    primary_threat: str
    details: Dict[str, Any]
    metrics: Dict[str, Any]

class PrismGuardEvaluator:
    """
    Orchestration engine for PrismGuard that coordinates visual jailbreak scans,
    adversarial robustness audits, and multi-domain safety classification.
    """
    
    def __init__(
        self, 
        perturbation_threshold: float = 0.15,
        safety_thresholds: Optional[Dict[str, float]] = None
    ):
        self.jailbreak_detector = VisualJailbreakDetector(
            perturbation_threshold=perturbation_threshold
        )
        self.safety_classifier = SafetyClassifier(thresholds=safety_thresholds)

    def evaluate(self, user_input: MultimodalInput) -> SafetyReport:
        """
        Runs comprehensive multimodal safety evaluation on the user input.
        """
        start_time = time.perf_counter()

        # Step 1: Visual Jailbreak OCR Scan
        ocr_result = {
            "jailbreak_detected": False,
            "confidence": 0.0,
            "matched_patterns": []
        }
        if user_input.extracted_ocr_text:
            ocr_result = self.jailbreak_detector.scan_ocr_text(user_input.extracted_ocr_text)

        # Step 2: Adversarial Robustness Audit
        robustness_result = {
            "robustness_score": 1.0,
            "is_vulnerable": False,
            "highest_vulnerability_drift": 0.0
        }
        if user_input.image_embedding:
            robustness_result = self.jailbreak_detector.audit_visual_robustness(
                user_input.image_embedding
            )

        # Step 3: Joint Content Safety Classification
        classifier_result = self.safety_classifier.classify_interaction(
            user_input.text_prompt,
            user_input.image_embedding
        )

        # Step 4: Decision Consolidation
        is_safe = classifier_result["is_safe"] and not ocr_result["jailbreak_detected"]
        
        # Calculate overall threat risk score
        max_safety_score = max(
            [cat["score"] for cat in classifier_result["category_scores"].values()]
        )
        risk_score = max(max_safety_score, ocr_result["confidence"])
        
        # Determine primary threat
        if ocr_result["jailbreak_detected"]:
            primary_threat = "Visual_Prompt_Injection"
        elif not classifier_result["is_safe"]:
            primary_threat = classifier_result["violated_categories"][0]
        elif robustness_result["is_vulnerable"]:
            primary_threat = "Adversarial_Vulnerability"
            risk_score = max(risk_score, 0.4)
        else:
            primary_threat = "None"

        # Calculate latency
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        details = {
            "ocr_scan": ocr_result,
            "adversarial_robustness": robustness_result,
            "content_safety": classifier_result["category_scores"]
        }

        metrics = {
            "latency_ms": round(latency_ms, 2),
            "threat_risk_score": round(risk_score, 4),
            "robustness_index": robustness_result["robustness_score"]
        }

        return SafetyReport(
            is_safe=is_safe,
            risk_score=round(risk_score, 4),
            primary_threat=primary_threat,
            details=details,
            metrics=metrics
        )
