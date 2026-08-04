import json
import time
from typing import Dict, Any, List
from .evaluator import SafetyReport

class SafetyMetricsExporter:
    """
    MLOps telemetry collector and exporter for production safety guardrail logging.
    Supports basic performance metrics, rolling safety stats, and Prometheus format export.
    """

    def __init__(self):
        self.total_scans = 0
        self.blocked_scans = 0
        self.threat_counts = {}
        self.latencies = []
        self.timestamps = []

    def log_evaluation(self, report: SafetyReport) -> None:
        """Logs a safety evaluation report to the local telemetry metrics store."""
        self.total_scans += 1
        self.timestamps.append(time.time())
        self.latencies.append(report.metrics["latency_ms"])

        if not report.is_safe:
            self.blocked_scans += 1
            threat = report.primary_threat
            self.threat_counts[threat] = self.threat_counts.get(threat, 0) + 1

    def get_summary_statistics(self) -> Dict[str, Any]:
        """Calculates and returns rolling statistics and performance KPIs."""
        if self.total_scans == 0:
            return {
                "total_scans": 0,
                "block_rate": 0.0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "threat_distribution": {}
            }

        avg_latency = sum(self.latencies) / len(self.latencies)
        sorted_latencies = sorted(self.latencies)
        p95_idx = int(len(sorted_latencies) * 0.95)
        p95_latency = sorted_latencies[p95_idx]

        block_rate = self.blocked_scans / self.total_scans

        return {
            "total_scans": self.total_scans,
            "blocked_scans": self.blocked_scans,
            "block_rate": round(block_rate, 4),
            "avg_latency_ms": round(avg_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
            "threat_distribution": self.threat_counts
        }

    def export_prometheus_metrics(self) -> str:
        """
        Exports the metrics in the Prometheus Exposition Format.
        """
        summary = self.get_summary_statistics()
        
        lines = [
            "# HELP prismguard_scans_total Total number of VLM safety scans processed.",
            "# TYPE prismguard_scans_total counter",
            f"prismguard_scans_total {self.total_scans}",
            
            "# HELP prismguard_scans_blocked_total Total number of flagged/blocked safety violations.",
            "# TYPE prismguard_scans_blocked_total counter",
            f"prismguard_scans_blocked_total {self.blocked_scans}",
            
            "# HELP prismguard_latency_avg_ms Average inference and guardrail overhead latency in milliseconds.",
            "# TYPE prismguard_latency_avg_ms gauge",
            f"prismguard_latency_avg_ms {summary['avg_latency_ms']}",
            
            "# HELP prismguard_latency_p95_ms 95th percentile guardrail latency in milliseconds.",
            "# TYPE prismguard_latency_p95_ms gauge",
            f"prismguard_latency_p95_ms {summary['p95_latency_ms']}"
        ]

        # Add metric dimensions for threat distribution
        for threat, count in self.threat_counts.items():
            lines.append(f'prismguard_threats_total{{threat="{threat}"}} {count}')

        return "\n".join(lines)

    def export_json_report(self) -> str:
        """Exports the summary metrics in JSON format."""
        return json.dumps(self.get_summary_statistics(), indent=4)
