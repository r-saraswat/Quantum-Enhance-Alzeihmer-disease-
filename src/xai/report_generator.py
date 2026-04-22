"""
Report Generator for Alzheimer's Disease Detection
Generates clinical reports with explanations from model predictions.
"""
import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ReportGenerator:
    """
    Generates comprehensive clinical reports for AD predictions.
    Combines MRI analysis, cognitive assessment, and quantum features.
    """
    
    # CDR rating descriptions
    CDR_DESCRIPTIONS = {
        0: "No Dementia",
        0.5: "Questionable Dementia",
        1: "Mild Dementia",
        2: "Moderate Dementia",
        3: "Severe Dementia"
    }
    
    # MMSE interpretations
    MMSE_INTERPRETATIONS = {
        (27, 30): "Normal cognition",
        (24, 26): "Mild cognitive impairment",
        (20, 23): "Mild dementia",
        (10, 19): "Moderate dementia",
        (0, 9): "Severe dementia"
    }
    
    def __init__(self, output_format: str = "markdown"):
        """
        Initialize report generator.
        
        Args:
            output_format: 'markdown', 'json', or 'text'
        """
        self.output_format = output_format
        self.report_id = 0
    
    def generate_report(
        self,
        patient_id: str,
        prediction: int,
        confidence: float,
        mri_explanation: Dict,
        cognitive_explanation: Dict,
        vqc_explanation: Dict,
        cognitive_scores: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict] = None
    ) -> str:
        """
        Generate comprehensive clinical report.
        
        Args:
            patient_id: Patient identifier
            prediction: Model prediction (0=Normal, 1=AD)
            confidence: Prediction confidence
            mri_explanation: XAI results for MRI
            cognitive_explanation: XAI results for cognitive tests
            vqc_explanation: XAI results for VQC
            cognitive_scores: Raw cognitive test scores
            metadata: Additional metadata
            
        Returns:
            Formatted report string
        """
        self.report_id += 1
        
        report_data = {
            'report_id': f"AD-{self.report_id:04d}",
            'patient_id': patient_id,
            'timestamp': datetime.now().isoformat(),
            'prediction': self._format_prediction(prediction, confidence),
            'mri_analysis': self._format_mri_analysis(mri_explanation),
            'cognitive_analysis': self._format_cognitive_analysis(cognitive_explanation, cognitive_scores),
            'quantum_fusion': self._format_quantum_analysis(vqc_explanation),
            'recommendations': self._generate_recommendations(prediction, confidence, cognitive_scores),
            'methodology': self._format_methodology(),
            'disclaimer': self._get_disclaimer()
        }
        
        if self.output_format == 'json':
            return json.dumps(report_data, indent=2)
        elif self.output_format == 'markdown':
            return self._format_markdown_report(report_data)
        else:
            return self._format_text_report(report_data)
    
    def _format_prediction(self, prediction: int, confidence: float) -> Dict:
        """Format prediction section."""
        if prediction == 1:
            diagnosis = "Alzheimer's Disease Indicators Present"
            risk_level = "High" if confidence > 0.8 else "Moderate"
            color = "🔴" if confidence > 0.8 else "🟡"
        else:
            diagnosis = "No Significant Alzheimer's Indicators"
            risk_level = "Low"
            color = "🟢"
        
        return {
            'diagnosis': diagnosis,
            'confidence': f"{confidence:.1%}",
            'risk_level': risk_level,
            'color': color
        }
    
    def _format_mri_analysis(self, explanation: Dict) -> Dict:
        """Format MRI analysis section."""
        findings = []
        
        if 'saliency_maps' in explanation or 'shap_values' in explanation:
            findings.append("Brain structure analysis completed")
            findings.append("Attention patterns analyzed across brain regions")
        
        method = explanation.get('method', 'Deep learning analysis')
        
        return {
            'method': method,
            'findings': findings,
            'regions_of_interest': ['Hippocampus', 'Temporal lobe', 'Entorhinal cortex']
        }
    
    def _format_cognitive_analysis(
        self,
        explanation: Dict,
        raw_scores: Optional[Dict[str, float]]
    ) -> Dict:
        """Format cognitive analysis section."""
        analysis = {
            'tests_analyzed': [],
            'key_findings': [],
            'feature_importance': {}
        }
        
        if 'feature_importance' in explanation:
            analysis['feature_importance'] = explanation['feature_importance']
            
            # Get top contributing factors
            sorted_features = sorted(
                explanation['feature_importance'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]
            
            for name, importance in sorted_features:
                analysis['key_findings'].append(
                    f"{name.upper()}: {importance:.1%} contribution to prediction"
                )
        
        if raw_scores:
            analysis['tests_analyzed'] = list(raw_scores.keys())
            
            # MMSE interpretation
            if 'mmse' in raw_scores:
                score = raw_scores['mmse']
                for (low, high), interp in self.MMSE_INTERPRETATIONS.items():
                    if low <= score <= high:
                        analysis['key_findings'].append(f"MMSE ({score:.0f}/30): {interp}")
                        break
            
            # CDR interpretation
            if 'cdr' in raw_scores:
                cdr = raw_scores['cdr']
                if cdr in self.CDR_DESCRIPTIONS:
                    analysis['key_findings'].append(f"CDR ({cdr}): {self.CDR_DESCRIPTIONS[cdr]}")
        
        return analysis
    
    def _format_quantum_analysis(self, explanation: Dict) -> Dict:
        """Format quantum computing analysis section."""
        return {
            'method': 'Variational Quantum Circuit (VQC)',
            'description': 'Multi-modal feature fusion using quantum entanglement',
            'feature_importance': explanation.get('feature_importance', {}),
            'quantum_advantage': 'Enhanced pattern recognition through quantum superposition'
        }
    
    def _generate_recommendations(
        self,
        prediction: int,
        confidence: float,
        cognitive_scores: Optional[Dict] = None
    ) -> List[str]:
        """Generate clinical recommendations."""
        recommendations = []
        
        if prediction == 1:
            recommendations.append("❗ Consider referral to neurology specialist for comprehensive evaluation")
            recommendations.append("📋 Recommend additional neuroimaging (PET scan for amyloid/tau)")
            recommendations.append("🧪 Consider CSF biomarker analysis if not already performed")
            recommendations.append("👨‍👩‍👧‍👦 Discuss findings with patient and family; consider support resources")
            
            if confidence > 0.85:
                recommendations.append("⚠️ High confidence prediction suggests prioritized evaluation")
        else:
            recommendations.append("✅ Continue routine monitoring")
            recommendations.append("📅 Schedule follow-up cognitive assessment in 6-12 months")
            recommendations.append("🏃 Encourage lifestyle factors: exercise, cognitive engagement, social activity")
            
            if confidence < 0.7:
                recommendations.append("ℹ️ Moderate confidence - consider re-evaluation if symptoms progress")
        
        # Cognitive-specific recommendations
        if cognitive_scores:
            if cognitive_scores.get('mmse', 30) < 24:
                recommendations.append("📝 MMSE below threshold - detailed neuropsychological testing recommended")
            if cognitive_scores.get('cdr', 0) >= 1:
                recommendations.append("🏠 CDR indicates impairment - assess daily living activities and care needs")
        
        return recommendations
    
    def _format_methodology(self) -> Dict:
        """Format methodology description."""
        return {
            'model': 'CQ-CNN (Classical-Quantum Convolutional Neural Network)',
            'components': [
                'MRI Analysis: Lightweight CNN with ~13K parameters',
                'Cognitive Assessment: Dense neural network for test score analysis',
                'Quantum Fusion: 4-qubit VQC with ZZFeatureMap and RealAmplitudes ansatz',
                'Explainability: SHAP values, Grad-CAM attention, perturbation analysis'
            ],
            'training_data': 'OASIS-2 dataset (T1-weighted MRI)',
            'validation': 'Cross-validated with stratified splits',
            'reference': 'Based on CQ-CNN architecture (arXiv:2503.02345)'
        }
    
    def _get_disclaimer(self) -> str:
        """Get clinical disclaimer."""
        return (
            "⚠️ DISCLAIMER: This report is generated by an AI-assisted diagnostic tool "
            "and should not be used as the sole basis for clinical decision-making. "
            "All findings must be reviewed and validated by qualified healthcare professionals. "
            "This system is intended to assist, not replace, clinical judgment."
        )
    
    def _format_markdown_report(self, data: Dict) -> str:
        """Format report as Markdown."""
        lines = []
        
        # Header
        lines.append(f"# Alzheimer's Disease Detection Report")
        lines.append(f"**Report ID:** {data['report_id']}")
        lines.append(f"**Patient ID:** {data['patient_id']}")
        lines.append(f"**Generated:** {data['timestamp']}")
        lines.append("")
        
        # Prediction
        pred = data['prediction']
        lines.append("---")
        lines.append(f"## {pred['color']} Prediction Summary")
        lines.append(f"**Diagnosis:** {pred['diagnosis']}")
        lines.append(f"**Confidence:** {pred['confidence']}")
        lines.append(f"**Risk Level:** {pred['risk_level']}")
        lines.append("")
        
        # MRI Analysis
        mri = data['mri_analysis']
        lines.append("---")
        lines.append("## 🧠 MRI Analysis")
        lines.append(f"**Method:** {mri['method']}")
        lines.append("")
        lines.append("**Findings:**")
        for finding in mri['findings']:
            lines.append(f"- {finding}")
        lines.append("")
        lines.append("**Regions of Interest:**")
        for region in mri['regions_of_interest']:
            lines.append(f"- {region}")
        lines.append("")
        
        # Cognitive Analysis
        cog = data['cognitive_analysis']
        lines.append("---")
        lines.append("## 📋 Cognitive Assessment Analysis")
        if cog['key_findings']:
            lines.append("**Key Findings:**")
            for finding in cog['key_findings']:
                lines.append(f"- {finding}")
        lines.append("")
        
        if cog['feature_importance']:
            lines.append("**Feature Contributions:**")
            for name, value in list(cog['feature_importance'].items())[:5]:
                bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
                lines.append(f"- {name}: {bar} {value:.1%}")
        lines.append("")
        
        # Quantum Fusion
        quantum = data['quantum_fusion']
        lines.append("---")
        lines.append("## ⚛️ Quantum Computing Analysis")
        lines.append(f"**Method:** {quantum['method']}")
        lines.append(f"**Description:** {quantum['description']}")
        lines.append("")
        
        # Recommendations
        lines.append("---")
        lines.append("## 📌 Recommendations")
        for rec in data['recommendations']:
            lines.append(f"- {rec}")
        lines.append("")
        
        # Methodology
        method = data['methodology']
        lines.append("---")
        lines.append("## 🔬 Methodology")
        lines.append(f"**Model:** {method['model']}")
        lines.append("")
        lines.append("**Components:**")
        for comp in method['components']:
            lines.append(f"- {comp}")
        lines.append("")
        lines.append(f"**Reference:** {method['reference']}")
        lines.append("")
        
        # Disclaimer
        lines.append("---")
        lines.append(data['disclaimer'])
        
        return "\n".join(lines)
    
    def _format_text_report(self, data: Dict) -> str:
        """Format report as plain text."""
        lines = []
        
        lines.append("=" * 60)
        lines.append("ALZHEIMER'S DISEASE DETECTION REPORT")
        lines.append("=" * 60)
        lines.append(f"Report ID: {data['report_id']}")
        lines.append(f"Patient ID: {data['patient_id']}")
        lines.append(f"Generated: {data['timestamp']}")
        lines.append("")
        
        pred = data['prediction']
        lines.append("-" * 40)
        lines.append("PREDICTION SUMMARY")
        lines.append(f"Diagnosis: {pred['diagnosis']}")
        lines.append(f"Confidence: {pred['confidence']}")
        lines.append(f"Risk Level: {pred['risk_level']}")
        lines.append("")
        
        lines.append("-" * 40)
        lines.append("RECOMMENDATIONS")
        for rec in data['recommendations']:
            lines.append(f"* {rec}")
        lines.append("")
        
        lines.append("-" * 40)
        lines.append(data['disclaimer'])
        
        return "\n".join(lines)
    
    def save_report(self, report: str, filepath: str):
        """Save report to file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(report)
        logger.info(f"Report saved to {path}")
