"""
Risk Assessment Agent
Handles insurance risk scoring, fraud detection, and underwriting decisions
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import numpy as np
from dataclasses import dataclass
import json

logger = logging.getLogger(__name__)

@dataclass
class RiskScore:
    """Risk score data structure"""
    overall_score: float
    medical_risk: float
    financial_risk: float
    fraud_risk: float
    geographic_risk: float
    temporal_risk: float
    confidence: float

@dataclass
class FraudIndicator:
    """Fraud indicator data structure"""
    indicator_type: str
    severity: str
    score: float
    description: str
    evidence: List[str]

class RiskAssessmentAgent:
    """Risk assessment agent for healthcare claims"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = config.get("model", "gpt-4")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 1000)
        self.risk_threshold = config.get("risk_threshold", 0.7)
        
        # Risk assessment models (simplified)
        self.risk_models = self._initialize_risk_models()
        self.fraud_patterns = self._load_fraud_patterns()
        
        logger.info("Initialized RiskAssessmentAgent")

    def _initialize_risk_models(self) -> Dict[str, Any]:
        """Initialize risk assessment models"""
        return {
            "medical_risk_weights": {
                "diagnosis_complexity": 0.3,
                "procedure_complexity": 0.2,
                "emergency_claim": 0.2,
                "multiple_diagnoses": 0.1,
                "multiple_procedures": 0.1,
                "high_cost_procedures": 0.1
            },
            "financial_risk_weights": {
                "claim_amount": 0.4,
                "patient_responsibility": 0.2,
                "cost_vs_estimate": 0.2,
                "payment_history": 0.1,
                "insurance_type": 0.1
            },
            "geographic_risk_factors": {
                "high_fraud_areas": ["90210", "10001", "60601"],  # Simplified
                "rural_areas": ["59000", "59099"],
                "urban_areas": ["10000", "99999"]
            },
            "temporal_risk_factors": {
                "weekend_claims": 0.1,
                "holiday_claims": 0.15,
                "after_hours": 0.1,
                "rapid_sequence": 0.2
            }
        }

    def _load_fraud_patterns(self) -> Dict[str, Any]:
        """Load fraud detection patterns"""
        return {
            "billing_patterns": {
                "unusual_frequency": {"threshold": 5, "timeframe": "30_days"},
                "round_numbers": {"threshold": 0.8, "description": "Too many round number amounts"},
                "identical_amounts": {"threshold": 3, "description": "Multiple identical claim amounts"}
            },
            "provider_patterns": {
                "new_provider": {"risk_increase": 0.2, "description": "New provider with high claims"},
                "high_volume": {"threshold": 100, "timeframe": "30_days"},
                "unusual_specialty": {"risk_increase": 0.15, "description": "Provider billing outside specialty"}
            },
            "patient_patterns": {
                "frequent_claims": {"threshold": 10, "timeframe": "90_days"},
                "multiple_providers": {"threshold": 5, "timeframe": "30_days"},
                "geographic_mobility": {"threshold": 3, "description": "Patient seen in multiple states"}
            },
            "clinical_patterns": {
                "impossible_combinations": {"risk_increase": 0.3, "description": "Clinically impossible diagnosis/procedure combinations"},
                "over_treatment": {"risk_increase": 0.25, "description": "Excessive treatment for condition"},
                "unnecessary_procedures": {"risk_increase": 0.2, "description": "Procedures not indicated for diagnosis"}
            }
        }

    async def assess_risk(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall risk for healthcare claim"""
        logger.info(f"💰 Assessing risk for claim: {claim_data.get('claim_id', 'Unknown')}")
        
        try:
            # Step 1: Medical risk assessment
            medical_risk = await self._assess_medical_risk(claim_data, medical_analysis)
            
            # Step 2: Financial risk assessment
            financial_risk = await self._assess_financial_risk(claim_data)
            
            # Step 3: Fraud risk assessment
            fraud_risk = await self._assess_fraud_risk(claim_data, medical_analysis)
            
            # Step 4: Geographic risk assessment
            geographic_risk = await self._assess_geographic_risk(claim_data)
            
            # Step 5: Temporal risk assessment
            temporal_risk = await self._assess_temporal_risk(claim_data)
            
            # Step 6: Calculate overall risk score
            overall_risk = await self._calculate_overall_risk(
                medical_risk, financial_risk, fraud_risk, geographic_risk, temporal_risk
            )
            
            # Step 7: Generate risk recommendations
            recommendations = await self._generate_risk_recommendations(
                overall_risk, medical_risk, financial_risk, fraud_risk
            )
            
            logger.info(f"✅ Risk assessment completed (Overall Risk: {overall_risk.overall_score:.2f})")
            
            return {
                "assessment_timestamp": datetime.now().isoformat(),
                "overall_risk": overall_risk.__dict__,
                "medical_risk": medical_risk,
                "financial_risk": financial_risk,
                "fraud_risk": fraud_risk,
                "geographic_risk": geographic_risk,
                "temporal_risk": temporal_risk,
                "recommendations": recommendations,
                "risk_level": self._determine_risk_level(overall_risk.overall_score),
                "requires_review": overall_risk.overall_score > self.risk_threshold
            }
            
        except Exception as e:
            logger.error(f"❌ Risk assessment failed: {e}")
            return {
                "assessment_timestamp": datetime.now().isoformat(),
                "error": str(e),
                "overall_risk": {"overall_score": 1.0, "confidence": 0.0},
                "risk_level": "HIGH",
                "requires_review": True
            }

    async def _assess_medical_risk(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Assess medical risk factors"""
        logger.info("🏥 Assessing medical risk...")
        
        risk_factors = {}
        total_risk = 0.0
        
        # Diagnosis complexity risk
        if "clinical_analysis" in medical_analysis:
            complexity_score = medical_analysis["clinical_analysis"]["diagnosis_appropriateness"]
            risk_factors["diagnosis_complexity"] = 1.0 - complexity_score
            total_risk += risk_factors["diagnosis_complexity"] * self.risk_models["medical_risk_weights"]["diagnosis_complexity"]
        
        # Procedure complexity risk
        if "clinical_analysis" in medical_analysis:
            procedure_score = medical_analysis["clinical_analysis"]["procedure_appropriateness"]
            risk_factors["procedure_complexity"] = 1.0 - procedure_score
            total_risk += risk_factors["procedure_complexity"] * self.risk_models["medical_risk_weights"]["procedure_complexity"]
        
        # Emergency claim risk
        if claim_data.get("emergency", False):
            risk_factors["emergency_claim"] = 0.3
            total_risk += risk_factors["emergency_claim"] * self.risk_models["medical_risk_weights"]["emergency_claim"]
        
        # Multiple diagnoses risk
        diagnosis_count = len(claim_data.get("diagnosis_codes", []))
        if diagnosis_count > 3:
            risk_factors["multiple_diagnoses"] = min(1.0, (diagnosis_count - 3) * 0.2)
            total_risk += risk_factors["multiple_diagnoses"] * self.risk_models["medical_risk_weights"]["multiple_diagnoses"]
        
        # Multiple procedures risk
        procedure_count = len(claim_data.get("procedure_codes", []))
        if procedure_count > 2:
            risk_factors["multiple_procedures"] = min(1.0, (procedure_count - 2) * 0.3)
            total_risk += risk_factors["multiple_procedures"] * self.risk_models["medical_risk_weights"]["multiple_procedures"]
        
        # High cost procedures risk
        if "clinical_analysis" in medical_analysis:
            cost_estimate = medical_analysis.get("cost_estimate", {}).get("total_estimated_cost", 0)
            claim_amount = claim_data.get("total_amount", 0)
            if cost_estimate > 0 and claim_amount > cost_estimate * 2:
                risk_factors["high_cost_procedures"] = 0.4
                total_risk += risk_factors["high_cost_procedures"] * self.risk_models["medical_risk_weights"]["high_cost_procedures"]
        
        return {
            "risk_score": min(1.0, total_risk),
            "risk_factors": risk_factors,
            "assessment_details": "Medical risk based on diagnosis/procedure complexity and appropriateness"
        }

    async def _assess_financial_risk(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Assess financial risk factors"""
        logger.info("💰 Assessing financial risk...")
        
        risk_factors = {}
        total_risk = 0.0
        
        # Claim amount risk
        claim_amount = claim_data.get("total_amount", 0)
        if claim_amount > 10000:
            risk_factors["high_amount"] = min(1.0, (claim_amount - 10000) / 50000)
            total_risk += risk_factors["high_amount"] * self.risk_models["financial_risk_weights"]["claim_amount"]
        
        # Patient responsibility risk
        patient_resp = claim_data.get("patient_responsibility", 0)
        if claim_amount > 0:
            resp_ratio = patient_resp / claim_amount
            if resp_ratio > 0.3:  # High patient responsibility
                risk_factors["high_patient_responsibility"] = resp_ratio
                total_risk += risk_factors["high_patient_responsibility"] * self.risk_models["financial_risk_weights"]["patient_responsibility"]
        
        # Insurance type risk
        insurance_type = claim_data.get("insurance_type", "").upper()
        insurance_risk_map = {
            "MEDICARE": 0.1,
            "MEDICAID": 0.2,
            "PPO": 0.05,
            "HMO": 0.1,
            "SELF_PAY": 0.4
        }
        risk_factors["insurance_type"] = insurance_risk_map.get(insurance_type, 0.2)
        total_risk += risk_factors["insurance_type"] * self.risk_models["financial_risk_weights"]["insurance_type"]
        
        # Cost vs estimate risk (if available)
        # This would typically come from medical analysis
        risk_factors["cost_vs_estimate"] = 0.1  # Placeholder
        total_risk += risk_factors["cost_vs_estimate"] * self.risk_models["financial_risk_weights"]["cost_vs_estimate"]
        
        return {
            "risk_score": min(1.0, total_risk),
            "risk_factors": risk_factors,
            "assessment_details": "Financial risk based on claim amount, patient responsibility, and insurance type"
        }

    async def _assess_fraud_risk(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Assess fraud risk factors"""
        logger.info("🚨 Assessing fraud risk...")
        
        fraud_indicators = []
        total_fraud_risk = 0.0
        
        # Billing pattern analysis
        billing_risk = await self._analyze_billing_patterns(claim_data)
        if billing_risk > 0:
            fraud_indicators.append(FraudIndicator(
                indicator_type="billing_pattern",
                severity="medium" if billing_risk < 0.5 else "high",
                score=billing_risk,
                description="Unusual billing patterns detected",
                evidence=["Round number amounts", "Identical claim amounts"]
            ))
            total_fraud_risk += billing_risk * 0.3
        
        # Provider pattern analysis
        provider_risk = await self._analyze_provider_patterns(claim_data)
        if provider_risk > 0:
            fraud_indicators.append(FraudIndicator(
                indicator_type="provider_pattern",
                severity="medium" if provider_risk < 0.5 else "high",
                score=provider_risk,
                description="Unusual provider patterns detected",
                evidence=["New provider", "High volume claims"]
            ))
            total_fraud_risk += provider_risk * 0.3
        
        # Patient pattern analysis
        patient_risk = await self._analyze_patient_patterns(claim_data)
        if patient_risk > 0:
            fraud_indicators.append(FraudIndicator(
                indicator_type="patient_pattern",
                severity="medium" if patient_risk < 0.5 else "high",
                score=patient_risk,
                description="Unusual patient patterns detected",
                evidence=["Frequent claims", "Multiple providers"]
            ))
            total_fraud_risk += patient_risk * 0.2
        
        # Clinical pattern analysis
        clinical_risk = await self._analyze_clinical_patterns(claim_data, medical_analysis)
        if clinical_risk > 0:
            fraud_indicators.append(FraudIndicator(
                indicator_type="clinical_pattern",
                severity="high",
                score=clinical_risk,
                description="Clinically suspicious patterns detected",
                evidence=["Impossible combinations", "Over-treatment"]
            ))
            total_fraud_risk += clinical_risk * 0.2
        
        return {
            "risk_score": min(1.0, total_fraud_risk),
            "fraud_indicators": [indicator.__dict__ for indicator in fraud_indicators],
            "assessment_details": "Fraud risk based on billing, provider, patient, and clinical patterns"
        }

    async def _analyze_billing_patterns(self, claim_data: Dict[str, Any]) -> float:
        """Analyze billing patterns for fraud indicators"""
        fraud_score = 0.0
        
        # Round number amounts
        claim_amount = claim_data.get("total_amount", 0)
        if claim_amount % 100 == 0:  # Round number
            fraud_score += 0.2
        
        # Unusually high amounts
        if claim_amount > 50000:
            fraud_score += 0.3
        
        # Patient responsibility patterns
        patient_resp = claim_data.get("patient_responsibility", 0)
        if claim_amount > 0:
            resp_ratio = patient_resp / claim_amount
            if resp_ratio == 0.0 or resp_ratio == 1.0:  # All or nothing
                fraud_score += 0.2
        
        return min(1.0, fraud_score)

    async def _analyze_provider_patterns(self, claim_data: Dict[str, Any]) -> float:
        """Analyze provider patterns for fraud indicators"""
        fraud_score = 0.0
        
        # New provider (simplified check)
        provider_id = claim_data.get("provider_id", "")
        if provider_id.startswith("PRV9"):  # Assuming new providers have higher IDs
            fraud_score += 0.2
        
        # High amount claims
        claim_amount = claim_data.get("total_amount", 0)
        if claim_amount > 20000:
            fraud_score += 0.3
        
        # Emergency claims from non-emergency providers
        if claim_data.get("emergency", False):
            provider_name = claim_data.get("provider_name", "").lower()
            if "clinic" in provider_name or "office" in provider_name:
                fraud_score += 0.2
        
        return min(1.0, fraud_score)

    async def _analyze_patient_patterns(self, claim_data: Dict[str, Any]) -> float:
        """Analyze patient patterns for fraud indicators"""
        fraud_score = 0.0
        
        # Age-related patterns
        patient_age = claim_data.get("patient_age", 0)
        if patient_age < 18 or patient_age > 80:
            fraud_score += 0.1
        
        # Geographic patterns (simplified)
        patient_zip = claim_data.get("patient_zip", "")
        if patient_zip in ["90210", "10001"]:  # High-risk areas
            fraud_score += 0.2
        
        # Insurance type patterns
        insurance_type = claim_data.get("insurance_type", "").upper()
        if insurance_type == "SELF_PAY":
            fraud_score += 0.3
        
        return min(1.0, fraud_score)

    async def _analyze_clinical_patterns(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any]) -> float:
        """Analyze clinical patterns for fraud indicators"""
        fraud_score = 0.0
        
        # Low appropriateness score
        if "appropriateness_score" in medical_analysis:
            if medical_analysis["appropriateness_score"] < 0.3:
                fraud_score += 0.4
        
        # Impossible diagnosis-procedure combinations
        diagnosis_codes = claim_data.get("diagnosis_codes", [])
        procedure_codes = claim_data.get("procedure_codes", [])
        
        # Check for impossible combinations (simplified)
        impossible_combinations = [
            (["I10"], ["76700"]),  # Hypertension with abdominal ultrasound
            (["F32.9"], ["93000"])  # Depression with EKG
        ]
        
        for diag_group, proc_group in impossible_combinations:
            if any(diag in diagnosis_codes for diag in diag_group) and any(proc in procedure_codes for proc in proc_group):
                fraud_score += 0.3
        
        # Over-treatment indicators
        if len(procedure_codes) > 5:
            fraud_score += 0.2
        
        return min(1.0, fraud_score)

    async def _assess_geographic_risk(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Assess geographic risk factors"""
        logger.info("🌍 Assessing geographic risk...")
        
        patient_zip = claim_data.get("patient_zip", "")
        risk_score = 0.0
        risk_factors = {}
        
        # High fraud areas
        if patient_zip in self.risk_models["geographic_risk_factors"]["high_fraud_areas"]:
            risk_factors["high_fraud_area"] = 0.4
            risk_score += 0.4
        
        # Rural vs urban risk
        if patient_zip in self.risk_models["geographic_risk_factors"]["rural_areas"]:
            risk_factors["rural_area"] = 0.1
            risk_score += 0.1
        elif patient_zip in self.risk_models["geographic_risk_factors"]["urban_areas"]:
            risk_factors["urban_area"] = 0.05
            risk_score += 0.05
        
        return {
            "risk_score": min(1.0, risk_score),
            "risk_factors": risk_factors,
            "patient_zip": patient_zip,
            "assessment_details": "Geographic risk based on patient location"
        }

    async def _assess_temporal_risk(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Assess temporal risk factors"""
        logger.info("⏰ Assessing temporal risk...")
        
        risk_score = 0.0
        risk_factors = {}
        
        # Weekend claims
        try:
            service_date = datetime.fromisoformat(claim_data.get("service_date", "").replace('Z', '+00:00'))
            if service_date.weekday() >= 5:  # Weekend
                risk_factors["weekend_claim"] = 0.1
                risk_score += 0.1
        except (ValueError, AttributeError):
            pass
        
        # After hours claims (simplified)
        if claim_data.get("emergency", False):
            risk_factors["emergency_claim"] = 0.15
            risk_score += 0.15
        
        return {
            "risk_score": min(1.0, risk_score),
            "risk_factors": risk_factors,
            "assessment_details": "Temporal risk based on timing of claim"
        }

    async def _calculate_overall_risk(self, medical_risk: Dict[str, Any], financial_risk: Dict[str, Any], 
                                    fraud_risk: Dict[str, Any], geographic_risk: Dict[str, Any], 
                                    temporal_risk: Dict[str, Any]) -> RiskScore:
        """Calculate overall risk score"""
        # Weight different risk components
        weights = {
            "medical": 0.3,
            "financial": 0.25,
            "fraud": 0.3,
            "geographic": 0.1,
            "temporal": 0.05
        }
        
        overall_score = (
            medical_risk["risk_score"] * weights["medical"] +
            financial_risk["risk_score"] * weights["financial"] +
            fraud_risk["risk_score"] * weights["fraud"] +
            geographic_risk["risk_score"] * weights["geographic"] +
            temporal_risk["risk_score"] * weights["temporal"]
        )
        
        # Calculate confidence based on data availability
        confidence = 0.8  # Simplified confidence calculation
        
        return RiskScore(
            overall_score=min(1.0, overall_score),
            medical_risk=medical_risk["risk_score"],
            financial_risk=financial_risk["risk_score"],
            fraud_risk=fraud_risk["risk_score"],
            geographic_risk=geographic_risk["risk_score"],
            temporal_risk=temporal_risk["risk_score"],
            confidence=confidence
        )

    async def _generate_risk_recommendations(self, overall_risk: RiskScore, medical_risk: Dict[str, Any], 
                                           financial_risk: Dict[str, Any], fraud_risk: Dict[str, Any]) -> List[str]:
        """Generate risk-based recommendations"""
        recommendations = []
        
        # High overall risk
        if overall_risk.overall_score > 0.8:
            recommendations.append("HIGH RISK: Manual review required")
        elif overall_risk.overall_score > 0.6:
            recommendations.append("MEDIUM RISK: Consider additional verification")
        
        # High fraud risk
        if fraud_risk["risk_score"] > 0.7:
            recommendations.append("FRAUD RISK: Investigate for potential fraud")
        
        # High medical risk
        if medical_risk["risk_score"] > 0.7:
            recommendations.append("MEDICAL RISK: Clinical review recommended")
        
        # High financial risk
        if financial_risk["risk_score"] > 0.7:
            recommendations.append("FINANCIAL RISK: Cost review recommended")
        
        # Specific fraud indicators
        if "fraud_indicators" in fraud_risk:
            for indicator in fraud_risk["fraud_indicators"]:
                if indicator["severity"] == "high":
                    recommendations.append(f"FRAUD ALERT: {indicator['description']}")
        
        return recommendations

    def _determine_risk_level(self, risk_score: float) -> str:
        """Determine risk level based on score"""
        if risk_score >= 0.8:
            return "HIGH"
        elif risk_score >= 0.5:
            return "MEDIUM"
        else:
            return "LOW"
