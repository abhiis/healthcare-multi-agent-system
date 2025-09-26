"""
Decision Making Agent
Handles claims approval/rejection decisions, coverage determination, and policy recommendations
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from enum import Enum
import json

logger = logging.getLogger(__name__)

class DecisionType(Enum):
    """Decision types"""
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    PENDING = "PENDING"
    PARTIAL_APPROVE = "PARTIAL_APPROVE"

class DecisionReason(Enum):
    """Decision reasons"""
    MEDICAL_APPROPRIATE = "MEDICAL_APPROPRIATE"
    MEDICAL_INAPPROPRIATE = "MEDICAL_INAPPROPRIATE"
    COST_REASONABLE = "COST_REASONABLE"
    COST_EXCESSIVE = "COST_EXCESSIVE"
    FRAUD_SUSPECTED = "FRAUD_SUSPECTED"
    COVERAGE_ELIGIBLE = "COVERAGE_ELIGIBLE"
    COVERAGE_EXCLUDED = "COVERAGE_EXCLUDED"
    PRIOR_AUTH_REQUIRED = "PRIOR_AUTH_REQUIRED"
    MEDICAL_NECESSITY = "MEDICAL_NECESSITY"
    EXPERIMENTAL_TREATMENT = "EXPERIMENTAL_TREATMENT"

@dataclass
class Decision:
    """Decision data structure"""
    decision_type: DecisionType
    confidence: float
    reasons: List[DecisionReason]
    explanation: str
    coverage_amount: float
    patient_responsibility: float
    requires_human_review: bool
    policy_recommendations: List[str]

class DecisionMakingAgent:
    """Decision making agent for healthcare claims"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = config.get("model", "gpt-4")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 1000)
        self.confidence_threshold = config.get("confidence_threshold", 0.8)
        
        # Decision rules and policies
        self.decision_rules = self._load_decision_rules()
        self.coverage_policies = self._load_coverage_policies()
        self.cost_guidelines = self._load_cost_guidelines()
        
        logger.info("Initialized DecisionMakingAgent")

    def _load_decision_rules(self) -> Dict[str, Any]:
        """Load decision rules"""
        return {
            "approval_criteria": {
                "medical_appropriateness_threshold": 0.7,
                "risk_score_threshold": 0.6,
                "fraud_risk_threshold": 0.3,
                "cost_reasonableness_threshold": 0.8
            },
            "rejection_criteria": {
                "medical_appropriateness_threshold": 0.3,
                "risk_score_threshold": 0.8,
                "fraud_risk_threshold": 0.7,
                "cost_reasonableness_threshold": 0.2
            },
            "human_review_criteria": {
                "confidence_threshold": 0.8,
                "high_amount_threshold": 10000,
                "complex_case_threshold": 0.6
            }
        }

    def _load_coverage_policies(self) -> Dict[str, Any]:
        """Load coverage policies"""
        return {
            "standard_coverage": {
                "preventive_care": 1.0,  # 100% coverage
                "primary_care": 0.8,     # 80% coverage
                "specialist_care": 0.7,  # 70% coverage
                "emergency_care": 0.9,   # 90% coverage
                "prescription_drugs": 0.6 # 60% coverage
            },
            "excluded_services": [
                "cosmetic_surgery",
                "experimental_treatment",
                "alternative_medicine",
                "dental_cosmetic",
                "vision_cosmetic"
            ],
            "prior_authorization_required": [
                "surgery",
                "mri",
                "ct_scan",
                "specialist_referral",
                "high_cost_drugs"
            ]
        }

    def _load_cost_guidelines(self) -> Dict[str, Any]:
        """Load cost guidelines"""
        return {
            "reasonable_cost_ranges": {
                "99213": (100, 200),    # Low complexity E&M
                "99214": (200, 350),    # Moderate complexity E&M
                "99215": (350, 500),    # High complexity E&M
                "36415": (20, 40),      # Blood draw
                "80053": (50, 100),     # Metabolic panel
                "93000": (30, 60),      # EKG
                "71020": (150, 300),    # Chest X-ray
                "76700": (200, 400)     # Abdominal ultrasound
            },
            "cost_multipliers": {
                "emergency": 1.5,
                "weekend": 1.2,
                "after_hours": 1.3,
                "rural_area": 1.1
            }
        }

    async def make_decision(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any], 
                          risk_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Make decision on healthcare claim"""
        logger.info(f"🤔 Making decision for claim: {claim_data.get('claim_id', 'Unknown')}")
        
        try:
            # Step 1: Analyze medical appropriateness
            medical_decision = await self._analyze_medical_appropriateness(claim_data, medical_analysis)
            
            # Step 2: Analyze cost reasonableness
            cost_decision = await self._analyze_cost_reasonableness(claim_data, medical_analysis)
            
            # Step 3: Analyze coverage eligibility
            coverage_decision = await self._analyze_coverage_eligibility(claim_data, medical_analysis)
            
            # Step 4: Analyze risk factors
            risk_decision = await self._analyze_risk_factors(claim_data, risk_assessment)
            
            # Step 5: Make final decision
            final_decision = await self._make_final_decision(
                claim_data, medical_decision, cost_decision, coverage_decision, risk_decision
            )
            
            # Step 6: Calculate coverage amounts
            coverage_amounts = await self._calculate_coverage_amounts(claim_data, final_decision)
            
            # Step 7: Generate policy recommendations
            policy_recommendations = await self._generate_policy_recommendations(
                claim_data, final_decision, coverage_amounts
            )
            
            logger.info(f"✅ Decision made: {final_decision.decision_type.value} (Confidence: {final_decision.confidence:.2f})")
            
            return {
                "decision_timestamp": datetime.now().isoformat(),
                "decision": final_decision.decision_type.value,
                "confidence": final_decision.confidence,
                "reasons": [reason.value for reason in final_decision.reasons],
                "explanation": final_decision.explanation,
                "coverage_amount": coverage_amounts["coverage_amount"],
                "patient_responsibility": coverage_amounts["patient_responsibility"],
                "requires_human_review": final_decision.requires_human_review,
                "policy_recommendations": policy_recommendations,
                "decision_components": {
                    "medical_decision": medical_decision,
                    "cost_decision": cost_decision,
                    "coverage_decision": coverage_decision,
                    "risk_decision": risk_decision
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Decision making failed: {e}")
            return {
                "decision_timestamp": datetime.now().isoformat(),
                "decision": "PENDING",
                "confidence": 0.0,
                "reasons": ["DECISION_ERROR"],
                "explanation": f"Decision making failed: {str(e)}",
                "coverage_amount": 0.0,
                "patient_responsibility": claim_data.get("total_amount", 0),
                "requires_human_review": True,
                "policy_recommendations": ["Manual review required due to system error"]
            }

    async def _analyze_medical_appropriateness(self, claim_data: Dict[str, Any], 
                                             medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze medical appropriateness"""
        logger.info("🏥 Analyzing medical appropriateness...")
        
        appropriateness_score = medical_analysis.get("appropriateness_score", 0.0)
        clinical_risk_score = medical_analysis.get("clinical_risk_score", 0.0)
        
        # Determine medical decision
        if appropriateness_score >= self.decision_rules["approval_criteria"]["medical_appropriateness_threshold"]:
            if clinical_risk_score <= 0.3:
                decision = "APPROVE"
                reason = DecisionReason.MEDICAL_APPROPRIATE
                confidence = appropriateness_score
            else:
                decision = "PENDING"
                reason = DecisionReason.MEDICAL_NECESSITY
                confidence = appropriateness_score * 0.8
        else:
            decision = "REJECT"
            reason = DecisionReason.MEDICAL_INAPPROPRIATE
            confidence = 1.0 - appropriateness_score
        
        return {
            "decision": decision,
            "reason": reason.value,
            "confidence": confidence,
            "appropriateness_score": appropriateness_score,
            "clinical_risk_score": clinical_risk_score,
            "explanation": f"Medical appropriateness: {appropriateness_score:.2f}, Clinical risk: {clinical_risk_score:.2f}"
        }

    async def _analyze_cost_reasonableness(self, claim_data: Dict[str, Any], 
                                         medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze cost reasonableness"""
        logger.info("💰 Analyzing cost reasonableness...")
        
        claim_amount = claim_data.get("total_amount", 0)
        procedure_codes = claim_data.get("procedure_codes", [])
        
        # Calculate expected cost
        expected_cost = 0.0
        for code in procedure_codes:
            if code in self.cost_guidelines["reasonable_cost_ranges"]:
                cost_range = self.cost_guidelines["reasonable_cost_ranges"][code]
                expected_cost += (cost_range[0] + cost_range[1]) / 2
        
        # Apply cost multipliers
        if claim_data.get("emergency", False):
            expected_cost *= self.cost_guidelines["cost_multipliers"]["emergency"]
        
        # Calculate cost reasonableness
        if expected_cost > 0:
            cost_ratio = claim_amount / expected_cost
            if cost_ratio <= 1.2:  # Within 20% of expected
                decision = "APPROVE"
                reason = DecisionReason.COST_REASONABLE
                confidence = 0.9
            elif cost_ratio <= 2.0:  # Within 100% of expected
                decision = "PENDING"
                reason = DecisionReason.COST_EXCESSIVE
                confidence = 0.6
            else:  # More than 100% over expected
                decision = "REJECT"
                reason = DecisionReason.COST_EXCESSIVE
                confidence = 0.8
        else:
            decision = "PENDING"
            reason = DecisionReason.COST_EXCESSIVE
            confidence = 0.5
        
        return {
            "decision": decision,
            "reason": reason.value,
            "confidence": confidence,
            "claim_amount": claim_amount,
            "expected_cost": expected_cost,
            "cost_ratio": cost_ratio if expected_cost > 0 else 0,
            "explanation": f"Claim amount: ${claim_amount:.2f}, Expected: ${expected_cost:.2f}, Ratio: {cost_ratio:.2f}" if expected_cost > 0 else "Unable to determine expected cost"
        }

    async def _analyze_coverage_eligibility(self, claim_data: Dict[str, Any], 
                                          medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze coverage eligibility"""
        logger.info("📋 Analyzing coverage eligibility...")
        
        diagnosis_codes = claim_data.get("diagnosis_codes", [])
        procedure_codes = claim_data.get("procedure_codes", [])
        insurance_type = claim_data.get("insurance_type", "").upper()
        
        # Check for excluded services
        excluded_services = self.coverage_policies["excluded_services"]
        is_excluded = False
        exclusion_reason = None
        
        # Simplified exclusion check
        for code in procedure_codes:
            if code in ["99999"]:  # Placeholder for excluded procedure
                is_excluded = True
                exclusion_reason = "Experimental treatment"
                break
        
        # Check prior authorization requirements
        prior_auth_required = False
        for code in procedure_codes:
            if code in ["71020", "76700"]:  # MRI, CT scan
                prior_auth_required = True
                break
        
        # Determine coverage decision
        if is_excluded:
            decision = "REJECT"
            reason = DecisionReason.COVERAGE_EXCLUDED
            confidence = 0.9
        elif prior_auth_required and not claim_data.get("prior_authorization", False):
            decision = "PENDING"
            reason = DecisionReason.PRIOR_AUTH_REQUIRED
            confidence = 0.8
        else:
            decision = "APPROVE"
            reason = DecisionReason.COVERAGE_ELIGIBLE
            confidence = 0.8
        
        return {
            "decision": decision,
            "reason": reason.value,
            "confidence": confidence,
            "is_excluded": is_excluded,
            "exclusion_reason": exclusion_reason,
            "prior_auth_required": prior_auth_required,
            "explanation": f"Coverage eligibility: {decision}, Prior auth: {prior_auth_required}"
        }

    async def _analyze_risk_factors(self, claim_data: Dict[str, Any], 
                                  risk_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze risk factors"""
        logger.info("🚨 Analyzing risk factors...")
        
        overall_risk = risk_assessment.get("overall_risk", {}).get("overall_score", 0.0)
        fraud_risk = risk_assessment.get("fraud_risk", {}).get("risk_score", 0.0)
        
        # Determine risk decision
        if fraud_risk >= self.decision_rules["rejection_criteria"]["fraud_risk_threshold"]:
            decision = "REJECT"
            reason = DecisionReason.FRAUD_SUSPECTED
            confidence = fraud_risk
        elif overall_risk >= self.decision_rules["rejection_criteria"]["risk_score_threshold"]:
            decision = "PENDING"
            reason = DecisionReason.FRAUD_SUSPECTED
            confidence = overall_risk
        else:
            decision = "APPROVE"
            reason = DecisionReason.MEDICAL_APPROPRIATE
            confidence = 1.0 - overall_risk
        
        return {
            "decision": decision,
            "reason": reason.value,
            "confidence": confidence,
            "overall_risk": overall_risk,
            "fraud_risk": fraud_risk,
            "explanation": f"Overall risk: {overall_risk:.2f}, Fraud risk: {fraud_risk:.2f}"
        }

    async def _make_final_decision(self, claim_data: Dict[str, Any], medical_decision: Dict[str, Any], 
                                 cost_decision: Dict[str, Any], coverage_decision: Dict[str, Any], 
                                 risk_decision: Dict[str, Any]) -> Decision:
        """Make final decision based on all components"""
        logger.info("🎯 Making final decision...")
        
        # Collect all decisions
        decisions = {
            "medical": medical_decision["decision"],
            "cost": cost_decision["decision"],
            "coverage": coverage_decision["decision"],
            "risk": risk_decision["decision"]
        }
        
        # Collect all reasons
        reasons = []
        if medical_decision["reason"]:
            reasons.append(DecisionReason(medical_decision["reason"]))
        if cost_decision["reason"]:
            reasons.append(DecisionReason(cost_decision["reason"]))
        if coverage_decision["reason"]:
            reasons.append(DecisionReason(coverage_decision["reason"]))
        if risk_decision["reason"]:
            reasons.append(DecisionReason(risk_decision["reason"]))
        
        # Decision logic
        if "REJECT" in decisions.values():
            decision_type = DecisionType.REJECT
            confidence = min(medical_decision["confidence"], cost_decision["confidence"], 
                           coverage_decision["confidence"], risk_decision["confidence"])
        elif "PENDING" in decisions.values():
            decision_type = DecisionType.PENDING
            confidence = np.mean([medical_decision["confidence"], cost_decision["confidence"], 
                                coverage_decision["confidence"], risk_decision["confidence"]])
        else:
            decision_type = DecisionType.APPROVE
            confidence = np.mean([medical_decision["confidence"], cost_decision["confidence"], 
                                coverage_decision["confidence"], risk_decision["confidence"]])
        
        # Check if human review is required
        requires_human_review = (
            confidence < self.confidence_threshold or
            claim_data.get("total_amount", 0) > self.decision_rules["human_review_criteria"]["high_amount_threshold"] or
            decision_type == DecisionType.PENDING
        )
        
        # Generate explanation
        explanation = self._generate_decision_explanation(decisions, reasons, confidence)
        
        return Decision(
            decision_type=decision_type,
            confidence=confidence,
            reasons=reasons,
            explanation=explanation,
            coverage_amount=0.0,  # Will be calculated separately
            patient_responsibility=0.0,  # Will be calculated separately
            requires_human_review=requires_human_review,
            policy_recommendations=[]  # Will be generated separately
        )

    def _generate_decision_explanation(self, decisions: Dict[str, str], reasons: List[DecisionReason], 
                                     confidence: float) -> str:
        """Generate human-readable decision explanation"""
        explanation_parts = []
        
        # Overall decision
        if "REJECT" in decisions.values():
            explanation_parts.append("Claim rejected due to:")
        elif "PENDING" in decisions.values():
            explanation_parts.append("Claim requires additional review due to:")
        else:
            explanation_parts.append("Claim approved based on:")
        
        # Specific reasons
        reason_explanations = {
            DecisionReason.MEDICAL_APPROPRIATE: "medical appropriateness",
            DecisionReason.MEDICAL_INAPPROPRIATE: "medical inappropriateness",
            DecisionReason.COST_REASONABLE: "reasonable costs",
            DecisionReason.COST_EXCESSIVE: "excessive costs",
            DecisionReason.FRAUD_SUSPECTED: "fraud concerns",
            DecisionReason.COVERAGE_ELIGIBLE: "coverage eligibility",
            DecisionReason.COVERAGE_EXCLUDED: "coverage exclusions",
            DecisionReason.PRIOR_AUTH_REQUIRED: "prior authorization requirements",
            DecisionReason.MEDICAL_NECESSITY: "medical necessity review",
            DecisionReason.EXPERIMENTAL_TREATMENT: "experimental treatment"
        }
        
        for reason in reasons:
            if reason in reason_explanations:
                explanation_parts.append(f"- {reason_explanations[reason]}")
        
        explanation_parts.append(f"Confidence: {confidence:.2f}")
        
        return " ".join(explanation_parts)

    async def _calculate_coverage_amounts(self, claim_data: Dict[str, Any], 
                                        decision: Decision) -> Dict[str, float]:
        """Calculate coverage amounts"""
        logger.info("💰 Calculating coverage amounts...")
        
        total_amount = claim_data.get("total_amount", 0)
        insurance_type = claim_data.get("insurance_type", "").upper()
        
        if decision.decision_type == DecisionType.REJECT:
            return {
                "coverage_amount": 0.0,
                "patient_responsibility": total_amount
            }
        elif decision.decision_type == DecisionType.PARTIAL_APPROVE:
            # Partial approval - reduce coverage
            coverage_percentage = 0.5
        else:
            # Full approval - use standard coverage
            coverage_percentage = self._get_coverage_percentage(insurance_type, claim_data)
        
        coverage_amount = total_amount * coverage_percentage
        patient_responsibility = total_amount - coverage_amount
        
        return {
            "coverage_amount": coverage_amount,
            "patient_responsibility": patient_responsibility
        }

    def _get_coverage_percentage(self, insurance_type: str, claim_data: Dict[str, Any]) -> float:
        """Get coverage percentage based on insurance type and claim type"""
        base_coverage = self.coverage_policies["standard_coverage"]
        
        if claim_data.get("emergency", False):
            return base_coverage["emergency_care"]
        elif any(code in claim_data.get("procedure_codes", []) for code in ["99213", "99214", "99215"]):
            return base_coverage["primary_care"]
        else:
            return base_coverage["specialist_care"]

    async def _generate_policy_recommendations(self, claim_data: Dict[str, Any], 
                                             decision: Decision, 
                                             coverage_amounts: Dict[str, float]) -> List[str]:
        """Generate policy recommendations"""
        recommendations = []
        
        # Decision-based recommendations
        if decision.decision_type == DecisionType.REJECT:
            recommendations.append("Consider appeal process for rejected claims")
        elif decision.decision_type == DecisionType.PENDING:
            recommendations.append("Implement additional verification procedures")
        
        # Coverage-based recommendations
        if coverage_amounts["patient_responsibility"] > 1000:
            recommendations.append("Consider payment plan options for high patient responsibility")
        
        # Risk-based recommendations
        if decision.requires_human_review:
            recommendations.append("Implement automated review for similar cases")
        
        # Cost-based recommendations
        if claim_data.get("total_amount", 0) > 5000:
            recommendations.append("Consider cost containment strategies")
        
        return recommendations


