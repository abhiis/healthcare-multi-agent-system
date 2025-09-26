"""
Medical Analysis Agent
Handles medical code validation, treatment appropriateness, and clinical decision support
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import json
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class MedicalCode:
    """Medical code data structure"""
    code: str
    description: str
    category: str
    is_valid: bool
    confidence: float

@dataclass
class ClinicalAnalysis:
    """Clinical analysis result"""
    diagnosis_appropriateness: float
    procedure_appropriateness: float
    treatment_consistency: float
    clinical_risk_score: float
    recommendations: List[str]

class MedicalAnalysisAgent:
    """Medical analysis agent for healthcare claims"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = config.get("model", "gpt-4")
        self.temperature = config.get("temperature", 0.2)
        self.max_tokens = config.get("max_tokens", 1500)
        self.medical_knowledge_base = config.get("medical_knowledge_base", "./data/medical_codes/")
        
        # Medical code databases (simplified)
        self.icd10_codes = self._load_icd10_codes()
        self.cpt_codes = self._load_cpt_codes()
        self.hcpcs_codes = self._load_hcpcs_codes()
        
        # Clinical decision rules
        self.clinical_rules = self._load_clinical_rules()
        
        logger.info("Initialized MedicalAnalysisAgent")

    def _load_icd10_codes(self) -> Dict[str, Dict[str, Any]]:
        """Load ICD-10 diagnosis codes"""
        # Simplified ICD-10 codes database
        return {
            "I10": {"description": "Essential hypertension", "category": "Circulatory", "severity": "moderate"},
            "E11.9": {"description": "Type 2 diabetes mellitus without complications", "category": "Endocrine", "severity": "moderate"},
            "M79.3": {"description": "Panniculitis, unspecified", "category": "Musculoskeletal", "severity": "mild"},
            "K21.9": {"description": "Gastro-esophageal reflux disease without esophagitis", "category": "Digestive", "severity": "mild"},
            "F32.9": {"description": "Major depressive disorder, single episode, unspecified", "category": "Mental", "severity": "moderate"},
            "G43.909": {"description": "Migraine, unspecified, not intractable, without status migrainosus", "category": "Nervous", "severity": "moderate"},
            "J44.1": {"description": "Chronic obstructive pulmonary disease with acute exacerbation", "category": "Respiratory", "severity": "severe"},
            "N18.6": {"description": "End stage renal disease", "category": "Genitourinary", "severity": "severe"}
        }

    def _load_cpt_codes(self) -> Dict[str, Dict[str, Any]]:
        """Load CPT procedure codes"""
        # Simplified CPT codes database
        return {
            "99213": {"description": "Office or other outpatient visit for the evaluation and management", "category": "E&M", "complexity": "low"},
            "99214": {"description": "Office or other outpatient visit for the evaluation and management", "category": "E&M", "complexity": "moderate"},
            "99215": {"description": "Office or other outpatient visit for the evaluation and management", "category": "E&M", "complexity": "high"},
            "36415": {"description": "Collection of venous blood by venipuncture", "category": "Laboratory", "complexity": "low"},
            "80053": {"description": "Comprehensive metabolic panel", "category": "Laboratory", "complexity": "moderate"},
            "93000": {"description": "Electrocardiogram, routine ECG with at least 12 leads", "category": "Cardiology", "complexity": "low"},
            "71020": {"description": "Radiologic examination, chest, 2 views, frontal and lateral", "category": "Radiology", "complexity": "moderate"},
            "76700": {"description": "Abdominal ultrasound, complete", "category": "Radiology", "complexity": "moderate"}
        }

    def _load_hcpcs_codes(self) -> Dict[str, Dict[str, Any]]:
        """Load HCPCS codes"""
        # Simplified HCPCS codes database
        return {
            "A4253": {"description": "Blood glucose test strips", "category": "Supplies", "type": "DME"},
            "J1815": {"description": "Injection, insulin, per 5 units", "category": "Drugs", "type": "Injectable"},
            "E0607": {"description": "Home blood glucose monitor", "category": "Equipment", "type": "DME"}
        }

    def _load_clinical_rules(self) -> Dict[str, Any]:
        """Load clinical decision rules"""
        return {
            "diagnosis_procedure_consistency": {
                "I10": ["99213", "99214", "99215", "93000"],  # Hypertension
                "E11.9": ["99213", "99214", "99215", "80053", "A4253"],  # Diabetes
                "M79.3": ["99213", "99214", "71020"],  # Panniculitis
                "K21.9": ["99213", "99214", "76700"],  # GERD
                "F32.9": ["99213", "99214", "99215"],  # Depression
                "G43.909": ["99213", "99214", "71020"],  # Migraine
                "J44.1": ["99213", "99214", "99215", "71020"],  # COPD
                "N18.6": ["99213", "99214", "99215", "80053", "36415"]  # ESRD
            },
            "severity_treatment_mapping": {
                "mild": ["99213", "36415"],
                "moderate": ["99214", "80053", "93000"],
                "severe": ["99215", "80053", "93000", "71020"]
            },
            "emergency_procedures": ["99215", "93000", "71020", "76700"],
            "high_cost_procedures": ["99215", "71020", "76700", "80053"]
        }

    async def analyze_medical_codes(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze medical codes in healthcare claim"""
        logger.info(f"🏥 Analyzing medical codes for claim: {claim_data.get('claim_id', 'Unknown')}")
        
        try:
            # Step 1: Validate diagnosis codes
            diagnosis_analysis = await self._analyze_diagnosis_codes(claim_data.get("diagnosis_codes", []))
            
            # Step 2: Validate procedure codes
            procedure_analysis = await self._analyze_procedure_codes(claim_data.get("procedure_codes", []))
            
            # Step 3: Clinical consistency analysis
            clinical_analysis = await self._analyze_clinical_consistency(
                diagnosis_analysis, procedure_analysis, claim_data
            )
            
            # Step 4: Treatment appropriateness assessment
            appropriateness_score = await self._assess_treatment_appropriateness(
                diagnosis_analysis, procedure_analysis, claim_data
            )
            
            # Step 5: Clinical risk assessment
            clinical_risk = await self._assess_clinical_risk(
                diagnosis_analysis, procedure_analysis, claim_data
            )
            
            logger.info(f"✅ Medical analysis completed (Appropriateness: {appropriateness_score:.2f})")
            
            return {
                "analysis_timestamp": datetime.now().isoformat(),
                "diagnosis_analysis": diagnosis_analysis,
                "procedure_analysis": procedure_analysis,
                "clinical_analysis": clinical_analysis,
                "appropriateness_score": appropriateness_score,
                "clinical_risk_score": clinical_risk,
                "overall_medical_validity": appropriateness_score > 0.7
            }
            
        except Exception as e:
            logger.error(f"❌ Medical analysis failed: {e}")
            return {
                "analysis_timestamp": datetime.now().isoformat(),
                "error": str(e),
                "overall_medical_validity": False
            }

    async def _analyze_diagnosis_codes(self, diagnosis_codes: List[str]) -> Dict[str, Any]:
        """Analyze ICD-10 diagnosis codes"""
        logger.info("🔍 Analyzing diagnosis codes...")
        
        analyzed_codes = []
        total_confidence = 0.0
        
        for code in diagnosis_codes:
            code_analysis = await self._analyze_single_diagnosis_code(code)
            analyzed_codes.append(code_analysis)
            total_confidence += code_analysis.confidence
        
        avg_confidence = total_confidence / len(analyzed_codes) if analyzed_codes else 0.0
        
        # Assess diagnosis complexity
        complexity_score = await self._assess_diagnosis_complexity(analyzed_codes)
        
        # Check for conflicting diagnoses
        conflicts = await self._check_diagnosis_conflicts(analyzed_codes)
        
        return {
            "codes": [code.__dict__ for code in analyzed_codes],
            "average_confidence": avg_confidence,
            "complexity_score": complexity_score,
            "conflicts": conflicts,
            "total_diagnoses": len(diagnosis_codes),
            "valid_diagnoses": sum(1 for code in analyzed_codes if code.is_valid)
        }

    async def _analyze_single_diagnosis_code(self, code: str) -> MedicalCode:
        """Analyze a single diagnosis code"""
        # Check if code exists in our database
        if code in self.icd10_codes:
            code_info = self.icd10_codes[code]
            return MedicalCode(
                code=code,
                description=code_info["description"],
                category=code_info["category"],
                is_valid=True,
                confidence=0.9
            )
        else:
            # Code not in database - check format and make educated guess
            confidence = 0.3 if self._validate_icd10_format(code) else 0.1
            return MedicalCode(
                code=code,
                description="Unknown diagnosis",
                category="Unknown",
                is_valid=confidence > 0.2,
                confidence=confidence
            )

    def _validate_icd10_format(self, code: str) -> bool:
        """Validate ICD-10 code format"""
        # ICD-10 format: Letter followed by 2-3 digits, optionally followed by decimal and 1-4 digits
        pattern = r"^[A-Z]\d{2}(\.\d{1,4})?$"
        return bool(re.match(pattern, code))

    async def _analyze_procedure_codes(self, procedure_codes: List[str]) -> Dict[str, Any]:
        """Analyze CPT procedure codes"""
        logger.info("🔍 Analyzing procedure codes...")
        
        analyzed_codes = []
        total_confidence = 0.0
        
        for code in procedure_codes:
            code_analysis = await self._analyze_single_procedure_code(code)
            analyzed_codes.append(code_analysis)
            total_confidence += code_analysis.confidence
        
        avg_confidence = total_confidence / len(procedure_codes) if procedure_codes else 0.0
        
        # Assess procedure complexity
        complexity_score = await self._assess_procedure_complexity(analyzed_codes)
        
        # Calculate total procedure cost estimate
        cost_estimate = await self._estimate_procedure_costs(analyzed_codes)
        
        return {
            "codes": [code.__dict__ for code in analyzed_codes],
            "average_confidence": avg_confidence,
            "complexity_score": complexity_score,
            "cost_estimate": cost_estimate,
            "total_procedures": len(procedure_codes),
            "valid_procedures": sum(1 for code in analyzed_codes if code.is_valid)
        }

    async def _analyze_single_procedure_code(self, code: str) -> MedicalCode:
        """Analyze a single procedure code"""
        # Check CPT codes first
        if code in self.cpt_codes:
            code_info = self.cpt_codes[code]
            return MedicalCode(
                code=code,
                description=code_info["description"],
                category=code_info["category"],
                is_valid=True,
                confidence=0.9
            )
        # Check HCPCS codes
        elif code in self.hcpcs_codes:
            code_info = self.hcpcs_codes[code]
            return MedicalCode(
                code=code,
                description=code_info["description"],
                category=code_info["category"],
                is_valid=True,
                confidence=0.9
            )
        else:
            # Code not in database - check format
            confidence = 0.4 if self._validate_cpt_format(code) else 0.1
            return MedicalCode(
                code=code,
                description="Unknown procedure",
                category="Unknown",
                is_valid=confidence > 0.2,
                confidence=confidence
            )

    def _validate_cpt_format(self, code: str) -> bool:
        """Validate CPT code format"""
        # CPT format: 5 digits
        pattern = r"^\d{5}$"
        return bool(re.match(pattern, code))

    async def _assess_diagnosis_complexity(self, diagnosis_codes: List[MedicalCode]) -> float:
        """Assess complexity of diagnosis codes"""
        if not diagnosis_codes:
            return 0.0
        
        complexity_factors = []
        
        for code in diagnosis_codes:
            if code.code in self.icd10_codes:
                severity = self.icd10_codes[code.code].get("severity", "mild")
                if severity == "severe":
                    complexity_factors.append(1.0)
                elif severity == "moderate":
                    complexity_factors.append(0.6)
                else:
                    complexity_factors.append(0.3)
            else:
                complexity_factors.append(0.5)  # Unknown severity
        
        # Multiple diagnoses increase complexity
        if len(diagnosis_codes) > 1:
            complexity_factors.append(0.2 * (len(diagnosis_codes) - 1))
        
        return min(1.0, sum(complexity_factors))

    async def _assess_procedure_complexity(self, procedure_codes: List[MedicalCode]) -> float:
        """Assess complexity of procedure codes"""
        if not procedure_codes:
            return 0.0
        
        complexity_factors = []
        
        for code in procedure_codes:
            if code.code in self.cpt_codes:
                complexity = self.cpt_codes[code.code].get("complexity", "low")
                if complexity == "high":
                    complexity_factors.append(1.0)
                elif complexity == "moderate":
                    complexity_factors.append(0.6)
                else:
                    complexity_factors.append(0.3)
            else:
                complexity_factors.append(0.5)  # Unknown complexity
        
        # Multiple procedures increase complexity
        if len(procedure_codes) > 1:
            complexity_factors.append(0.1 * (len(procedure_codes) - 1))
        
        return min(1.0, sum(complexity_factors))

    async def _estimate_procedure_costs(self, procedure_codes: List[MedicalCode]) -> Dict[str, float]:
        """Estimate costs for procedures"""
        # Simplified cost estimation
        cost_mapping = {
            "99213": 150.0,   # Low complexity E&M
            "99214": 250.0,   # Moderate complexity E&M
            "99215": 400.0,   # High complexity E&M
            "36415": 25.0,    # Blood draw
            "80053": 75.0,    # Metabolic panel
            "93000": 50.0,    # EKG
            "71020": 200.0,   # Chest X-ray
            "76700": 300.0    # Abdominal ultrasound
        }
        
        total_estimated_cost = 0.0
        procedure_costs = {}
        
        for code in procedure_codes:
            estimated_cost = cost_mapping.get(code.code, 100.0)  # Default cost
            procedure_costs[code.code] = estimated_cost
            total_estimated_cost += estimated_cost
        
        return {
            "total_estimated_cost": total_estimated_cost,
            "procedure_costs": procedure_costs,
            "average_cost_per_procedure": total_estimated_cost / len(procedure_codes) if procedure_codes else 0.0
        }

    async def _check_diagnosis_conflicts(self, diagnosis_codes: List[MedicalCode]) -> List[str]:
        """Check for conflicting diagnoses"""
        conflicts = []
        
        # Check for mutually exclusive diagnoses
        mutually_exclusive = [
            (["I10"], ["I11", "I12", "I13"]),  # Essential vs secondary hypertension
            (["E11.9"], ["E10.9"]),  # Type 2 vs Type 1 diabetes
        ]
        
        for group1, group2 in mutually_exclusive:
            codes1 = [code.code for code in diagnosis_codes if code.code in group1]
            codes2 = [code.code for code in diagnosis_codes if code.code in group2]
            
            if codes1 and codes2:
                conflicts.append(f"Conflicting diagnoses: {codes1} and {codes2}")
        
        return conflicts

    async def _analyze_clinical_consistency(self, diagnosis_analysis: Dict[str, Any], 
                                          procedure_analysis: Dict[str, Any], 
                                          claim_data: Dict[str, Any]) -> ClinicalAnalysis:
        """Analyze clinical consistency between diagnoses and procedures"""
        logger.info("🔍 Analyzing clinical consistency...")
        
        # Get diagnosis codes
        diagnosis_codes = [code["code"] for code in diagnosis_analysis["codes"]]
        procedure_codes = [code["code"] for code in procedure_analysis["codes"]]
        
        # Check diagnosis-procedure consistency
        consistency_score = 0.0
        total_checks = 0
        
        for diag_code in diagnosis_codes:
            if diag_code in self.clinical_rules["diagnosis_procedure_consistency"]:
                expected_procedures = self.clinical_rules["diagnosis_procedure_consistency"][diag_code]
                matching_procedures = [proc for proc in procedure_codes if proc in expected_procedures]
                
                if matching_procedures:
                    consistency_score += len(matching_procedures) / len(expected_procedures)
                total_checks += 1
        
        diagnosis_appropriateness = consistency_score / total_checks if total_checks > 0 else 0.0
        
        # Check procedure appropriateness
        procedure_appropriateness = 0.0
        for proc_code in procedure_codes:
            # Check if procedure is appropriate for any diagnosis
            is_appropriate = False
            for diag_code in diagnosis_codes:
                if diag_code in self.clinical_rules["diagnosis_procedure_consistency"]:
                    if proc_code in self.clinical_rules["diagnosis_procedure_consistency"][diag_code]:
                        is_appropriate = True
                        break
            
            if is_appropriate:
                procedure_appropriateness += 1.0
        
        procedure_appropriateness = procedure_appropriateness / len(procedure_codes) if procedure_codes else 0.0
        
        # Check treatment consistency
        treatment_consistency = (diagnosis_appropriateness + procedure_appropriateness) / 2
        
        # Calculate clinical risk score
        clinical_risk_score = await self._calculate_clinical_risk_score(
            diagnosis_analysis, procedure_analysis, claim_data
        )
        
        # Generate recommendations
        recommendations = await self._generate_clinical_recommendations(
            diagnosis_analysis, procedure_analysis, claim_data
        )
        
        return ClinicalAnalysis(
            diagnosis_appropriateness=diagnosis_appropriateness,
            procedure_appropriateness=procedure_appropriateness,
            treatment_consistency=treatment_consistency,
            clinical_risk_score=clinical_risk_score,
            recommendations=recommendations
        )

    async def _calculate_clinical_risk_score(self, diagnosis_analysis: Dict[str, Any], 
                                           procedure_analysis: Dict[str, Any], 
                                           claim_data: Dict[str, Any]) -> float:
        """Calculate clinical risk score"""
        risk_factors = []
        
        # Diagnosis complexity risk
        if diagnosis_analysis["complexity_score"] > 0.7:
            risk_factors.append(0.3)
        
        # Procedure complexity risk
        if procedure_analysis["complexity_score"] > 0.7:
            risk_factors.append(0.2)
        
        # Emergency claim risk
        if claim_data.get("emergency", False):
            risk_factors.append(0.2)
        
        # High amount risk
        if claim_data.get("total_amount", 0) > 5000:
            risk_factors.append(0.1)
        
        # Multiple diagnoses risk
        if diagnosis_analysis["total_diagnoses"] > 3:
            risk_factors.append(0.1)
        
        # Multiple procedures risk
        if procedure_analysis["total_procedures"] > 2:
            risk_factors.append(0.1)
        
        return min(1.0, sum(risk_factors))

    async def _generate_clinical_recommendations(self, diagnosis_analysis: Dict[str, Any], 
                                               procedure_analysis: Dict[str, Any], 
                                               claim_data: Dict[str, Any]) -> List[str]:
        """Generate clinical recommendations"""
        recommendations = []
        
        # Low confidence codes
        low_confidence_diagnoses = [code for code in diagnosis_analysis["codes"] if code["confidence"] < 0.5]
        if low_confidence_diagnoses:
            recommendations.append("Review diagnosis codes with low confidence scores")
        
        low_confidence_procedures = [code for code in procedure_analysis["codes"] if code["confidence"] < 0.5]
        if low_confidence_procedures:
            recommendations.append("Review procedure codes with low confidence scores")
        
        # High complexity
        if diagnosis_analysis["complexity_score"] > 0.8:
            recommendations.append("Consider specialist review for complex diagnoses")
        
        if procedure_analysis["complexity_score"] > 0.8:
            recommendations.append("Consider specialist review for complex procedures")
        
        # Cost concerns
        estimated_cost = procedure_analysis["cost_estimate"]["total_estimated_cost"]
        claim_amount = claim_data.get("total_amount", 0)
        
        if estimated_cost > 0 and claim_amount > estimated_cost * 1.5:
            recommendations.append("Claim amount significantly exceeds estimated procedure costs")
        
        # Emergency procedures
        if claim_data.get("emergency", False):
            emergency_procedures = [proc for proc in procedure_analysis["codes"] 
                                  if proc["code"] in self.clinical_rules["emergency_procedures"]]
            if not emergency_procedures:
                recommendations.append("Emergency claim lacks typical emergency procedures")
        
        return recommendations

    async def _assess_treatment_appropriateness(self, diagnosis_analysis: Dict[str, Any], 
                                              procedure_analysis: Dict[str, Any], 
                                              claim_data: Dict[str, Any]) -> float:
        """Assess overall treatment appropriateness"""
        clinical_analysis = await self._analyze_clinical_consistency(
            diagnosis_analysis, procedure_analysis, claim_data
        )
        
        # Weight different factors
        appropriateness_score = (
            clinical_analysis.diagnosis_appropriateness * 0.4 +
            clinical_analysis.procedure_appropriateness * 0.4 +
            clinical_analysis.treatment_consistency * 0.2
        )
        
        # Adjust for confidence scores
        avg_diagnosis_confidence = diagnosis_analysis["average_confidence"]
        avg_procedure_confidence = procedure_analysis["average_confidence"]
        
        confidence_adjustment = (avg_diagnosis_confidence + avg_procedure_confidence) / 2
        appropriateness_score *= confidence_adjustment
        
        return min(1.0, appropriateness_score)

    async def _assess_clinical_risk(self, diagnosis_analysis: Dict[str, Any], 
                                  procedure_analysis: Dict[str, Any], 
                                  claim_data: Dict[str, Any]) -> float:
        """Assess clinical risk for the claim"""
        clinical_analysis = await self._analyze_clinical_consistency(
            diagnosis_analysis, procedure_analysis, claim_data
        )
        
        return clinical_analysis.clinical_risk_score
