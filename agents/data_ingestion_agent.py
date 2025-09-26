"""
Data Ingestion Agent
Handles healthcare claims data ingestion, validation, and preprocessing
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np
from pydantic import BaseModel, ValidationError
import json

logger = logging.getLogger(__name__)

class HealthcareClaim(BaseModel):
    """Healthcare claim data model"""
    claim_id: str
    patient_id: str
    provider_id: str
    provider_name: str
    claim_date: str
    service_date: str
    diagnosis_codes: List[str]
    procedure_codes: List[str]
    total_amount: float
    patient_responsibility: float
    insurance_type: str
    prior_authorization: bool
    emergency: bool
    patient_age: int
    patient_gender: str
    patient_zip: str

class DataIngestionAgent:
    """Data ingestion and validation agent for healthcare claims"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = config.get("model", "gpt-4")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 2000)
        self.timeout = config.get("timeout", 30)
        
        # Validation rules
        self.validation_rules = {
            "required_fields": [
                "claim_id", "patient_id", "provider_id", "claim_date", 
                "service_date", "diagnosis_codes", "procedure_codes", 
                "total_amount", "insurance_type"
            ],
            "numeric_fields": ["total_amount", "patient_responsibility", "patient_age"],
            "date_fields": ["claim_date", "service_date"],
            "code_patterns": {
                "diagnosis_codes": r"^[A-Z]\d{2}(\.\d{1,4})?$",
                "procedure_codes": r"^\d{5}$"
            }
        }
        
        logger.info("Initialized DataIngestionAgent")

    async def process_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process and validate a healthcare claim"""
        logger.info(f"📥 Processing claim: {claim_data.get('claim_id', 'Unknown')}")
        
        try:
            # Step 1: Data validation
            validation_result = await self._validate_claim_data(claim_data)
            
            if not validation_result["valid"]:
                return {
                    "valid": False,
                    "errors": validation_result["errors"],
                    "processed_data": None
                }
            
            # Step 2: Data cleaning and preprocessing
            cleaned_data = await self._clean_claim_data(claim_data)
            
            # Step 3: Data enrichment
            enriched_data = await self._enrich_claim_data(cleaned_data)
            
            # Step 4: Data quality assessment
            quality_score = await self._assess_data_quality(enriched_data)
            
            logger.info(f"✅ Claim data processed successfully (Quality: {quality_score:.2f})")
            
            return {
                "valid": True,
                "processed_data": enriched_data,
                "quality_score": quality_score,
                "validation_result": validation_result,
                "processing_timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"❌ Claim processing failed: {e}")
            return {
                "valid": False,
                "errors": [f"Processing error: {str(e)}"],
                "processed_data": None
            }

    async def _validate_claim_data(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate healthcare claim data"""
        logger.info("🔍 Validating claim data...")
        
        errors = []
        warnings = []
        
        # Check required fields
        for field in self.validation_rules["required_fields"]:
            if field not in claim_data or claim_data[field] is None:
                errors.append(f"Missing required field: {field}")
        
        # Validate numeric fields
        for field in self.validation_rules["numeric_fields"]:
            if field in claim_data:
                try:
                    float(claim_data[field])
                except (ValueError, TypeError):
                    errors.append(f"Invalid numeric value for {field}: {claim_data[field]}")
        
        # Validate date fields
        for field in self.validation_rules["date_fields"]:
            if field in claim_data:
                try:
                    datetime.fromisoformat(claim_data[field].replace('Z', '+00:00'))
                except (ValueError, AttributeError):
                    errors.append(f"Invalid date format for {field}: {claim_data[field]}")
        
        # Validate diagnosis codes
        if "diagnosis_codes" in claim_data:
            for code in claim_data["diagnosis_codes"]:
                if not self._validate_diagnosis_code(code):
                    warnings.append(f"Potentially invalid diagnosis code: {code}")
        
        # Validate procedure codes
        if "procedure_codes" in claim_data:
            for code in claim_data["procedure_codes"]:
                if not self._validate_procedure_code(code):
                    warnings.append(f"Potentially invalid procedure code: {code}")
        
        # Business logic validation
        business_errors = await self._validate_business_logic(claim_data)
        errors.extend(business_errors)
        
        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "validation_timestamp": datetime.now().isoformat()
        }

    def _validate_diagnosis_code(self, code: str) -> bool:
        """Validate ICD-10 diagnosis code format"""
        import re
        pattern = self.validation_rules["code_patterns"]["diagnosis_codes"]
        return bool(re.match(pattern, code))

    def _validate_procedure_code(self, code: str) -> bool:
        """Validate CPT procedure code format"""
        import re
        pattern = self.validation_rules["code_patterns"]["procedure_codes"]
        return bool(re.match(pattern, code))

    async def _validate_business_logic(self, claim_data: Dict[str, Any]) -> List[str]:
        """Validate business logic rules"""
        errors = []
        
        # Check claim amount reasonableness
        if "total_amount" in claim_data:
            amount = float(claim_data["total_amount"])
            if amount <= 0:
                errors.append("Claim amount must be positive")
            elif amount > 100000:  # $100k threshold
                errors.append("Claim amount exceeds reasonable threshold")
        
        # Check patient responsibility vs total amount
        if "patient_responsibility" in claim_data and "total_amount" in claim_data:
            patient_resp = float(claim_data["patient_responsibility"])
            total_amount = float(claim_data["total_amount"])
            if patient_resp > total_amount:
                errors.append("Patient responsibility cannot exceed total amount")
        
        # Check age reasonableness
        if "patient_age" in claim_data:
            age = int(claim_data["patient_age"])
            if age < 0 or age > 120:
                errors.append("Patient age must be between 0 and 120")
        
        # Check service date vs claim date
        if "service_date" in claim_data and "claim_date" in claim_data:
            try:
                service_date = datetime.fromisoformat(claim_data["service_date"].replace('Z', '+00:00'))
                claim_date = datetime.fromisoformat(claim_data["claim_date"].replace('Z', '+00:00'))
                
                if service_date > claim_date:
                    errors.append("Service date cannot be after claim date")
                
                # Check if claim is too old (more than 1 year)
                if (claim_date - service_date).days > 365:
                    errors.append("Claim is older than 1 year")
                    
            except (ValueError, AttributeError):
                pass  # Date validation already handled above
        
        return errors

    async def _clean_claim_data(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Clean and standardize claim data"""
        logger.info("🧹 Cleaning claim data...")
        
        cleaned_data = claim_data.copy()
        
        # Standardize string fields
        string_fields = ["claim_id", "patient_id", "provider_id", "provider_name", "insurance_type", "patient_gender"]
        for field in string_fields:
            if field in cleaned_data:
                cleaned_data[field] = str(cleaned_data[field]).strip().upper()
        
        # Standardize numeric fields
        numeric_fields = ["total_amount", "patient_responsibility", "patient_age"]
        for field in numeric_fields:
            if field in cleaned_data:
                try:
                    cleaned_data[field] = float(cleaned_data[field])
                except (ValueError, TypeError):
                    cleaned_data[field] = 0.0
        
        # Standardize boolean fields
        boolean_fields = ["prior_authorization", "emergency"]
        for field in boolean_fields:
            if field in cleaned_data:
                if isinstance(cleaned_data[field], str):
                    cleaned_data[field] = cleaned_data[field].lower() in ['true', '1', 'yes', 'y']
                else:
                    cleaned_data[field] = bool(cleaned_data[field])
        
        # Standardize date fields
        date_fields = ["claim_date", "service_date"]
        for field in date_fields:
            if field in cleaned_data:
                try:
                    # Convert to ISO format
                    date_obj = datetime.fromisoformat(cleaned_data[field].replace('Z', '+00:00'))
                    cleaned_data[field] = date_obj.isoformat()
                except (ValueError, AttributeError):
                    pass
        
        # Standardize code lists
        if "diagnosis_codes" in cleaned_data:
            cleaned_data["diagnosis_codes"] = [str(code).strip().upper() for code in cleaned_data["diagnosis_codes"]]
        
        if "procedure_codes" in cleaned_data:
            cleaned_data["procedure_codes"] = [str(code).strip() for code in cleaned_data["procedure_codes"]]
        
        return cleaned_data

    async def _enrich_claim_data(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Enrich claim data with additional information"""
        logger.info("📊 Enriching claim data...")
        
        enriched_data = claim_data.copy()
        
        # Add processing metadata
        enriched_data["processing_timestamp"] = datetime.now().isoformat()
        enriched_data["data_source"] = "multi_agent_system"
        enriched_data["processing_version"] = "1.0.0"
        
        # Calculate derived fields
        if "total_amount" in enriched_data and "patient_responsibility" in enriched_data:
            total_amount = float(enriched_data["total_amount"])
            patient_resp = float(enriched_data["patient_responsibility"])
            enriched_data["insurance_amount"] = total_amount - patient_resp
            enriched_data["patient_responsibility_percentage"] = (patient_resp / total_amount) * 100 if total_amount > 0 else 0
        
        # Add risk indicators
        enriched_data["risk_indicators"] = await self._calculate_risk_indicators(enriched_data)
        
        # Add geographic information
        if "patient_zip" in enriched_data:
            enriched_data["geographic_risk"] = await self._assess_geographic_risk(enriched_data["patient_zip"])
        
        # Add temporal features
        if "service_date" in enriched_data:
            service_date = datetime.fromisoformat(enriched_data["service_date"].replace('Z', '+00:00'))
            enriched_data["service_day_of_week"] = service_date.strftime("%A")
            enriched_data["service_month"] = service_date.month
            enriched_data["service_quarter"] = (service_date.month - 1) // 3 + 1
        
        return enriched_data

    async def _calculate_risk_indicators(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate risk indicators for the claim"""
        risk_indicators = {
            "high_amount": False,
            "emergency_claim": False,
            "multiple_procedures": False,
            "multiple_diagnoses": False,
            "prior_auth_required": False
        }
        
        # High amount indicator
        if "total_amount" in claim_data:
            amount = float(claim_data["total_amount"])
            risk_indicators["high_amount"] = amount > 5000
        
        # Emergency claim indicator
        if "emergency" in claim_data:
            risk_indicators["emergency_claim"] = bool(claim_data["emergency"])
        
        # Multiple procedures indicator
        if "procedure_codes" in claim_data:
            risk_indicators["multiple_procedures"] = len(claim_data["procedure_codes"]) > 2
        
        # Multiple diagnoses indicator
        if "diagnosis_codes" in claim_data:
            risk_indicators["multiple_diagnoses"] = len(claim_data["diagnosis_codes"]) > 3
        
        # Prior authorization indicator
        if "prior_authorization" in claim_data:
            risk_indicators["prior_auth_required"] = bool(claim_data["prior_authorization"])
        
        return risk_indicators

    async def _assess_geographic_risk(self, zip_code: str) -> Dict[str, Any]:
        """Assess geographic risk based on zip code"""
        # Simplified geographic risk assessment
        # In production, this would use real geographic data
        
        try:
            zip_int = int(zip_code)
            
            # Simple risk assessment based on zip code patterns
            if 10000 <= zip_int <= 19999:  # New York area
                risk_level = "medium"
                fraud_probability = 0.15
            elif 90000 <= zip_int <= 99999:  # California area
                risk_level = "high"
                fraud_probability = 0.25
            elif 30000 <= zip_int <= 39999:  # Southeast
                risk_level = "low"
                fraud_probability = 0.10
            else:
                risk_level = "medium"
                fraud_probability = 0.12
            
            return {
                "risk_level": risk_level,
                "fraud_probability": fraud_probability,
                "region": self._get_region_from_zip(zip_int)
            }
            
        except (ValueError, TypeError):
            return {
                "risk_level": "unknown",
                "fraud_probability": 0.15,
                "region": "unknown"
            }

    def _get_region_from_zip(self, zip_code: int) -> str:
        """Get region from zip code"""
        if 10000 <= zip_code <= 19999:
            return "Northeast"
        elif 20000 <= zip_code <= 29999:
            return "Mid-Atlantic"
        elif 30000 <= zip_code <= 39999:
            return "Southeast"
        elif 40000 <= zip_code <= 49999:
            return "Midwest"
        elif 50000 <= zip_code <= 59999:
            return "Great Plains"
        elif 60000 <= zip_code <= 69999:
            return "Great Lakes"
        elif 70000 <= zip_code <= 79999:
            return "South Central"
        elif 80000 <= zip_code <= 89999:
            return "Mountain"
        elif 90000 <= zip_code <= 99999:
            return "Pacific"
        else:
            return "Unknown"

    async def _assess_data_quality(self, claim_data: Dict[str, Any]) -> float:
        """Assess overall data quality score"""
        quality_score = 1.0
        
        # Check completeness
        required_fields = self.validation_rules["required_fields"]
        missing_fields = sum(1 for field in required_fields if field not in claim_data or claim_data[field] is None)
        completeness_score = 1.0 - (missing_fields / len(required_fields))
        quality_score *= completeness_score
        
        # Check consistency
        consistency_score = 1.0
        
        # Check if patient responsibility is reasonable
        if "patient_responsibility" in claim_data and "total_amount" in claim_data:
            patient_resp = float(claim_data["patient_responsibility"])
            total_amount = float(claim_data["total_amount"])
            if total_amount > 0:
                resp_ratio = patient_resp / total_amount
                if resp_ratio > 0.5:  # More than 50% patient responsibility
                    consistency_score *= 0.8
        
        # Check if claim amount is reasonable for procedures
        if "total_amount" in claim_data and "procedure_codes" in claim_data:
            amount = float(claim_data["total_amount"])
            num_procedures = len(claim_data["procedure_codes"])
            if num_procedures > 0:
                avg_cost_per_procedure = amount / num_procedures
                if avg_cost_per_procedure > 10000:  # Very high cost per procedure
                    consistency_score *= 0.7
        
        quality_score *= consistency_score
        
        # Check accuracy (simplified)
        accuracy_score = 1.0
        
        # Check if diagnosis codes are valid format
        if "diagnosis_codes" in claim_data:
            valid_codes = sum(1 for code in claim_data["diagnosis_codes"] if self._validate_diagnosis_code(code))
            total_codes = len(claim_data["diagnosis_codes"])
            if total_codes > 0:
                accuracy_score *= (valid_codes / total_codes)
        
        quality_score *= accuracy_score
        
        return max(0.0, min(1.0, quality_score))

    async def process_batch_claims(self, claims_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process multiple claims in batch"""
        logger.info(f"📦 Processing batch of {len(claims_data)} claims...")
        
        results = []
        for claim_data in claims_data:
            result = await self.process_claim(claim_data)
            results.append(result)
        
        # Calculate batch statistics
        valid_claims = sum(1 for r in results if r["valid"])
        invalid_claims = len(results) - valid_claims
        avg_quality = np.mean([r.get("quality_score", 0) for r in results if r["valid"]])
        
        logger.info(f"✅ Batch processing completed: {valid_claims} valid, {invalid_claims} invalid")
        logger.info(f"📊 Average quality score: {avg_quality:.3f}")
        
        return {
            "results": results,
            "batch_statistics": {
                "total_claims": len(claims_data),
                "valid_claims": valid_claims,
                "invalid_claims": invalid_claims,
                "average_quality_score": avg_quality
            }
        }
