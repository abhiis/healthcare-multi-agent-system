"""
Documentation Agent
Handles audit trail generation, compliance reporting, and decision documentation
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
import json
import hashlib
import uuid

logger = logging.getLogger(__name__)

@dataclass
class AuditEntry:
    """Audit entry data structure"""
    entry_id: str
    timestamp: datetime
    claim_id: str
    agent_name: str
    action: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    processing_time: float
    confidence: float
    status: str
    metadata: Dict[str, Any]

@dataclass
class ComplianceReport:
    """Compliance report data structure"""
    report_id: str
    claim_id: str
    report_type: str
    generated_at: datetime
    compliance_status: str
    violations: List[str]
    recommendations: List[str]
    audit_trail_hash: str
    regulatory_requirements: List[str]

class DocumentationAgent:
    """Documentation agent for healthcare claims"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = config.get("model", "gpt-4")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 2000)
        self.audit_trail = config.get("audit_trail", True)
        
        # Documentation system
        self.audit_entries = []
        self.compliance_reports = []
        self.decision_documentation = {}
        
        # Compliance requirements
        self.compliance_requirements = self._load_compliance_requirements()
        self.regulatory_frameworks = self._load_regulatory_frameworks()
        
        logger.info("Initialized DocumentationAgent")

    def _load_compliance_requirements(self) -> Dict[str, Any]:
        """Load compliance requirements"""
        return {
            "hipaa": {
                "data_privacy": True,
                "audit_trail": True,
                "access_controls": True,
                "encryption": True,
                "retention_period": 2555  # 7 years in days
            },
            "sox": {
                "financial_controls": True,
                "audit_trail": True,
                "segregation_of_duties": True,
                "documentation": True
            },
            "pci_dss": {
                "payment_security": True,
                "data_encryption": True,
                "access_controls": True,
                "monitoring": True
            },
            "healthcare_billing": {
                "cpt_coding": True,
                "icd10_coding": True,
                "medical_necessity": True,
                "prior_authorization": True,
                "appeals_process": True
            }
        }

    def _load_regulatory_frameworks(self) -> Dict[str, Any]:
        """Load regulatory frameworks"""
        return {
            "cms": {
                "medicare_guidelines": True,
                "medicaid_guidelines": True,
                "quality_measures": True,
                "fraud_prevention": True
            },
            "state_regulations": {
                "licensing_requirements": True,
                "reporting_obligations": True,
                "consumer_protection": True
            },
            "accreditation": {
                "joint_commission": True,
                "ncqa": True,
                "urac": True
            }
        }

    async def create_audit_trail(self, processing_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create comprehensive audit trail"""
        logger.info(f"📋 Creating audit trail for claim: {processing_data.get('claim_data', {}).get('claim_id', 'Unknown')}")
        
        try:
            # Step 1: Create audit entries for each agent
            audit_entries = await self._create_agent_audit_entries(processing_data)
            
            # Step 2: Generate compliance report
            compliance_report = await self._generate_compliance_report(processing_data, audit_entries)
            
            # Step 3: Create decision documentation
            decision_doc = await self._create_decision_documentation(processing_data)
            
            # Step 4: Generate audit trail hash
            audit_trail_hash = await self._generate_audit_trail_hash(audit_entries)
            
            # Step 5: Create summary report
            summary_report = await self._create_summary_report(processing_data, audit_entries, compliance_report)
            
            logger.info(f"✅ Audit trail created with {len(audit_entries)} entries")
            
            return {
                "audit_trail_timestamp": datetime.now().isoformat(),
                "audit_entries": [asdict(entry) for entry in audit_entries],
                "compliance_report": asdict(compliance_report),
                "decision_documentation": decision_doc,
                "audit_trail_hash": audit_trail_hash,
                "summary_report": summary_report,
                "total_processing_time": sum(entry.processing_time for entry in audit_entries),
                "compliance_status": compliance_report.compliance_status
            }
            
        except Exception as e:
            logger.error(f"❌ Audit trail creation failed: {e}")
            return {
                "audit_trail_timestamp": datetime.now().isoformat(),
                "error": str(e),
                "audit_entries": [],
                "compliance_report": None,
                "compliance_status": "ERROR"
            }

    async def _create_agent_audit_entries(self, processing_data: Dict[str, Any]) -> List[AuditEntry]:
        """Create audit entries for each agent"""
        logger.info("📝 Creating agent audit entries...")
        
        audit_entries = []
        claim_data = processing_data.get("claim_data", {})
        claim_id = claim_data.get("claim_id", "UNKNOWN")
        
        # Data Ingestion Agent
        if "ingestion_result" in processing_data:
            ingestion_result = processing_data["ingestion_result"]
            entry = AuditEntry(
                entry_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                claim_id=claim_id,
                agent_name="DataIngestionAgent",
                action="process_claim",
                input_data={"claim_data": claim_data},
                output_data=ingestion_result,
                processing_time=0.5,  # Simulated
                confidence=ingestion_result.get("quality_score", 0.0),
                status="SUCCESS" if ingestion_result.get("valid", False) else "FAILED",
                metadata={"data_quality": ingestion_result.get("quality_score", 0.0)}
            )
            audit_entries.append(entry)
        
        # Medical Analysis Agent
        if "medical_result" in processing_data:
            medical_result = processing_data["medical_result"]
            entry = AuditEntry(
                entry_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                claim_id=claim_id,
                agent_name="MedicalAnalysisAgent",
                action="analyze_medical_codes",
                input_data={"processed_data": ingestion_result.get("processed_data", {})},
                output_data=medical_result,
                processing_time=1.2,  # Simulated
                confidence=medical_result.get("appropriateness_score", 0.0),
                status="SUCCESS" if medical_result.get("overall_medical_validity", False) else "FAILED",
                metadata={"medical_validity": medical_result.get("overall_medical_validity", False)}
            )
            audit_entries.append(entry)
        
        # Risk Assessment Agent
        if "risk_result" in processing_data:
            risk_result = processing_data["risk_result"]
            entry = AuditEntry(
                entry_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                claim_id=claim_id,
                agent_name="RiskAssessmentAgent",
                action="assess_risk",
                input_data={"claim_data": claim_data, "medical_analysis": medical_result},
                output_data=risk_result,
                processing_time=0.8,  # Simulated
                confidence=risk_result.get("overall_risk", {}).get("confidence", 0.0),
                status="SUCCESS" if not risk_result.get("requires_review", False) else "REVIEW_REQUIRED",
                metadata={"risk_level": risk_result.get("risk_level", "UNKNOWN")}
            )
            audit_entries.append(entry)
        
        # Decision Making Agent
        if "decision_result" in processing_data:
            decision_result = processing_data["decision_result"]
            entry = AuditEntry(
                entry_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                claim_id=claim_id,
                agent_name="DecisionMakingAgent",
                action="make_decision",
                input_data={"claim_data": claim_data, "medical_analysis": medical_result, "risk_assessment": risk_result},
                output_data=decision_result,
                processing_time=0.6,  # Simulated
                confidence=decision_result.get("confidence", 0.0),
                status="SUCCESS" if decision_result.get("decision") != "ERROR" else "FAILED",
                metadata={"decision": decision_result.get("decision", "UNKNOWN")}
            )
            audit_entries.append(entry)
        
        # Human Loop Agent (if applicable)
        if "human_result" in processing_data:
            human_result = processing_data["human_result"]
            entry = AuditEntry(
                entry_id=str(uuid.uuid4()),
                timestamp=datetime.now(),
                claim_id=claim_id,
                agent_name="HumanLoopAgent",
                action="escalate_for_review",
                input_data={"decision_result": decision_result, "claim_data": claim_data},
                output_data=human_result,
                processing_time=human_result.get("processing_time", 0.0),
                confidence=human_result.get("human_confidence", 0.0),
                status="SUCCESS" if human_result.get("human_decision") != "ERROR" else "FAILED",
                metadata={"human_decision": human_result.get("human_decision", "UNKNOWN")}
            )
            audit_entries.append(entry)
        
        return audit_entries

    async def _generate_compliance_report(self, processing_data: Dict[str, Any], 
                                        audit_entries: List[AuditEntry]) -> ComplianceReport:
        """Generate compliance report"""
        logger.info("📊 Generating compliance report...")
        
        claim_data = processing_data.get("claim_data", {})
        claim_id = claim_data.get("claim_id", "UNKNOWN")
        
        # Check compliance requirements
        violations = []
        recommendations = []
        regulatory_requirements = []
        
        # HIPAA Compliance
        if self._check_hipaa_compliance(processing_data, audit_entries):
            regulatory_requirements.append("HIPAA")
        else:
            violations.append("HIPAA compliance violation detected")
            recommendations.append("Implement additional data privacy controls")
        
        # SOX Compliance
        if self._check_sox_compliance(processing_data, audit_entries):
            regulatory_requirements.append("SOX")
        else:
            violations.append("SOX compliance violation detected")
            recommendations.append("Implement additional financial controls")
        
        # Healthcare Billing Compliance
        if self._check_healthcare_billing_compliance(processing_data, audit_entries):
            regulatory_requirements.append("Healthcare Billing")
        else:
            violations.append("Healthcare billing compliance violation detected")
            recommendations.append("Review medical coding and billing practices")
        
        # Determine overall compliance status
        compliance_status = "COMPLIANT" if not violations else "NON_COMPLIANT"
        
        # Generate audit trail hash
        audit_trail_hash = await self._generate_audit_trail_hash(audit_entries)
        
        return ComplianceReport(
            report_id=str(uuid.uuid4()),
            claim_id=claim_id,
            report_type="COMPREHENSIVE_COMPLIANCE",
            generated_at=datetime.now(),
            compliance_status=compliance_status,
            violations=violations,
            recommendations=recommendations,
            audit_trail_hash=audit_trail_hash,
            regulatory_requirements=regulatory_requirements
        )

    def _check_hipaa_compliance(self, processing_data: Dict[str, Any], 
                               audit_entries: List[AuditEntry]) -> bool:
        """Check HIPAA compliance"""
        # Check if audit trail is maintained
        if not audit_entries:
            return False
        
        # Check if data privacy is maintained
        claim_data = processing_data.get("claim_data", {})
        if "patient_id" in claim_data and claim_data["patient_id"]:
            # Basic check - in production, would verify encryption, access controls, etc.
            return True
        
        return False

    def _check_sox_compliance(self, processing_data: Dict[str, Any], 
                             audit_entries: List[AuditEntry]) -> bool:
        """Check SOX compliance"""
        # Check if financial controls are in place
        if not audit_entries:
            return False
        
        # Check if segregation of duties is maintained
        agent_names = [entry.agent_name for entry in audit_entries]
        if len(set(agent_names)) >= 3:  # At least 3 different agents involved
            return True
        
        return False

    def _check_healthcare_billing_compliance(self, processing_data: Dict[str, Any], 
                                           audit_entries: List[AuditEntry]) -> bool:
        """Check healthcare billing compliance"""
        # Check if medical coding is validated
        medical_entries = [entry for entry in audit_entries if entry.agent_name == "MedicalAnalysisAgent"]
        if not medical_entries:
            return False
        
        # Check if medical necessity is verified
        decision_entries = [entry for entry in audit_entries if entry.agent_name == "DecisionMakingAgent"]
        if not decision_entries:
            return False
        
        return True

    async def _create_decision_documentation(self, processing_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create decision documentation"""
        logger.info("📄 Creating decision documentation...")
        
        claim_data = processing_data.get("claim_data", {})
        decision_result = processing_data.get("decision_result", {})
        
        documentation = {
            "claim_summary": {
                "claim_id": claim_data.get("claim_id"),
                "patient_id": claim_data.get("patient_id"),
                "provider_id": claim_data.get("provider_id"),
                "total_amount": claim_data.get("total_amount"),
                "service_date": claim_data.get("service_date"),
                "diagnosis_codes": claim_data.get("diagnosis_codes", []),
                "procedure_codes": claim_data.get("procedure_codes", [])
            },
            "decision_details": {
                "decision": decision_result.get("decision"),
                "confidence": decision_result.get("confidence"),
                "reasons": decision_result.get("reasons", []),
                "explanation": decision_result.get("explanation"),
                "coverage_amount": decision_result.get("coverage_amount"),
                "patient_responsibility": decision_result.get("patient_responsibility")
            },
            "processing_timeline": {
                "data_ingestion": processing_data.get("ingestion_result", {}).get("processing_timestamp"),
                "medical_analysis": processing_data.get("medical_result", {}).get("analysis_timestamp"),
                "risk_assessment": processing_data.get("risk_result", {}).get("assessment_timestamp"),
                "decision_making": decision_result.get("decision_timestamp"),
                "human_review": processing_data.get("human_result", {}).get("review_timestamp")
            },
            "quality_metrics": {
                "data_quality": processing_data.get("ingestion_result", {}).get("quality_score", 0.0),
                "medical_appropriateness": processing_data.get("medical_result", {}).get("appropriateness_score", 0.0),
                "risk_score": processing_data.get("risk_result", {}).get("overall_risk", {}).get("overall_score", 0.0),
                "decision_confidence": decision_result.get("confidence", 0.0)
            }
        }
        
        return documentation

    async def _generate_audit_trail_hash(self, audit_entries: List[AuditEntry]) -> str:
        """Generate hash for audit trail integrity"""
        logger.info("🔐 Generating audit trail hash...")
        
        # Create hashable string from audit entries
        hash_data = []
        for entry in audit_entries:
            hash_data.append(f"{entry.entry_id}:{entry.timestamp}:{entry.claim_id}:{entry.agent_name}:{entry.action}")
        
        hash_string = "|".join(hash_data)
        return hashlib.sha256(hash_string.encode()).hexdigest()

    async def _create_summary_report(self, processing_data: Dict[str, Any], 
                                   audit_entries: List[AuditEntry], 
                                   compliance_report: ComplianceReport) -> Dict[str, Any]:
        """Create summary report"""
        logger.info("📊 Creating summary report...")
        
        claim_data = processing_data.get("claim_data", {})
        decision_result = processing_data.get("decision_result", {})
        
        summary = {
            "claim_id": claim_data.get("claim_id"),
            "processing_summary": {
                "total_agents_involved": len(set(entry.agent_name for entry in audit_entries)),
                "total_processing_time": sum(entry.processing_time for entry in audit_entries),
                "average_confidence": sum(entry.confidence for entry in audit_entries) / len(audit_entries) if audit_entries else 0.0,
                "successful_agents": sum(1 for entry in audit_entries if entry.status == "SUCCESS"),
                "failed_agents": sum(1 for entry in audit_entries if entry.status == "FAILED")
            },
            "decision_summary": {
                "final_decision": decision_result.get("decision"),
                "confidence": decision_result.get("confidence"),
                "requires_human_review": decision_result.get("requires_human_review", False),
                "coverage_amount": decision_result.get("coverage_amount", 0.0),
                "patient_responsibility": decision_result.get("patient_responsibility", 0.0)
            },
            "compliance_summary": {
                "compliance_status": compliance_report.compliance_status,
                "regulatory_requirements": compliance_report.regulatory_requirements,
                "violations_count": len(compliance_report.violations),
                "recommendations_count": len(compliance_report.recommendations)
            },
            "quality_summary": {
                "data_quality_score": processing_data.get("ingestion_result", {}).get("quality_score", 0.0),
                "medical_appropriateness": processing_data.get("medical_result", {}).get("appropriateness_score", 0.0),
                "risk_assessment": processing_data.get("risk_result", {}).get("overall_risk", {}).get("overall_score", 0.0),
                "overall_quality": self._calculate_overall_quality(processing_data)
            }
        }
        
        return summary

    def _calculate_overall_quality(self, processing_data: Dict[str, Any]) -> float:
        """Calculate overall quality score"""
        scores = []
        
        # Data quality
        if "ingestion_result" in processing_data:
            scores.append(processing_data["ingestion_result"].get("quality_score", 0.0))
        
        # Medical appropriateness
        if "medical_result" in processing_data:
            scores.append(processing_data["medical_result"].get("appropriateness_score", 0.0))
        
        # Decision confidence
        if "decision_result" in processing_data:
            scores.append(processing_data["decision_result"].get("confidence", 0.0))
        
        return sum(scores) / len(scores) if scores else 0.0

    async def generate_compliance_report(self, claim_id: str) -> Dict[str, Any]:
        """Generate compliance report for a specific claim"""
        logger.info(f"📊 Generating compliance report for claim: {claim_id}")
        
        # Find audit entries for the claim
        claim_audit_entries = [entry for entry in self.audit_entries if entry.claim_id == claim_id]
        
        if not claim_audit_entries:
            return {
                "error": f"No audit entries found for claim {claim_id}",
                "compliance_status": "UNKNOWN"
            }
        
        # Generate compliance report
        compliance_report = await self._generate_compliance_report({}, claim_audit_entries)
        
        return asdict(compliance_report)

    async def get_audit_trail(self, claim_id: str) -> Dict[str, Any]:
        """Get audit trail for a specific claim"""
        logger.info(f"📋 Getting audit trail for claim: {claim_id}")
        
        # Find audit entries for the claim
        claim_audit_entries = [entry for entry in self.audit_entries if entry.claim_id == claim_id]
        
        if not claim_audit_entries:
            return {
                "error": f"No audit trail found for claim {claim_id}",
                "audit_entries": []
            }
        
        # Generate audit trail hash
        audit_trail_hash = await self._generate_audit_trail_hash(claim_audit_entries)
        
        return {
            "claim_id": claim_id,
            "audit_entries": [asdict(entry) for entry in claim_audit_entries],
            "audit_trail_hash": audit_trail_hash,
            "total_entries": len(claim_audit_entries),
            "generated_at": datetime.now().isoformat()
        }

    async def export_audit_data(self, format: str = "json") -> Dict[str, Any]:
        """Export audit data in specified format"""
        logger.info(f"📤 Exporting audit data in {format} format...")
        
        if format == "json":
            return {
                "audit_entries": [asdict(entry) for entry in self.audit_entries],
                "compliance_reports": [asdict(report) for report in self.compliance_reports],
                "export_timestamp": datetime.now().isoformat(),
                "total_entries": len(self.audit_entries),
                "total_reports": len(self.compliance_reports)
            }
        else:
            return {
                "error": f"Unsupported export format: {format}",
                "supported_formats": ["json"]
            }

