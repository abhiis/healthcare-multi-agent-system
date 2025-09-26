"""
Simple Demo for Healthcare Multi-Agent System
A simplified demonstration without complex dependencies
"""
import logging
import asyncio
from typing import Dict, Any, List
from datetime import datetime, timedelta
import random
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SimpleHealthcareMultiAgentSystem:
    """Simplified healthcare multi-agent system for demonstration"""
    
    def __init__(self):
        self.agents = {
            "data_ingestion": SimpleDataIngestionAgent(),
            "medical_analysis": SimpleMedicalAnalysisAgent(),
            "risk_assessment": SimpleRiskAssessmentAgent(),
            "decision_making": SimpleDecisionMakingAgent(),
            "human_loop": SimpleHumanLoopAgent(),
            "documentation": SimpleDocumentationAgent()
        }
        logger.info("Initialized SimpleHealthcareMultiAgentSystem")

    async def process_healthcare_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a healthcare claim through the multi-agent system"""
        logger.info(f"🏥 Processing healthcare claim: {claim_data.get('claim_id', 'Unknown')}")
        
        start_time = datetime.now()
        
        try:
            # Step 1: Data Ingestion and Validation
            logger.info("📥 Step 1: Data ingestion and validation...")
            ingestion_result = await self.agents["data_ingestion"].process_claim(claim_data)
            
            if not ingestion_result["valid"]:
                return {
                    "status": "REJECTED",
                    "reason": "Data validation failed",
                    "details": ingestion_result["errors"],
                    "processing_time": (datetime.now() - start_time).total_seconds()
                }
            
            # Step 2: Medical Analysis
            logger.info("🏥 Step 2: Medical analysis and coding validation...")
            medical_result = await self.agents["medical_analysis"].analyze_medical_codes(
                ingestion_result["processed_data"]
            )
            
            # Step 3: Risk Assessment
            logger.info("💰 Step 3: Risk assessment and fraud detection...")
            risk_result = await self.agents["risk_assessment"].assess_risk(
                ingestion_result["processed_data"],
                medical_result["analysis"]
            )
            
            # Step 4: Decision Making
            logger.info("🤔 Step 4: Decision making and approval...")
            decision_result = await self.agents["decision_making"].make_decision(
                ingestion_result["processed_data"],
                medical_result,
                risk_result
            )
            
            # Step 5: Human-in-the-Loop (if needed)
            if decision_result["requires_human_review"]:
                logger.info("👤 Step 5: Human review required...")
                human_result = await self.agents["human_loop"].escalate_for_review(
                    decision_result,
                    claim_data
                )
                decision_result = human_result
            
            # Step 6: Documentation and Audit Trail
            logger.info("📋 Step 6: Documentation and audit trail...")
            doc_result = await self.agents["documentation"].create_audit_trail(
                {
                    "claim_data": claim_data,
                    "ingestion_result": ingestion_result,
                    "medical_result": medical_result,
                    "risk_result": risk_result,
                    "decision_result": decision_result
                }
            )
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Compile final result
            final_result = {
                "status": "COMPLETED",
                "claim_id": claim_data.get("claim_id"),
                "decision": decision_result["decision"],
                "confidence": decision_result["confidence"],
                "processing_time": processing_time,
                "agent_results": {
                    "data_ingestion": ingestion_result,
                    "medical_analysis": medical_result,
                    "risk_assessment": risk_result,
                    "decision_making": decision_result,
                    "documentation": doc_result
                },
                "audit_trail": doc_result["audit_trail"]
            }
            
            logger.info(f"✅ Claim processing completed in {processing_time:.2f}s")
            logger.info(f"📊 Decision: {decision_result['decision']} (Confidence: {decision_result['confidence']:.2f})")
            
            return final_result
            
        except Exception as e:
            logger.error(f"❌ Claim processing failed: {e}")
            return {
                "status": "ERROR",
                "error": str(e),
                "processing_time": (datetime.now() - start_time).total_seconds()
            }

    def generate_sample_claims(self, num_claims: int = 10) -> List[Dict[str, Any]]:
        """Generate sample healthcare claims for testing"""
        logger.info(f"🏥 Generating {num_claims} sample healthcare claims...")
        
        # Sample data
        patient_ids = [f"P{i:06d}" for i in range(1, num_claims + 1)]
        diagnosis_codes = ["I10", "E11.9", "M79.3", "K21.9", "F32.9", "G43.909", "J44.1", "N18.6"]
        procedure_codes = ["99213", "99214", "99215", "36415", "80053", "93000", "71020", "76700"]
        providers = ["Dr. Smith", "Dr. Johnson", "Dr. Williams", "Dr. Brown", "Dr. Davis"]
        
        claims = []
        for i in range(num_claims):
            claim_date = datetime.now() - timedelta(days=random.randint(1, 30))
            
            claim = {
                "claim_id": f"CLM{i:06d}",
                "patient_id": patient_ids[i],
                "provider_id": f"PRV{random.randint(1000, 9999)}",
                "provider_name": random.choice(providers),
                "claim_date": claim_date.isoformat(),
                "service_date": (claim_date - timedelta(days=random.randint(1, 7))).isoformat(),
                "diagnosis_codes": random.sample(diagnosis_codes, random.randint(1, 3)),
                "procedure_codes": random.sample(procedure_codes, random.randint(1, 2)),
                "total_amount": round(random.uniform(100, 5000), 2),
                "patient_responsibility": round(random.uniform(0, 500), 2),
                "insurance_type": random.choice(["PPO", "HMO", "Medicare", "Medicaid"]),
                "prior_authorization": random.choice([True, False]),
                "emergency": random.choice([True, False]),
                "patient_age": random.randint(18, 90),
                "patient_gender": random.choice(["M", "F"]),
                "patient_zip": f"{random.randint(10000, 99999)}"
            }
            claims.append(claim)
        
        logger.info(f"✅ Generated {len(claims)} sample claims")
        return claims

    async def run_demo(self):
        """Run a demonstration of the multi-agent system"""
        print("🤖 HEALTHCARE MULTI-AGENT SYSTEM DEMO")
        print("="*80)
        print("This demo showcases:")
        print("• Multi-agent collaboration for healthcare claims processing")
        print("• LangGraph workflow orchestration (simulated)")
        print("• CrewAI agent coordination (simulated)")
        print("• Human-in-the-loop decision making")
        print("• Real-time risk assessment and fraud detection")
        print("• Comprehensive audit trails and compliance")
        print("="*80)
        
        # Generate sample claims
        sample_claims = self.generate_sample_claims(5)
        
        # Process claims
        results = []
        for claim in sample_claims:
            result = await self.process_healthcare_claim(claim)
            results.append(result)
        
        # Display results
        self._display_results(results)
        
        return results

    def _display_results(self, results: List[Dict[str, Any]]):
        """Display processing results"""
        print("\n" + "="*80)
        print("🎉 MULTI-AGENT SYSTEM PROCESSING RESULTS")
        print("="*80)
        
        successful = sum(1 for r in results if r["status"] == "COMPLETED")
        rejected = sum(1 for r in results if r["status"] == "REJECTED")
        errors = sum(1 for r in results if r["status"] == "ERROR")
        
        print(f"📊 Batch Statistics:")
        print(f"   • Total Claims: {len(results)}")
        print(f"   • Successful: {successful}")
        print(f"   • Rejected: {rejected}")
        print(f"   • Errors: {errors}")
        
        avg_time = sum(r.get("processing_time", 0) for r in results) / len(results)
        print(f"   • Average Processing Time: {avg_time:.2f}s")
        
        print(f"\n📋 Individual Claim Results:")
        for i, result in enumerate(results):
            status_emoji = "✅" if result["status"] == "COMPLETED" else "❌" if result["status"] == "REJECTED" else "⚠️"
            print(f"   {status_emoji} Claim {result.get('claim_id', f'#{i+1}')}: {result['status']}")
            if result["status"] == "COMPLETED":
                print(f"      Decision: {result.get('decision', 'N/A')}")
                print(f"      Confidence: {result.get('confidence', 0):.2f}")
                print(f"      Processing Time: {result.get('processing_time', 0):.2f}s")
        
        print("\n📁 Output Directories:")
        print("   • Data: data/")
        print("   • Logs: logs/")
        print("   • Audit Trails: audit/")
        print("="*80)

# Simplified Agent Classes
class SimpleDataIngestionAgent:
    """Simplified data ingestion agent"""
    
    async def process_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process and validate claim data"""
        await asyncio.sleep(0.1)  # Simulate processing
        
        # Simple validation
        required_fields = ["claim_id", "patient_id", "total_amount"]
        errors = []
        
        for field in required_fields:
            if field not in claim_data or not claim_data[field]:
                errors.append(f"Missing required field: {field}")
        
        valid = len(errors) == 0
        
        return {
            "valid": valid,
            "errors": errors,
            "processed_data": claim_data,
            "quality_score": 0.85 if valid else 0.3
        }

class SimpleMedicalAnalysisAgent:
    """Simplified medical analysis agent"""
    
    async def analyze_medical_codes(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze medical codes"""
        await asyncio.sleep(0.2)  # Simulate processing
        
        diagnosis_codes = claim_data.get("diagnosis_codes", [])
        procedure_codes = claim_data.get("procedure_codes", [])
        
        # Simple analysis
        appropriateness_score = 0.7 + random.uniform(-0.2, 0.2)
        appropriateness_score = max(0.0, min(1.0, appropriateness_score))
        
        return {
            "analysis": {
                "diagnosis_codes": diagnosis_codes,
                "procedure_codes": procedure_codes,
                "appropriateness_score": appropriateness_score
            },
            "appropriateness_score": appropriateness_score,
            "overall_medical_validity": appropriateness_score > 0.6
        }

class SimpleRiskAssessmentAgent:
    """Simplified risk assessment agent"""
    
    async def assess_risk(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Assess risk factors"""
        await asyncio.sleep(0.15)  # Simulate processing
        
        # Simple risk calculation
        amount = claim_data.get("total_amount", 0)
        amount_risk = min(1.0, amount / 10000)  # Higher amounts = higher risk
        
        fraud_risk = random.uniform(0.1, 0.4)  # Random fraud risk
        
        overall_risk = (amount_risk + fraud_risk) / 2
        
        return {
            "assessment": {
                "overall_risk": overall_risk,
                "fraud_risk": fraud_risk,
                "amount_risk": amount_risk
            },
            "overall_risk": {"overall_score": overall_risk},
            "fraud_risk": {"risk_score": fraud_risk},
            "requires_review": overall_risk > 0.7
        }

class SimpleDecisionMakingAgent:
    """Simplified decision making agent"""
    
    async def make_decision(self, claim_data: Dict[str, Any], medical_analysis: Dict[str, Any], 
                          risk_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Make decision on claim"""
        await asyncio.sleep(0.1)  # Simulate processing
        
        # Simple decision logic
        appropriateness = medical_analysis.get("appropriateness_score", 0.5)
        risk_score = risk_assessment.get("overall_risk", {}).get("overall_score", 0.5)
        
        if appropriateness > 0.7 and risk_score < 0.6:
            decision = "APPROVED"
            confidence = 0.85
        elif appropriateness < 0.4 or risk_score > 0.8:
            decision = "REJECTED"
            confidence = 0.75
        else:
            decision = "PENDING"
            confidence = 0.6
        
        return {
            "decision": decision,
            "confidence": confidence,
            "requires_human_review": decision == "PENDING" or confidence < 0.8
        }

class SimpleHumanLoopAgent:
    """Simplified human loop agent"""
    
    async def escalate_for_review(self, decision_result: Dict[str, Any], claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate human review"""
        await asyncio.sleep(0.3)  # Simulate human review time
        
        # Simulate human decision (usually approves)
        human_decision = "APPROVED" if random.random() > 0.3 else "REJECTED"
        
        return {
            "decision": human_decision,
            "confidence": 0.9,
            "human_decision": human_decision,
            "human_confidence": 0.9,
            "processing_time": 0.3
        }

class SimpleDocumentationAgent:
    """Simplified documentation agent"""
    
    async def create_audit_trail(self, processing_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create audit trail"""
        await asyncio.sleep(0.05)  # Simulate processing
        
        return {
            "audit_trail": {
                "created_at": datetime.now().isoformat(),
                "claim_id": processing_data.get("claim_data", {}).get("claim_id"),
                "agents_involved": ["data_ingestion", "medical_analysis", "risk_assessment", "decision_making"],
                "compliance_status": "COMPLIANT"
            },
            "compliance_status": "COMPLIANT"
        }

async def main():
    """Main entry point"""
    # Initialize the multi-agent system
    system = SimpleHealthcareMultiAgentSystem()
    
    # Run the demo
    results = await system.run_demo()
    
    return results

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())
