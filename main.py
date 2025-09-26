"""
Multi-Agent Healthcare System with LangGraph & CrewAI
Main entry point for the healthcare claims processing system
"""
import os
import sys
import logging
import asyncio
from pathlib import Path
from typing import Dict, Any, List
import yaml
import time
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Import our custom modules
from agents.data_ingestion_agent import DataIngestionAgent
from agents.medical_analysis_agent import MedicalAnalysisAgent
from agents.risk_assessment_agent import RiskAssessmentAgent
from agents.decision_making_agent import DecisionMakingAgent
from agents.human_loop_agent import HumanLoopAgent
from agents.documentation_agent import DocumentationAgent
from workflows.langgraph_workflow import HealthcareWorkflow
from workflows.crewai_coordination import AgentCoordinator

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class HealthcareMultiAgentSystem:
    """Main healthcare multi-agent system"""
    
    def __init__(self, config_path: str = "config/agent_config.yaml"):
        """Initialize the multi-agent system"""
        self.config_path = Path(config_path)
        self.config = self._load_config()
        
        # Initialize agents
        self.agents = self._initialize_agents()
        
        # Initialize workflow
        self.workflow = HealthcareWorkflow(self.config, self.agents)
        
        # Initialize coordinator
        self.coordinator = AgentCoordinator(self.config, self.agents)
        
        logger.info("Initialized HealthcareMultiAgentSystem")

    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            logger.warning(f"Config file not found at {self.config_path}, using defaults")
            return self._get_default_config()
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Loaded configuration from {self.config_path}")
        return config

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "agents": {
                "data_ingestion": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": float(os.getenv("AGENT_TEMPERATURE", "0.1")),
                    "max_tokens": int(os.getenv("AGENT_MAX_TOKENS", "2000")),
                    "timeout": int(os.getenv("AGENT_TIMEOUT", "30"))
                },
                "medical_analysis": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.2,
                    "max_tokens": 1500,
                    "medical_knowledge_base": "./data/medical_codes/"
                },
                "risk_assessment": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 1000,
                    "risk_threshold": 0.7
                },
                "decision_making": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 1000,
                    "confidence_threshold": 0.8
                },
                "human_loop": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.3,
                    "max_tokens": 1500,
                    "escalation_threshold": 0.8
                },
                "documentation": {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4"),
                    "temperature": 0.1,
                    "max_tokens": 2000,
                    "audit_trail": True
                }
            },
            "workflow": {
                "max_processing_time": int(os.getenv("WORKFLOW_MAX_PROCESSING_TIME", "300")),
                "parallel_agents": int(os.getenv("WORKFLOW_PARALLEL_AGENTS", "3")),
                "human_escalation_threshold": float(os.getenv("WORKFLOW_HUMAN_ESCALATION_THRESHOLD", "0.8")),
                "retry_attempts": int(os.getenv("WORKFLOW_RETRY_ATTEMPTS", "3")),
                "state_persistence": True
            },
            "healthcare": {
                "medical_codes_path": os.getenv("MEDICAL_CODES_DB_PATH", "./data/medical_codes/"),
                "icd10_version": os.getenv("ICD10_CM_VERSION", "2024"),
                "cpt_version": os.getenv("CPT_CODES_VERSION", "2024"),
                "hcpcs_version": os.getenv("HCPCS_CODES_VERSION", "2024")
            },
            "risk_assessment": {
                "high_threshold": float(os.getenv("RISK_THRESHOLD_HIGH", "0.8")),
                "medium_threshold": float(os.getenv("RISK_THRESHOLD_MEDIUM", "0.5")),
                "low_threshold": float(os.getenv("RISK_THRESHOLD_LOW", "0.2")),
                "fraud_detection": os.getenv("FRAUD_DETECTION_ENABLED", "true").lower() == "true"
            }
        }

    def _initialize_agents(self) -> Dict[str, Any]:
        """Initialize all agents"""
        logger.info("🤖 Initializing healthcare agents...")
        
        agents = {
            "data_ingestion": DataIngestionAgent(self.config["agents"]["data_ingestion"]),
            "medical_analysis": MedicalAnalysisAgent(self.config["agents"]["medical_analysis"]),
            "risk_assessment": RiskAssessmentAgent(self.config["agents"]["risk_assessment"]),
            "decision_making": DecisionMakingAgent(self.config["agents"]["decision_making"]),
            "human_loop": HumanLoopAgent(self.config["agents"]["human_loop"]),
            "documentation": DocumentationAgent(self.config["agents"]["documentation"])
        }
        
        logger.info(f"✅ Initialized {len(agents)} agents")
        return agents

    async def process_healthcare_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a healthcare claim through the multi-agent system"""
        logger.info(f"🏥 Processing healthcare claim: {claim_data.get('claim_id', 'Unknown')}")
        
        start_time = time.time()
        
        try:
            # Step 1: Data Ingestion and Validation
            logger.info("📥 Step 1: Data ingestion and validation...")
            ingestion_result = await self.agents["data_ingestion"].process_claim(claim_data)
            
            if not ingestion_result["valid"]:
                return {
                    "status": "REJECTED",
                    "reason": "Data validation failed",
                    "details": ingestion_result["errors"],
                    "processing_time": time.time() - start_time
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
                medical_result["analysis"],
                risk_result["assessment"]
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
            
            processing_time = time.time() - start_time
            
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
                "processing_time": time.time() - start_time
            }

    async def process_batch_claims(self, claims_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process multiple claims in parallel"""
        logger.info(f"📦 Processing batch of {len(claims_data)} claims...")
        
        start_time = time.time()
        
        # Process claims in parallel
        tasks = [self.process_healthcare_claim(claim) for claim in claims_data]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "status": "ERROR",
                    "claim_id": claims_data[i].get("claim_id", f"claim_{i}"),
                    "error": str(result),
                    "processing_time": 0
                })
            else:
                processed_results.append(result)
        
        batch_time = time.time() - start_time
        
        # Calculate batch statistics
        successful = sum(1 for r in processed_results if r["status"] == "COMPLETED")
        rejected = sum(1 for r in processed_results if r["status"] == "REJECTED")
        errors = sum(1 for r in processed_results if r["status"] == "ERROR")
        
        logger.info(f"✅ Batch processing completed in {batch_time:.2f}s")
        logger.info(f"📊 Results: {successful} successful, {rejected} rejected, {errors} errors")
        
        return {
            "batch_results": processed_results,
            "batch_statistics": {
                "total_claims": len(claims_data),
                "successful": successful,
                "rejected": rejected,
                "errors": errors,
                "processing_time": batch_time,
                "average_time_per_claim": batch_time / len(claims_data)
            }
        }

    def generate_sample_claims(self, num_claims: int = 10) -> List[Dict[str, Any]]:
        """Generate sample healthcare claims for testing"""
        logger.info(f"🏥 Generating {num_claims} sample healthcare claims...")
        
        import random
        from datetime import datetime, timedelta
        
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
        print("• LangGraph workflow orchestration")
        print("• CrewAI agent coordination")
        print("• Human-in-the-loop decision making")
        print("• Real-time risk assessment and fraud detection")
        print("• Comprehensive audit trails and compliance")
        print("="*80)
        
        # Generate sample claims
        sample_claims = self.generate_sample_claims(5)
        
        # Process claims
        results = await self.process_batch_claims(sample_claims)
        
        # Display results
        self._display_results(results)
        
        return results

    def _display_results(self, results: Dict[str, Any]):
        """Display processing results"""
        print("\n" + "="*80)
        print("🎉 MULTI-AGENT SYSTEM PROCESSING RESULTS")
        print("="*80)
        
        stats = results["batch_statistics"]
        print(f"📊 Batch Statistics:")
        print(f"   • Total Claims: {stats['total_claims']}")
        print(f"   • Successful: {stats['successful']}")
        print(f"   • Rejected: {stats['rejected']}")
        print(f"   • Errors: {stats['errors']}")
        print(f"   • Processing Time: {stats['processing_time']:.2f}s")
        print(f"   • Average per Claim: {stats['average_time_per_claim']:.2f}s")
        
        print(f"\n📋 Individual Claim Results:")
        for i, result in enumerate(results["batch_results"]):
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

async def main():
    """Main entry point"""
    # Initialize the multi-agent system
    system = HealthcareMultiAgentSystem()
    
    # Run the demo
    results = await system.run_demo()
    
    return results

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main())
