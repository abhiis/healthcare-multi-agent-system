"""
CrewAI Coordination
Agent coordination and task management using CrewAI framework
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool
import json

logger = logging.getLogger(__name__)

@dataclass
class AgentTask:
    """Agent task data structure"""
    task_id: str
    agent_name: str
    task_description: str
    priority: str
    dependencies: List[str]
    status: str
    result: Optional[Dict[str, Any]]
    created_at: datetime
    completed_at: Optional[datetime]

class AgentCoordinator:
    """CrewAI-based agent coordination system"""
    
    def __init__(self, config: Dict[str, Any], agents: Dict[str, Any]):
        self.config = config
        self.agents = agents
        self.workflow_config = config.get("workflow", {})
        
        # Initialize CrewAI agents
        self.crewai_agents = self._initialize_crewai_agents()
        
        # Task management
        self.task_queue = []
        self.active_tasks = {}
        self.completed_tasks = []
        
        # Performance tracking
        self.performance_metrics = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "average_completion_time": 0.0
        }
        
        logger.info("Initialized AgentCoordinator")

    def _initialize_crewai_agents(self) -> Dict[str, Agent]:
        """Initialize CrewAI agents"""
        logger.info("🤖 Initializing CrewAI agents...")
        
        agents = {}
        
        # Data Ingestion Agent
        agents["data_ingestion"] = Agent(
            role="Healthcare Data Ingestion Specialist",
            goal="Process and validate healthcare claims data with high accuracy and quality",
            backstory="""You are an expert in healthcare data processing with extensive experience 
            in validating medical claims, ensuring data quality, and identifying data anomalies. 
            You have a keen eye for detail and understand the importance of accurate data in 
            healthcare decision-making.""",
            verbose=True,
            allow_delegation=False,
            tools=[]  # Add tools as needed
        )
        
        # Medical Analysis Agent
        agents["medical_analysis"] = Agent(
            role="Medical Coding and Analysis Expert",
            goal="Analyze medical codes and assess clinical appropriateness of treatments",
            backstory="""You are a certified medical coder with deep knowledge of ICD-10, CPT, 
            and HCPCS codes. You understand clinical decision-making processes and can assess 
            the appropriateness of medical treatments and procedures. Your expertise helps ensure 
            that claims are medically sound and properly coded.""",
            verbose=True,
            allow_delegation=False,
            tools=[]
        )
        
        # Risk Assessment Agent
        agents["risk_assessment"] = Agent(
            role="Healthcare Risk Assessment Specialist",
            goal="Evaluate financial and fraud risks associated with healthcare claims",
            backstory="""You are a healthcare risk management expert with extensive experience 
            in fraud detection, financial risk assessment, and insurance underwriting. You use 
            advanced analytics and pattern recognition to identify potentially fraudulent or 
            high-risk claims while ensuring legitimate claims are processed efficiently.""",
            verbose=True,
            allow_delegation=False,
            tools=[]
        )
        
        # Decision Making Agent
        agents["decision_making"] = Agent(
            role="Healthcare Claims Decision Maker",
            goal="Make informed decisions on healthcare claims based on comprehensive analysis",
            backstory="""You are a senior healthcare claims adjudicator with years of experience 
            in making complex decisions about claim approvals, rejections, and coverage determinations. 
            You balance medical necessity, cost-effectiveness, and policy compliance to make 
            fair and accurate decisions.""",
            verbose=True,
            allow_delegation=True,  # Can delegate to other agents
            tools=[]
        )
        
        # Human Loop Agent
        agents["human_loop"] = Agent(
            role="Human-in-the-Loop Coordinator",
            goal="Coordinate human review processes and manage escalations effectively",
            backstory="""You are a healthcare operations specialist who manages the interface 
            between automated systems and human experts. You understand when human intervention 
            is needed and coordinate the review process to ensure complex cases receive appropriate 
            expert attention.""",
            verbose=True,
            allow_delegation=False,
            tools=[]
        )
        
        # Documentation Agent
        agents["documentation"] = Agent(
            role="Healthcare Compliance and Documentation Specialist",
            goal="Create comprehensive audit trails and ensure regulatory compliance",
            backstory="""You are a healthcare compliance expert with deep knowledge of HIPAA, 
            SOX, and other regulatory requirements. You ensure that all processes are properly 
            documented, auditable, and compliant with healthcare regulations and standards.""",
            verbose=True,
            allow_delegation=False,
            tools=[]
        )
        
        logger.info(f"✅ Initialized {len(agents)} CrewAI agents")
        return agents

    async def coordinate_claim_processing(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Coordinate claim processing using CrewAI"""
        logger.info(f"🎯 Coordinating claim processing: {claim_data.get('claim_id', 'Unknown')}")
        
        try:
            # Create tasks for each processing step
            tasks = await self._create_processing_tasks(claim_data)
            
            # Execute tasks using CrewAI
            results = await self._execute_tasks_with_crewai(tasks, claim_data)
            
            # Compile results
            coordination_result = await self._compile_coordination_results(results, claim_data)
            
            logger.info("✅ Claim processing coordination completed")
            return coordination_result
            
        except Exception as e:
            logger.error(f"❌ Claim processing coordination failed: {e}")
            return {
                "coordination_status": "ERROR",
                "error": str(e),
                "coordination_timestamp": datetime.now().isoformat()
            }

    async def _create_processing_tasks(self, claim_data: Dict[str, Any]) -> List[AgentTask]:
        """Create processing tasks for the claim"""
        logger.info("📋 Creating processing tasks...")
        
        tasks = []
        claim_id = claim_data.get("claim_id", "UNKNOWN")
        
        # Task 1: Data Ingestion
        task1 = AgentTask(
            task_id=f"TASK_001_{claim_id}",
            agent_name="data_ingestion",
            task_description=f"Process and validate healthcare claim data for claim {claim_id}",
            priority="HIGH",
            dependencies=[],
            status="PENDING",
            result=None,
            created_at=datetime.now(),
            completed_at=None
        )
        tasks.append(task1)
        
        # Task 2: Medical Analysis
        task2 = AgentTask(
            task_id=f"TASK_002_{claim_id}",
            agent_name="medical_analysis",
            task_description=f"Analyze medical codes and assess clinical appropriateness for claim {claim_id}",
            priority="HIGH",
            dependencies=["TASK_001"],
            status="PENDING",
            result=None,
            created_at=datetime.now(),
            completed_at=None
        )
        tasks.append(task2)
        
        # Task 3: Risk Assessment
        task3 = AgentTask(
            task_id=f"TASK_003_{claim_id}",
            agent_name="risk_assessment",
            task_description=f"Assess financial and fraud risks for claim {claim_id}",
            priority="HIGH",
            dependencies=["TASK_001"],
            status="PENDING",
            result=None,
            created_at=datetime.now(),
            completed_at=None
        )
        tasks.append(task3)
        
        # Task 4: Decision Making
        task4 = AgentTask(
            task_id=f"TASK_004_{claim_id}",
            agent_name="decision_making",
            task_description=f"Make final decision on claim {claim_id} based on all analyses",
            priority="CRITICAL",
            dependencies=["TASK_002", "TASK_003"],
            status="PENDING",
            result=None,
            created_at=datetime.now(),
            completed_at=None
        )
        tasks.append(task4)
        
        # Task 5: Human Review (conditional)
        task5 = AgentTask(
            task_id=f"TASK_005_{claim_id}",
            agent_name="human_loop",
            task_description=f"Coordinate human review for claim {claim_id} if needed",
            priority="MEDIUM",
            dependencies=["TASK_004"],
            status="PENDING",
            result=None,
            created_at=datetime.now(),
            completed_at=None
        )
        tasks.append(task5)
        
        # Task 6: Documentation
        task6 = AgentTask(
            task_id=f"TASK_006_{claim_id}",
            agent_name="documentation",
            task_description=f"Create audit trail and compliance documentation for claim {claim_id}",
            priority="MEDIUM",
            dependencies=["TASK_004", "TASK_005"],
            status="PENDING",
            result=None,
            created_at=datetime.now(),
            completed_at=None
        )
        tasks.append(task6)
        
        return tasks

    async def _execute_tasks_with_crewai(self, tasks: List[AgentTask], claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Execute tasks using CrewAI framework"""
        logger.info("🚀 Executing tasks with CrewAI...")
        
        results = {}
        
        # Execute tasks in dependency order
        for task in tasks:
            if task.status == "PENDING":
                # Check dependencies
                if await self._check_dependencies(task, results):
                    # Execute task
                    task_result = await self._execute_single_task(task, claim_data, results)
                    results[task.task_id] = task_result
                    task.status = "COMPLETED"
                    task.result = task_result
                    task.completed_at = datetime.now()
                else:
                    task.status = "BLOCKED"
                    results[task.task_id] = {"status": "BLOCKED", "reason": "Dependencies not met"}
        
        return results

    async def _check_dependencies(self, task: AgentTask, results: Dict[str, Any]) -> bool:
        """Check if task dependencies are met"""
        for dep_id in task.dependencies:
            if dep_id not in results or results[dep_id].get("status") != "COMPLETED":
                return False
        return True

    async def _execute_single_task(self, task: AgentTask, claim_data: Dict[str, Any], 
                                  previous_results: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a single task using CrewAI"""
        logger.info(f"⚡ Executing task: {task.task_id}")
        
        try:
            # Get the appropriate CrewAI agent
            crewai_agent = self.crewai_agents.get(task.agent_name)
            if not crewai_agent:
                return {"status": "ERROR", "error": f"Agent {task.agent_name} not found"}
            
            # Create CrewAI task
            crewai_task = Task(
                description=task.task_description,
                agent=crewai_agent,
                expected_output=f"Detailed analysis and results for {task.agent_name} processing"
            )
            
            # Create crew and execute
            crew = Crew(
                agents=[crewai_agent],
                tasks=[crewai_task],
                process=Process.sequential,
                verbose=True
            )
            
            # Execute the task
            result = crew.kickoff()
            
            # Process result
            processed_result = await self._process_crewai_result(result, task, claim_data, previous_results)
            
            logger.info(f"✅ Task completed: {task.task_id}")
            return processed_result
            
        except Exception as e:
            logger.error(f"❌ Task execution failed: {task.task_id} - {e}")
            return {"status": "ERROR", "error": str(e)}

    async def _process_crewai_result(self, result: Any, task: AgentTask, 
                                   claim_data: Dict[str, Any], 
                                   previous_results: Dict[str, Any]) -> Dict[str, Any]:
        """Process CrewAI result and integrate with our agents"""
        logger.info(f"🔄 Processing CrewAI result for task: {task.task_id}")
        
        # Get the corresponding agent from our system
        agent = self.agents.get(task.agent_name)
        if not agent:
            return {"status": "ERROR", "error": f"Agent {task.agent_name} not found in system"}
        
        # Execute the actual agent processing
        if task.agent_name == "data_ingestion":
            agent_result = await agent.process_claim(claim_data)
        elif task.agent_name == "medical_analysis":
            ingestion_result = previous_results.get("TASK_001", {}).get("result", {})
            agent_result = await agent.analyze_medical_codes(ingestion_result.get("processed_data", {}))
        elif task.agent_name == "risk_assessment":
            ingestion_result = previous_results.get("TASK_001", {}).get("result", {})
            medical_result = previous_results.get("TASK_002", {}).get("result", {})
            agent_result = await agent.assess_risk(
                ingestion_result.get("processed_data", {}),
                medical_result
            )
        elif task.agent_name == "decision_making":
            ingestion_result = previous_results.get("TASK_001", {}).get("result", {})
            medical_result = previous_results.get("TASK_002", {}).get("result", {})
            risk_result = previous_results.get("TASK_003", {}).get("result", {})
            agent_result = await agent.make_decision(
                ingestion_result.get("processed_data", {}),
                medical_result,
                risk_result
            )
        elif task.agent_name == "human_loop":
            decision_result = previous_results.get("TASK_004", {}).get("result", {})
            agent_result = await agent.escalate_for_review(decision_result, claim_data)
        elif task.agent_name == "documentation":
            # Prepare processing data
            processing_data = {
                "claim_data": claim_data,
                "ingestion_result": previous_results.get("TASK_001", {}).get("result", {}),
                "medical_result": previous_results.get("TASK_002", {}).get("result", {}),
                "risk_result": previous_results.get("TASK_003", {}).get("result", {}),
                "decision_result": previous_results.get("TASK_004", {}).get("result", {})
            }
            if "TASK_005" in previous_results:
                processing_data["human_result"] = previous_results["TASK_005"].get("result", {})
            agent_result = await agent.create_audit_trail(processing_data)
        else:
            return {"status": "ERROR", "error": f"Unknown agent: {task.agent_name}"}
        
        return {
            "status": "COMPLETED",
            "agent_name": task.agent_name,
            "result": agent_result,
            "crewai_result": str(result),
            "execution_time": (datetime.now() - task.created_at).total_seconds()
        }

    async def _compile_coordination_results(self, results: Dict[str, Any], 
                                          claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Compile coordination results"""
        logger.info("📊 Compiling coordination results...")
        
        # Extract agent results
        agent_results = {}
        for task_id, result in results.items():
            if result.get("status") == "COMPLETED":
                agent_name = result.get("agent_name")
                agent_results[agent_name] = result.get("result", {})
        
        # Calculate coordination metrics
        total_tasks = len(results)
        completed_tasks = sum(1 for r in results.values() if r.get("status") == "COMPLETED")
        failed_tasks = sum(1 for r in results.values() if r.get("status") == "ERROR")
        
        # Calculate average execution time
        execution_times = [r.get("execution_time", 0) for r in results.values() if r.get("execution_time")]
        avg_execution_time = sum(execution_times) / len(execution_times) if execution_times else 0
        
        return {
            "coordination_status": "COMPLETED",
            "claim_id": claim_data.get("claim_id"),
            "agent_results": agent_results,
            "coordination_metrics": {
                "total_tasks": total_tasks,
                "completed_tasks": completed_tasks,
                "failed_tasks": failed_tasks,
                "success_rate": completed_tasks / total_tasks if total_tasks > 0 else 0,
                "average_execution_time": avg_execution_time
            },
            "coordination_timestamp": datetime.now().isoformat()
        }

    async def coordinate_batch_processing(self, claims_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Coordinate batch processing of multiple claims"""
        logger.info(f"📦 Coordinating batch processing of {len(claims_data)} claims...")
        
        # Process claims in parallel
        tasks = [self.coordinate_claim_processing(claim) for claim in claims_data]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "coordination_status": "ERROR",
                    "error": str(result),
                    "claim_id": claims_data[i].get("claim_id", f"claim_{i}")
                })
            else:
                processed_results.append(result)
        
        # Calculate batch statistics
        successful = sum(1 for r in processed_results if r.get("coordination_status") == "COMPLETED")
        failed = sum(1 for r in processed_results if r.get("coordination_status") == "ERROR")
        
        logger.info(f"✅ Batch coordination completed: {successful} successful, {failed} failed")
        
        return {
            "batch_results": processed_results,
            "batch_statistics": {
                "total_claims": len(claims_data),
                "successful": successful,
                "failed": failed,
                "success_rate": successful / len(claims_data) if claims_data else 0
            }
        }

    def get_coordination_status(self) -> Dict[str, Any]:
        """Get current coordination status"""
        return {
            "coordination_type": "CrewAI Agent Coordination",
            "active_agents": list(self.crewai_agents.keys()),
            "task_queue_size": len(self.task_queue),
            "active_tasks": len(self.active_tasks),
            "completed_tasks": len(self.completed_tasks),
            "performance_metrics": self.performance_metrics,
            "status": "ACTIVE"
        }
