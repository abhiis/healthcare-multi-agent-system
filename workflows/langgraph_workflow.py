"""
LangGraph Workflow
Main workflow orchestration using LangGraph for healthcare claims processing
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, TypedDict, Annotated
from datetime import datetime
import operator
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage

logger = logging.getLogger(__name__)

class HealthcareWorkflowState(TypedDict):
    """State for healthcare workflow"""
    claim_data: Dict[str, Any]
    current_step: str
    processing_results: Dict[str, Any]
    error_messages: List[str]
    workflow_status: str
    messages: Annotated[List[BaseMessage], add_messages]

class HealthcareWorkflow:
    """LangGraph-based healthcare workflow orchestration"""
    
    def __init__(self, config: Dict[str, Any], agents: Dict[str, Any]):
        self.config = config
        self.agents = agents
        self.workflow_config = config.get("workflow", {})
        
        # Initialize workflow graph
        self.workflow_graph = self._build_workflow_graph()
        
        logger.info("Initialized HealthcareWorkflow")

    def _build_workflow_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        logger.info("🏗️ Building LangGraph workflow...")
        
        # Create state graph
        workflow = StateGraph(HealthcareWorkflowState)
        
        # Add nodes for each processing step
        workflow.add_node("data_ingestion", self._data_ingestion_node)
        workflow.add_node("medical_analysis", self._medical_analysis_node)
        workflow.add_node("risk_assessment", self._risk_assessment_node)
        workflow.add_node("decision_making", self._decision_making_node)
        workflow.add_node("human_review", self._human_review_node)
        workflow.add_node("documentation", self._documentation_node)
        workflow.add_node("error_handling", self._error_handling_node)
        
        # Define workflow edges
        workflow.set_entry_point("data_ingestion")
        
        # Main processing flow
        workflow.add_edge("data_ingestion", "medical_analysis")
        workflow.add_edge("medical_analysis", "risk_assessment")
        workflow.add_edge("risk_assessment", "decision_making")
        
        # Conditional edges for decision making
        workflow.add_conditional_edges(
            "decision_making",
            self._should_escalate_to_human,
            {
                "human_review": "human_review",
                "documentation": "documentation",
                "error": "error_handling"
            }
        )
        
        # Human review flow
        workflow.add_edge("human_review", "documentation")
        
        # Error handling
        workflow.add_edge("error_handling", END)
        
        # Final documentation
        workflow.add_edge("documentation", END)
        
        # Compile the workflow
        compiled_workflow = workflow.compile()
        
        logger.info("✅ LangGraph workflow compiled successfully")
        return compiled_workflow

    async def _data_ingestion_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Data ingestion processing node"""
        logger.info("📥 Processing data ingestion node...")
        
        try:
            claim_data = state["claim_data"]
            
            # Process claim through data ingestion agent
            result = await self.agents["data_ingestion"].process_claim(claim_data)
            
            # Update state
            state["processing_results"]["data_ingestion"] = result
            state["current_step"] = "medical_analysis"
            
            if not result["valid"]:
                state["workflow_status"] = "FAILED"
                state["error_messages"].append(f"Data ingestion failed: {result['errors']}")
                return state
            
            # Add message
            state["messages"].append(AIMessage(content=f"Data ingestion completed successfully. Quality score: {result.get('quality_score', 0.0):.2f}"))
            
            logger.info("✅ Data ingestion node completed")
            return state
            
        except Exception as e:
            logger.error(f"❌ Data ingestion node failed: {e}")
            state["workflow_status"] = "ERROR"
            state["error_messages"].append(f"Data ingestion error: {str(e)}")
            return state

    async def _medical_analysis_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Medical analysis processing node"""
        logger.info("🏥 Processing medical analysis node...")
        
        try:
            ingestion_result = state["processing_results"]["data_ingestion"]
            
            if not ingestion_result["valid"]:
                state["workflow_status"] = "FAILED"
                return state
            
            # Process through medical analysis agent
            result = await self.agents["medical_analysis"].analyze_medical_codes(
                ingestion_result["processed_data"]
            )
            
            # Update state
            state["processing_results"]["medical_analysis"] = result
            state["current_step"] = "risk_assessment"
            
            # Add message
            state["messages"].append(AIMessage(content=f"Medical analysis completed. Appropriateness score: {result.get('appropriateness_score', 0.0):.2f}"))
            
            logger.info("✅ Medical analysis node completed")
            return state
            
        except Exception as e:
            logger.error(f"❌ Medical analysis node failed: {e}")
            state["workflow_status"] = "ERROR"
            state["error_messages"].append(f"Medical analysis error: {str(e)}")
            return state

    async def _risk_assessment_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Risk assessment processing node"""
        logger.info("💰 Processing risk assessment node...")
        
        try:
            ingestion_result = state["processing_results"]["data_ingestion"]
            medical_result = state["processing_results"]["medical_analysis"]
            
            # Process through risk assessment agent
            result = await self.agents["risk_assessment"].assess_risk(
                ingestion_result["processed_data"],
                medical_result
            )
            
            # Update state
            state["processing_results"]["risk_assessment"] = result
            state["current_step"] = "decision_making"
            
            # Add message
            risk_score = result.get("overall_risk", {}).get("overall_score", 0.0)
            state["messages"].append(AIMessage(content=f"Risk assessment completed. Overall risk score: {risk_score:.2f}"))
            
            logger.info("✅ Risk assessment node completed")
            return state
            
        except Exception as e:
            logger.error(f"❌ Risk assessment node failed: {e}")
            state["workflow_status"] = "ERROR"
            state["error_messages"].append(f"Risk assessment error: {str(e)}")
            return state

    async def _decision_making_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Decision making processing node"""
        logger.info("🤔 Processing decision making node...")
        
        try:
            ingestion_result = state["processing_results"]["data_ingestion"]
            medical_result = state["processing_results"]["medical_analysis"]
            risk_result = state["processing_results"]["risk_assessment"]
            
            # Process through decision making agent
            result = await self.agents["decision_making"].make_decision(
                ingestion_result["processed_data"],
                medical_result,
                risk_result
            )
            
            # Update state
            state["processing_results"]["decision_making"] = result
            state["current_step"] = "decision_complete"
            
            # Add message
            decision = result.get("decision", "UNKNOWN")
            confidence = result.get("confidence", 0.0)
            state["messages"].append(AIMessage(content=f"Decision made: {decision} (Confidence: {confidence:.2f})"))
            
            logger.info("✅ Decision making node completed")
            return state
            
        except Exception as e:
            logger.error(f"❌ Decision making node failed: {e}")
            state["workflow_status"] = "ERROR"
            state["error_messages"].append(f"Decision making error: {str(e)}")
            return state

    async def _human_review_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Human review processing node"""
        logger.info("👤 Processing human review node...")
        
        try:
            decision_result = state["processing_results"]["decision_making"]
            claim_data = state["claim_data"]
            
            # Process through human loop agent
            result = await self.agents["human_loop"].escalate_for_review(
                decision_result,
                claim_data
            )
            
            # Update state
            state["processing_results"]["human_review"] = result
            state["current_step"] = "documentation"
            
            # Add message
            human_decision = result.get("human_decision", "UNKNOWN")
            state["messages"].append(AIMessage(content=f"Human review completed: {human_decision}"))
            
            logger.info("✅ Human review node completed")
            return state
            
        except Exception as e:
            logger.error(f"❌ Human review node failed: {e}")
            state["workflow_status"] = "ERROR"
            state["error_messages"].append(f"Human review error: {str(e)}")
            return state

    async def _documentation_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Documentation processing node"""
        logger.info("📋 Processing documentation node...")
        
        try:
            # Prepare processing data for documentation
            processing_data = {
                "claim_data": state["claim_data"],
                "ingestion_result": state["processing_results"]["data_ingestion"],
                "medical_result": state["processing_results"]["medical_analysis"],
                "risk_result": state["processing_results"]["risk_assessment"],
                "decision_result": state["processing_results"]["decision_making"]
            }
            
            # Add human review result if available
            if "human_review" in state["processing_results"]:
                processing_data["human_result"] = state["processing_results"]["human_review"]
            
            # Process through documentation agent
            result = await self.agents["documentation"].create_audit_trail(processing_data)
            
            # Update state
            state["processing_results"]["documentation"] = result
            state["current_step"] = "complete"
            state["workflow_status"] = "COMPLETED"
            
            # Add message
            compliance_status = result.get("compliance_status", "UNKNOWN")
            state["messages"].append(AIMessage(content=f"Documentation completed. Compliance status: {compliance_status}"))
            
            logger.info("✅ Documentation node completed")
            return state
            
        except Exception as e:
            logger.error(f"❌ Documentation node failed: {e}")
            state["workflow_status"] = "ERROR"
            state["error_messages"].append(f"Documentation error: {str(e)}")
            return state

    async def _error_handling_node(self, state: HealthcareWorkflowState) -> HealthcareWorkflowState:
        """Error handling node"""
        logger.info("⚠️ Processing error handling node...")
        
        state["workflow_status"] = "FAILED"
        state["current_step"] = "error"
        
        # Add error message
        error_summary = "; ".join(state["error_messages"])
        state["messages"].append(AIMessage(content=f"Workflow failed with errors: {error_summary}"))
        
        logger.info("⚠️ Error handling node completed")
        return state

    def _should_escalate_to_human(self, state: HealthcareWorkflowState) -> str:
        """Determine if human review is needed"""
        decision_result = state["processing_results"].get("decision_making", {})
        
        # Check if human review is required
        if decision_result.get("requires_human_review", False):
            return "human_review"
        
        # Check for errors
        if state["workflow_status"] == "ERROR":
            return "error"
        
        # Proceed to documentation
        return "documentation"

    async def process_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a healthcare claim through the workflow"""
        logger.info(f"🚀 Processing claim through LangGraph workflow: {claim_data.get('claim_id', 'Unknown')}")
        
        # Initialize workflow state
        initial_state = HealthcareWorkflowState(
            claim_data=claim_data,
            current_step="data_ingestion",
            processing_results={},
            error_messages=[],
            workflow_status="IN_PROGRESS",
            messages=[HumanMessage(content=f"Processing claim {claim_data.get('claim_id', 'Unknown')}")]
        )
        
        try:
            # Execute workflow
            final_state = await self.workflow_graph.ainvoke(initial_state)
            
            # Extract results
            result = {
                "workflow_status": final_state["workflow_status"],
                "current_step": final_state["current_step"],
                "processing_results": final_state["processing_results"],
                "error_messages": final_state["error_messages"],
                "messages": [msg.content for msg in final_state["messages"]],
                "workflow_timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"✅ Workflow completed with status: {final_state['workflow_status']}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Workflow execution failed: {e}")
            return {
                "workflow_status": "ERROR",
                "error": str(e),
                "workflow_timestamp": datetime.now().isoformat()
            }

    async def process_batch_claims(self, claims_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process multiple claims through the workflow"""
        logger.info(f"📦 Processing batch of {len(claims_data)} claims through workflow...")
        
        # Process claims in parallel
        tasks = [self.process_claim(claim) for claim in claims_data]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "workflow_status": "ERROR",
                    "error": str(result),
                    "claim_id": claims_data[i].get("claim_id", f"claim_{i}")
                })
            else:
                processed_results.append(result)
        
        # Calculate batch statistics
        successful = sum(1 for r in processed_results if r["workflow_status"] == "COMPLETED")
        failed = sum(1 for r in processed_results if r["workflow_status"] == "FAILED")
        errors = sum(1 for r in processed_results if r["workflow_status"] == "ERROR")
        
        logger.info(f"✅ Batch workflow processing completed: {successful} successful, {failed} failed, {errors} errors")
        
        return {
            "batch_results": processed_results,
            "batch_statistics": {
                "total_claims": len(claims_data),
                "successful": successful,
                "failed": failed,
                "errors": errors,
                "success_rate": successful / len(claims_data) if claims_data else 0
            }
        }

    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status"""
        return {
            "workflow_type": "LangGraph Healthcare Workflow",
            "nodes": [
                "data_ingestion",
                "medical_analysis", 
                "risk_assessment",
                "decision_making",
                "human_review",
                "documentation",
                "error_handling"
            ],
            "config": self.workflow_config,
            "status": "ACTIVE"
        }
