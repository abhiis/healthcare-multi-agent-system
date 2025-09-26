"""
Human-in-the-Loop Agent
Handles human escalation, approval workflows, and expert consultation
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
from enum import Enum
import json

logger = logging.getLogger(__name__)

class EscalationType(Enum):
    """Escalation types"""
    MEDICAL_REVIEW = "MEDICAL_REVIEW"
    FINANCIAL_REVIEW = "FINANCIAL_REVIEW"
    FRAUD_INVESTIGATION = "FRAUD_INVESTIGATION"
    POLICY_REVIEW = "POLICY_REVIEW"
    COMPLEX_CASE = "COMPLEX_CASE"

class ReviewStatus(Enum):
    """Review status"""
    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    REQUIRES_MORE_INFO = "REQUIRES_MORE_INFO"

@dataclass
class HumanReview:
    """Human review data structure"""
    review_id: str
    claim_id: str
    escalation_type: EscalationType
    priority: str
    assigned_reviewer: str
    status: ReviewStatus
    created_at: datetime
    due_date: datetime
    review_notes: List[str]
    decision: Optional[str]
    confidence: float

class HumanLoopAgent:
    """Human-in-the-loop agent for healthcare claims"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model = config.get("model", "gpt-4")
        self.temperature = config.get("temperature", 0.3)
        self.max_tokens = config.get("max_tokens", 1500)
        self.escalation_threshold = config.get("escalation_threshold", 0.8)
        
        # Human review system
        self.review_queue = []
        self.active_reviews = {}
        self.review_history = []
        
        # Reviewer assignments
        self.reviewers = self._initialize_reviewers()
        self.escalation_rules = self._load_escalation_rules()
        
        logger.info("Initialized HumanLoopAgent")

    def _initialize_reviewers(self) -> Dict[str, Dict[str, Any]]:
        """Initialize reviewer assignments"""
        return {
            "medical_reviewer": {
                "name": "Dr. Sarah Johnson",
                "specialty": "Internal Medicine",
                "experience_years": 15,
                "availability": "business_hours",
                "max_cases_per_day": 20
            },
            "financial_reviewer": {
                "name": "John Smith",
                "specialty": "Healthcare Finance",
                "experience_years": 10,
                "availability": "business_hours",
                "max_cases_per_day": 30
            },
            "fraud_investigator": {
                "name": "Lisa Chen",
                "specialty": "Fraud Investigation",
                "experience_years": 8,
                "availability": "24/7",
                "max_cases_per_day": 15
            },
            "policy_reviewer": {
                "name": "Michael Brown",
                "specialty": "Healthcare Policy",
                "experience_years": 12,
                "availability": "business_hours",
                "max_cases_per_day": 25
            }
        }

    def _load_escalation_rules(self) -> Dict[str, Any]:
        """Load escalation rules"""
        return {
            "escalation_triggers": {
                "high_fraud_risk": {
                    "threshold": 0.7,
                    "escalation_type": EscalationType.FRAUD_INVESTIGATION,
                    "priority": "HIGH",
                    "due_hours": 4
                },
                "medical_complexity": {
                    "threshold": 0.8,
                    "escalation_type": EscalationType.MEDICAL_REVIEW,
                    "priority": "MEDIUM",
                    "due_hours": 24
                },
                "high_cost": {
                    "threshold": 10000,
                    "escalation_type": EscalationType.FINANCIAL_REVIEW,
                    "priority": "MEDIUM",
                    "due_hours": 48
                },
                "policy_ambiguity": {
                    "threshold": 0.6,
                    "escalation_type": EscalationType.POLICY_REVIEW,
                    "priority": "LOW",
                    "due_hours": 72
                }
            },
            "auto_approval_rules": {
                "low_risk_approval": {
                    "max_amount": 1000,
                    "max_risk_score": 0.3,
                    "confidence_threshold": 0.9
                }
            }
        }

    async def escalate_for_review(self, decision_result: Dict[str, Any], 
                                 claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Escalate claim for human review"""
        logger.info(f"👤 Escalating claim for human review: {claim_data.get('claim_id', 'Unknown')}")
        
        try:
            # Step 1: Determine escalation type and priority
            escalation_info = await self._determine_escalation(decision_result, claim_data)
            
            # Step 2: Check if auto-approval is possible
            auto_approval = await self._check_auto_approval(claim_data, decision_result)
            if auto_approval["can_auto_approve"]:
                return await self._process_auto_approval(claim_data, decision_result, auto_approval)
            
            # Step 3: Create human review request
            review_request = await self._create_review_request(claim_data, decision_result, escalation_info)
            
            # Step 4: Assign reviewer
            assigned_reviewer = await self._assign_reviewer(escalation_info)
            
            # Step 5: Add to review queue
            await self._add_to_review_queue(review_request, assigned_reviewer)
            
            # Step 6: Simulate human review (for demo purposes)
            human_decision = await self._simulate_human_review(review_request, assigned_reviewer)
            
            logger.info(f"✅ Human review completed: {human_decision['decision']}")
            
            return {
                "review_timestamp": datetime.now().isoformat(),
                "escalation_type": escalation_info["escalation_type"].value,
                "priority": escalation_info["priority"],
                "assigned_reviewer": assigned_reviewer,
                "human_decision": human_decision["decision"],
                "human_confidence": human_decision["confidence"],
                "review_notes": human_decision["notes"],
                "processing_time": human_decision["processing_time"],
                "final_decision": human_decision["final_decision"]
            }
            
        except Exception as e:
            logger.error(f"❌ Human escalation failed: {e}")
            return {
                "review_timestamp": datetime.now().isoformat(),
                "error": str(e),
                "human_decision": "ERROR",
                "final_decision": "PENDING"
            }

    async def _determine_escalation(self, decision_result: Dict[str, Any], 
                                   claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """Determine escalation type and priority"""
        logger.info("🔍 Determining escalation requirements...")
        
        escalation_type = None
        priority = "LOW"
        due_hours = 72
        
        # Check fraud risk
        if decision_result.get("decision_components", {}).get("risk_decision", {}).get("fraud_risk", 0) > 0.7:
            escalation_type = EscalationType.FRAUD_INVESTIGATION
            priority = "HIGH"
            due_hours = 4
        
        # Check medical complexity
        elif decision_result.get("decision_components", {}).get("medical_decision", {}).get("confidence", 1.0) < 0.3:
            escalation_type = EscalationType.MEDICAL_REVIEW
            priority = "MEDIUM"
            due_hours = 24
        
        # Check high cost
        elif claim_data.get("total_amount", 0) > 10000:
            escalation_type = EscalationType.FINANCIAL_REVIEW
            priority = "MEDIUM"
            due_hours = 48
        
        # Check policy ambiguity
        elif decision_result.get("decision_components", {}).get("coverage_decision", {}).get("confidence", 1.0) < 0.6:
            escalation_type = EscalationType.POLICY_REVIEW
            priority = "LOW"
            due_hours = 72
        
        # Default to complex case
        else:
            escalation_type = EscalationType.COMPLEX_CASE
            priority = "MEDIUM"
            due_hours = 48
        
        return {
            "escalation_type": escalation_type,
            "priority": priority,
            "due_hours": due_hours,
            "escalation_reason": f"Escalated for {escalation_type.value} due to {priority} priority"
        }

    async def _check_auto_approval(self, claim_data: Dict[str, Any], 
                                  decision_result: Dict[str, Any]) -> Dict[str, Any]:
        """Check if claim can be auto-approved"""
        logger.info("🤖 Checking auto-approval eligibility...")
        
        auto_approval_rules = self.escalation_rules["auto_approval_rules"]["low_risk_approval"]
        
        # Check amount threshold
        amount_ok = claim_data.get("total_amount", 0) <= auto_approval_rules["max_amount"]
        
        # Check risk score
        risk_score = decision_result.get("decision_components", {}).get("risk_decision", {}).get("overall_risk", 1.0)
        risk_ok = risk_score <= auto_approval_rules["max_risk_score"]
        
        # Check confidence
        confidence = decision_result.get("confidence", 0.0)
        confidence_ok = confidence >= auto_approval_rules["confidence_threshold"]
        
        can_auto_approve = amount_ok and risk_ok and confidence_ok
        
        return {
            "can_auto_approve": can_auto_approve,
            "amount_ok": amount_ok,
            "risk_ok": risk_ok,
            "confidence_ok": confidence_ok,
            "auto_approval_reason": "Meets all auto-approval criteria" if can_auto_approve else "Does not meet auto-approval criteria"
        }

    async def _process_auto_approval(self, claim_data: Dict[str, Any], 
                                    decision_result: Dict[str, Any], 
                                    auto_approval: Dict[str, Any]) -> Dict[str, Any]:
        """Process auto-approval"""
        logger.info("✅ Processing auto-approval...")
        
        return {
            "review_timestamp": datetime.now().isoformat(),
            "escalation_type": "AUTO_APPROVAL",
            "priority": "AUTO",
            "assigned_reviewer": "SYSTEM",
            "human_decision": "APPROVED",
            "human_confidence": 0.95,
            "review_notes": [auto_approval["auto_approval_reason"]],
            "processing_time": 0.1,
            "final_decision": "APPROVED"
        }

    async def _create_review_request(self, claim_data: Dict[str, Any], 
                                    decision_result: Dict[str, Any], 
                                    escalation_info: Dict[str, Any]) -> HumanReview:
        """Create human review request"""
        logger.info("📋 Creating review request...")
        
        review_id = f"REV{datetime.now().strftime('%Y%m%d%H%M%S')}"
        due_date = datetime.now() + timedelta(hours=escalation_info["due_hours"])
        
        review_request = HumanReview(
            review_id=review_id,
            claim_id=claim_data.get("claim_id", "UNKNOWN"),
            escalation_type=escalation_info["escalation_type"],
            priority=escalation_info["priority"],
            assigned_reviewer="",  # Will be assigned later
            status=ReviewStatus.PENDING,
            created_at=datetime.now(),
            due_date=due_date,
            review_notes=[],
            decision=None,
            confidence=0.0
        )
        
        return review_request

    async def _assign_reviewer(self, escalation_info: Dict[str, Any]) -> str:
        """Assign appropriate reviewer"""
        logger.info("👥 Assigning reviewer...")
        
        escalation_type = escalation_info["escalation_type"]
        
        if escalation_type == EscalationType.MEDICAL_REVIEW:
            return "medical_reviewer"
        elif escalation_type == EscalationType.FINANCIAL_REVIEW:
            return "financial_reviewer"
        elif escalation_type == EscalationType.FRAUD_INVESTIGATION:
            return "fraud_investigator"
        elif escalation_type == EscalationType.POLICY_REVIEW:
            return "policy_reviewer"
        else:
            return "medical_reviewer"  # Default

    async def _add_to_review_queue(self, review_request: HumanReview, assigned_reviewer: str):
        """Add review request to queue"""
        logger.info(f"📥 Adding to review queue for {assigned_reviewer}...")
        
        review_request.assigned_reviewer = assigned_reviewer
        review_request.status = ReviewStatus.IN_PROGRESS
        
        self.review_queue.append(review_request)
        self.active_reviews[review_request.review_id] = review_request

    async def _simulate_human_review(self, review_request: HumanReview, 
                                    assigned_reviewer: str) -> Dict[str, Any]:
        """Simulate human review process"""
        logger.info(f"👤 Simulating human review by {assigned_reviewer}...")
        
        start_time = datetime.now()
        
        # Simulate review time based on complexity
        review_time = self._calculate_review_time(review_request)
        await asyncio.sleep(review_time)  # Simulate processing time
        
        # Simulate human decision
        human_decision = await self._simulate_human_decision(review_request, assigned_reviewer)
        
        # Update review status
        review_request.status = ReviewStatus.APPROVED if human_decision["decision"] == "APPROVED" else ReviewStatus.REJECTED
        review_request.decision = human_decision["decision"]
        review_request.confidence = human_decision["confidence"]
        review_request.review_notes = human_decision["notes"]
        
        # Move to history
        self.review_history.append(review_request)
        if review_request.review_id in self.active_reviews:
            del self.active_reviews[review_request.review_id]
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return {
            "decision": human_decision["decision"],
            "confidence": human_decision["confidence"],
            "notes": human_decision["notes"],
            "processing_time": processing_time,
            "final_decision": human_decision["decision"]
        }

    def _calculate_review_time(self, review_request: HumanReview) -> float:
        """Calculate review time based on complexity"""
        base_time = 0.1  # Base simulation time
        
        if review_request.priority == "HIGH":
            return base_time * 0.5  # Faster for high priority
        elif review_request.priority == "MEDIUM":
            return base_time * 1.0  # Normal time
        else:
            return base_time * 1.5  # Slower for low priority

    async def _simulate_human_decision(self, review_request: HumanReview, 
                                      assigned_reviewer: str) -> Dict[str, Any]:
        """Simulate human decision making"""
        logger.info(f"🤔 Simulating human decision by {assigned_reviewer}...")
        
        # Simulate decision based on reviewer expertise
        if assigned_reviewer == "fraud_investigator":
            # Fraud investigators are more likely to reject
            decision = "REJECTED" if np.random.random() < 0.6 else "APPROVED"
            confidence = 0.85
            notes = ["Fraud investigation completed", "No suspicious patterns detected" if decision == "APPROVED" else "Suspicious patterns identified"]
        
        elif assigned_reviewer == "medical_reviewer":
            # Medical reviewers are more likely to approve
            decision = "APPROVED" if np.random.random() < 0.7 else "REJECTED"
            confidence = 0.90
            notes = ["Medical review completed", "Treatment appropriate" if decision == "APPROVED" else "Treatment not medically necessary"]
        
        elif assigned_reviewer == "financial_reviewer":
            # Financial reviewers are balanced
            decision = "APPROVED" if np.random.random() < 0.6 else "REJECTED"
            confidence = 0.80
            notes = ["Financial review completed", "Costs reasonable" if decision == "APPROVED" else "Costs excessive"]
        
        else:  # policy_reviewer
            # Policy reviewers are more likely to approve
            decision = "APPROVED" if np.random.random() < 0.8 else "REJECTED"
            confidence = 0.75
            notes = ["Policy review completed", "Coverage appropriate" if decision == "APPROVED" else "Coverage not applicable"]
        
        return {
            "decision": decision,
            "confidence": confidence,
            "notes": notes
        }

    async def get_review_status(self, claim_id: str) -> Dict[str, Any]:
        """Get review status for a claim"""
        logger.info(f"📊 Getting review status for claim: {claim_id}")
        
        # Check active reviews
        for review in self.active_reviews.values():
            if review.claim_id == claim_id:
                return {
                    "status": review.status.value,
                    "assigned_reviewer": review.assigned_reviewer,
                    "priority": review.priority,
                    "created_at": review.created_at.isoformat(),
                    "due_date": review.due_date.isoformat(),
                    "escalation_type": review.escalation_type.value
                }
        
        # Check review history
        for review in self.review_history:
            if review.claim_id == claim_id:
                return {
                    "status": "COMPLETED",
                    "assigned_reviewer": review.assigned_reviewer,
                    "priority": review.priority,
                    "created_at": review.created_at.isoformat(),
                    "completed_at": review.due_date.isoformat(),
                    "decision": review.decision,
                    "confidence": review.confidence,
                    "escalation_type": review.escalation_type.value
                }
        
        return {
            "status": "NOT_FOUND",
            "message": f"No review found for claim {claim_id}"
        }

    async def get_review_queue_status(self) -> Dict[str, Any]:
        """Get overall review queue status"""
        logger.info("📊 Getting review queue status...")
        
        queue_stats = {
            "total_pending": len(self.review_queue),
            "total_active": len(self.active_reviews),
            "total_completed": len(self.review_history),
            "by_priority": {
                "HIGH": 0,
                "MEDIUM": 0,
                "LOW": 0
            },
            "by_reviewer": {
                "medical_reviewer": 0,
                "financial_reviewer": 0,
                "fraud_investigator": 0,
                "policy_reviewer": 0
            }
        }
        
        # Count by priority
        for review in self.active_reviews.values():
            queue_stats["by_priority"][review.priority] += 1
            queue_stats["by_reviewer"][review.assigned_reviewer] += 1
        
        return queue_stats

    async def process_batch_reviews(self, claims_data: List[Dict[str, Any]], 
                                   decision_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process multiple claims for human review"""
        logger.info(f"📦 Processing batch of {len(claims_data)} claims for human review...")
        
        results = []
        for claim_data, decision_result in zip(claims_data, decision_results):
            result = await self.escalate_for_review(decision_result, claim_data)
            results.append(result)
        
        # Calculate batch statistics
        approved = sum(1 for r in results if r.get("human_decision") == "APPROVED")
        rejected = sum(1 for r in results if r.get("human_decision") == "REJECTED")
        auto_approved = sum(1 for r in results if r.get("escalation_type") == "AUTO_APPROVAL")
        
        logger.info(f"✅ Batch review completed: {approved} approved, {rejected} rejected, {auto_approved} auto-approved")
        
        return {
            "results": results,
            "batch_statistics": {
                "total_claims": len(claims_data),
                "approved": approved,
                "rejected": rejected,
                "auto_approved": auto_approved,
                "human_review_rate": (len(claims_data) - auto_approved) / len(claims_data) if claims_data else 0
            }
        }

