"""
State Management
Workflow state handling and persistence for healthcare multi-agent system
"""
import logging
import asyncio
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import json
import pickle
from pathlib import Path
import redis
import sqlite3
from dataclasses import dataclass, asdict
import uuid

logger = logging.getLogger(__name__)

@dataclass
class WorkflowState:
    """Workflow state data structure"""
    state_id: str
    claim_id: str
    current_step: str
    status: str
    created_at: datetime
    updated_at: datetime
    data: Dict[str, Any]
    metadata: Dict[str, Any]

class StateManager:
    """State management for healthcare workflow"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.state_persistence = config.get("state_persistence", True)
        
        # Initialize storage backends
        self.redis_client = None
        self.db_connection = None
        
        if self.state_persistence:
            self._initialize_storage()
        
        # In-memory state cache
        self.state_cache = {}
        
        logger.info("Initialized StateManager")

    def _initialize_storage(self):
        """Initialize storage backends"""
        try:
            # Initialize Redis for fast state access
            redis_url = "redis://localhost:6379/0"
            self.redis_client = redis.from_url(redis_url, decode_responses=True)
            logger.info("✅ Redis connection initialized")
        except Exception as e:
            logger.warning(f"Redis connection failed: {e}")
            self.redis_client = None
        
        try:
            # Initialize SQLite for persistent storage
            db_path = Path("data/workflow_states.db")
            db_path.parent.mkdir(parents=True, exist_ok=True)
            
            self.db_connection = sqlite3.connect(str(db_path))
            self._create_tables()
            logger.info("✅ SQLite database initialized")
        except Exception as e:
            logger.warning(f"SQLite initialization failed: {e}")
            self.db_connection = None

    def _create_tables(self):
        """Create database tables"""
        if not self.db_connection:
            return
        
        cursor = self.db_connection.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS workflow_states (
                state_id TEXT PRIMARY KEY,
                claim_id TEXT NOT NULL,
                current_step TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL,
                data TEXT NOT NULL,
                metadata TEXT NOT NULL
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_claim_id ON workflow_states(claim_id)
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_status ON workflow_states(status)
        """)
        
        self.db_connection.commit()

    async def create_state(self, claim_id: str, initial_data: Dict[str, Any] = None) -> WorkflowState:
        """Create new workflow state"""
        logger.info(f"📝 Creating workflow state for claim: {claim_id}")
        
        state_id = str(uuid.uuid4())
        current_time = datetime.now()
        
        state = WorkflowState(
            state_id=state_id,
            claim_id=claim_id,
            current_step="data_ingestion",
            status="IN_PROGRESS",
            created_at=current_time,
            updated_at=current_time,
            data=initial_data or {},
            metadata={"created_by": "state_manager"}
        )
        
        # Store in cache
        self.state_cache[state_id] = state
        
        # Persist to storage
        if self.state_persistence:
            await self._persist_state(state)
        
        logger.info(f"✅ Workflow state created: {state_id}")
        return state

    async def get_state(self, state_id: str) -> Optional[WorkflowState]:
        """Get workflow state by ID"""
        # Check cache first
        if state_id in self.state_cache:
            return self.state_cache[state_id]
        
        # Load from storage
        if self.state_persistence:
            state = await self._load_state(state_id)
            if state:
                self.state_cache[state_id] = state
            return state
        
        return None

    async def get_state_by_claim(self, claim_id: str) -> Optional[WorkflowState]:
        """Get workflow state by claim ID"""
        # Check cache first
        for state in self.state_cache.values():
            if state.claim_id == claim_id:
                return state
        
        # Load from storage
        if self.state_persistence:
            state = await self._load_state_by_claim(claim_id)
            if state:
                self.state_cache[state.state_id] = state
            return state
        
        return None

    async def update_state(self, state_id: str, updates: Dict[str, Any]) -> Optional[WorkflowState]:
        """Update workflow state"""
        logger.info(f"🔄 Updating workflow state: {state_id}")
        
        # Get current state
        state = await self.get_state(state_id)
        if not state:
            logger.error(f"State not found: {state_id}")
            return None
        
        # Update state
        state.updated_at = datetime.now()
        
        # Update fields
        if "current_step" in updates:
            state.current_step = updates["current_step"]
        
        if "status" in updates:
            state.status = updates["status"]
        
        if "data" in updates:
            state.data.update(updates["data"])
        
        if "metadata" in updates:
            state.metadata.update(updates["metadata"])
        
        # Update cache
        self.state_cache[state_id] = state
        
        # Persist changes
        if self.state_persistence:
            await self._persist_state(state)
        
        logger.info(f"✅ Workflow state updated: {state_id}")
        return state

    async def delete_state(self, state_id: str) -> bool:
        """Delete workflow state"""
        logger.info(f"🗑️ Deleting workflow state: {state_id}")
        
        # Remove from cache
        if state_id in self.state_cache:
            del self.state_cache[state_id]
        
        # Remove from storage
        if self.state_persistence:
            success = await self._delete_state_from_storage(state_id)
            if success:
                logger.info(f"✅ Workflow state deleted: {state_id}")
                return True
        
        return False

    async def list_states(self, status: str = None, limit: int = 100) -> List[WorkflowState]:
        """List workflow states"""
        states = []
        
        # Get from cache first
        for state in self.state_cache.values():
            if status is None or state.status == status:
                states.append(state)
        
        # If we need more or specific status, check storage
        if self.state_persistence and (len(states) < limit or status is not None):
            storage_states = await self._list_states_from_storage(status, limit)
            for state in storage_states:
                if state.state_id not in self.state_cache:
                    self.state_cache[state.state_id] = state
                    states.append(state)
        
        # Sort by updated_at descending
        states.sort(key=lambda x: x.updated_at, reverse=True)
        
        return states[:limit]

    async def _persist_state(self, state: WorkflowState):
        """Persist state to storage backends"""
        # Persist to Redis
        if self.redis_client:
            try:
                state_data = {
                    "state_id": state.state_id,
                    "claim_id": state.claim_id,
                    "current_step": state.current_step,
                    "status": state.status,
                    "created_at": state.created_at.isoformat(),
                    "updated_at": state.updated_at.isoformat(),
                    "data": json.dumps(state.data),
                    "metadata": json.dumps(state.metadata)
                }
                
                self.redis_client.hset(f"workflow_state:{state.state_id}", mapping=state_data)
                self.redis_client.expire(f"workflow_state:{state.state_id}", 3600)  # 1 hour TTL
            except Exception as e:
                logger.warning(f"Redis persistence failed: {e}")
        
        # Persist to SQLite
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO workflow_states 
                    (state_id, claim_id, current_step, status, created_at, updated_at, data, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    state.state_id,
                    state.claim_id,
                    state.current_step,
                    state.status,
                    state.created_at.isoformat(),
                    state.updated_at.isoformat(),
                    json.dumps(state.data),
                    json.dumps(state.metadata)
                ))
                self.db_connection.commit()
            except Exception as e:
                logger.warning(f"SQLite persistence failed: {e}")

    async def _load_state(self, state_id: str) -> Optional[WorkflowState]:
        """Load state from storage"""
        # Try Redis first
        if self.redis_client:
            try:
                state_data = self.redis_client.hgetall(f"workflow_state:{state_id}")
                if state_data:
                    return self._deserialize_state(state_data)
            except Exception as e:
                logger.warning(f"Redis load failed: {e}")
        
        # Try SQLite
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                cursor.execute("""
                    SELECT state_id, claim_id, current_step, status, created_at, updated_at, data, metadata
                    FROM workflow_states WHERE state_id = ?
                """, (state_id,))
                
                row = cursor.fetchone()
                if row:
                    state_data = {
                        "state_id": row[0],
                        "claim_id": row[1],
                        "current_step": row[2],
                        "status": row[3],
                        "created_at": row[4],
                        "updated_at": row[5],
                        "data": row[6],
                        "metadata": row[7]
                    }
                    return self._deserialize_state(state_data)
            except Exception as e:
                logger.warning(f"SQLite load failed: {e}")
        
        return None

    async def _load_state_by_claim(self, claim_id: str) -> Optional[WorkflowState]:
        """Load state by claim ID from storage"""
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                cursor.execute("""
                    SELECT state_id, claim_id, current_step, status, created_at, updated_at, data, metadata
                    FROM workflow_states WHERE claim_id = ? ORDER BY updated_at DESC LIMIT 1
                """, (claim_id,))
                
                row = cursor.fetchone()
                if row:
                    state_data = {
                        "state_id": row[0],
                        "claim_id": row[1],
                        "current_step": row[2],
                        "status": row[3],
                        "created_at": row[4],
                        "updated_at": row[5],
                        "data": row[6],
                        "metadata": row[7]
                    }
                    return self._deserialize_state(state_data)
            except Exception as e:
                logger.warning(f"SQLite load by claim failed: {e}")
        
        return None

    async def _list_states_from_storage(self, status: str = None, limit: int = 100) -> List[WorkflowState]:
        """List states from storage"""
        states = []
        
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                
                if status:
                    cursor.execute("""
                        SELECT state_id, claim_id, current_step, status, created_at, updated_at, data, metadata
                        FROM workflow_states WHERE status = ? ORDER BY updated_at DESC LIMIT ?
                    """, (status, limit))
                else:
                    cursor.execute("""
                        SELECT state_id, claim_id, current_step, status, created_at, updated_at, data, metadata
                        FROM workflow_states ORDER BY updated_at DESC LIMIT ?
                    """, (limit,))
                
                rows = cursor.fetchall()
                for row in rows:
                    state_data = {
                        "state_id": row[0],
                        "claim_id": row[1],
                        "current_step": row[2],
                        "status": row[3],
                        "created_at": row[4],
                        "updated_at": row[5],
                        "data": row[6],
                        "metadata": row[7]
                    }
                    state = self._deserialize_state(state_data)
                    if state:
                        states.append(state)
            except Exception as e:
                logger.warning(f"SQLite list failed: {e}")
        
        return states

    async def _delete_state_from_storage(self, state_id: str) -> bool:
        """Delete state from storage"""
        success = True
        
        # Delete from Redis
        if self.redis_client:
            try:
                self.redis_client.delete(f"workflow_state:{state_id}")
            except Exception as e:
                logger.warning(f"Redis delete failed: {e}")
                success = False
        
        # Delete from SQLite
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                cursor.execute("DELETE FROM workflow_states WHERE state_id = ?", (state_id,))
                self.db_connection.commit()
            except Exception as e:
                logger.warning(f"SQLite delete failed: {e}")
                success = False
        
        return success

    def _deserialize_state(self, state_data: Dict[str, str]) -> Optional[WorkflowState]:
        """Deserialize state data"""
        try:
            return WorkflowState(
                state_id=state_data["state_id"],
                claim_id=state_data["claim_id"],
                current_step=state_data["current_step"],
                status=state_data["status"],
                created_at=datetime.fromisoformat(state_data["created_at"]),
                updated_at=datetime.fromisoformat(state_data["updated_at"]),
                data=json.loads(state_data["data"]),
                metadata=json.loads(state_data["metadata"])
            )
        except Exception as e:
            logger.error(f"State deserialization failed: {e}")
            return None

    async def cleanup_old_states(self, days_old: int = 30):
        """Cleanup old completed states"""
        logger.info(f"🧹 Cleaning up states older than {days_old} days")
        
        cutoff_date = datetime.now() - timedelta(days=days_old)
        
        if self.db_connection:
            try:
                cursor = self.db_connection.cursor()
                cursor.execute("""
                    DELETE FROM workflow_states 
                    WHERE status IN ('COMPLETED', 'FAILED', 'CANCELLED') 
                    AND updated_at < ?
                """, (cutoff_date.isoformat(),))
                
                deleted_count = cursor.rowcount
                self.db_connection.commit()
                
                logger.info(f"✅ Cleaned up {deleted_count} old states")
            except Exception as e:
                logger.error(f"Cleanup failed: {e}")

    def get_state_statistics(self) -> Dict[str, Any]:
        """Get state management statistics"""
        total_states = len(self.state_cache)
        
        status_counts = {}
        for state in self.state_cache.values():
            status_counts[state.status] = status_counts.get(state.status, 0) + 1
        
        return {
            "total_states": total_states,
            "status_distribution": status_counts,
            "storage_backends": {
                "redis": self.redis_client is not None,
                "sqlite": self.db_connection is not None,
                "cache": True
            },
            "persistence_enabled": self.state_persistence
        }
