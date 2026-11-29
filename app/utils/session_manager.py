import uuid
import time
from typing import Dict, Any, Optional, List
import pandas as pd
from app.config import settings

class DatasetSession:
    def __init__(self, dataset_id: str, name: str, file_format: str, df: pd.DataFrame):
        self.dataset_id = dataset_id
        self.name = name
        self.file_format = file_format
        self.created_at = time.time()
        self.updated_at = time.time()
        
        # Store original and active dataframes
        self.original_df = df.copy()
        self.active_df = df.copy()
        
        # History stack for undo: list of (action_name, df_copy, details)
        self.history: List[Dict[str, Any]] = []
        
        # Stored trained models: model_id -> dict(model, metadata, eval_results)
        self.models: Dict[str, Any] = {}
        
        # Stored hypothesis test results: test_id -> test_result_dict
        self.hypothesis_results: Dict[str, Any] = {}

    def is_expired(self, ttl_minutes: int) -> bool:
        return (time.time() - self.updated_at) > (ttl_minutes * 60)

    def touch(self):
        self.updated_at = time.time()

    def record_action(self, action_type: str, details: Dict[str, Any], previous_df: pd.DataFrame):
        self.history.append({
            "action_id": str(uuid.uuid4()),
            "action_type": action_type,
            "timestamp": time.time(),
            "details": details,
            "df_snapshot": previous_df.copy()
        })
        self.touch()

    def undo(self) -> Optional[Dict[str, Any]]:
        if not self.history:
            return None
        last_action = self.history.pop()
        self.active_df = last_action["df_snapshot"]
        self.touch()
        return last_action

    def reset_to_original(self):
        self.history.clear()
        self.active_df = self.original_df.copy()
        self.touch()

class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, DatasetSession] = {}

    def cleanup_expired(self):
        expired = [sid for sid, s in self.sessions.items() if s.is_expired(settings.SESSION_TTL_MINUTES)]
        for sid in expired:
            del self.sessions[sid]

    def create_session(self, name: str, file_format: str, df: pd.DataFrame) -> DatasetSession:
        self.cleanup_expired()
        dataset_id = str(uuid.uuid4())
        session = DatasetSession(dataset_id=dataset_id, name=name, file_format=file_format, df=df)
        self.sessions[dataset_id] = session
        return session

    def get_session(self, dataset_id: str) -> Optional[DatasetSession]:
        self.cleanup_expired()
        session = self.sessions.get(dataset_id)
        if session:
            session.touch()
        return session

    def delete_session(self, dataset_id: str) -> bool:
        if dataset_id in self.sessions:
            del self.sessions[dataset_id]
            return True
        return False

session_manager = SessionManager()
