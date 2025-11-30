"""
Conversation Manager
High-level interface for managing conversations with vector storage.
"""
import asyncio
import json
import uuid
from datetime import datetime
from typing import Optional
from pathlib import Path

from .vector_store import VectorStore


class ConversationManager:
    """
    Manages conversations with vector-backed storage.
    
    Features:
    - Create, read, update, delete conversations
    - Attach codebase context to conversations
    - Message history with vector search
    - Metadata and analytics
    """
    
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self._conversations_file = Path("data/conversations.json")
        self._conversations: dict = {}
        self._loaded = False
    
    async def _ensure_loaded(self):
        """Load conversation metadata from disk."""
        if self._loaded:
            return
        
        self._conversations_file.parent.mkdir(parents=True, exist_ok=True)
        
        if self._conversations_file.exists():
            try:
                content = await asyncio.to_thread(
                    self._conversations_file.read_text
                )
                self._conversations = json.loads(content)
            except Exception:
                self._conversations = {}
        
        self._loaded = True
    
    async def _save(self):
        """Save conversation metadata to disk."""
        await asyncio.to_thread(
            self._conversations_file.write_text,
            json.dumps(self._conversations, indent=2)
        )
    
    async def create(
        self,
        title: Optional[str] = None,
        codebase_path: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> dict:
        """
        Create a new conversation.
        
        Args:
            title: Conversation title
            codebase_path: Path to attached codebase
            metadata: Additional metadata
            
        Returns:
            Conversation object
        """
        await self._ensure_loaded()
        
        conversation_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        
        conversation = {
            "id": conversation_id,
            "title": title or f"Conversation {len(self._conversations) + 1}",
            "created_at": timestamp,
            "updated_at": timestamp,
            "codebase_path": codebase_path,
            "message_count": 0,
            "metadata": metadata or {}
        }
        
        self._conversations[conversation_id] = conversation
        await self._save()
        
        return conversation
    
    async def get(self, conversation_id: str) -> Optional[dict]:
        """
        Get a conversation with its message history.
        
        Args:
            conversation_id: Conversation ID
            
        Returns:
            Conversation with messages or None
        """
        await self._ensure_loaded()
        
        if conversation_id not in self._conversations:
            return None
        
        conversation = self._conversations[conversation_id].copy()
        
        # Get messages from vector store
        messages_raw = await self.vector_store.get_by_conversation(conversation_id)
        
        # Format messages
        messages = []
        for msg in messages_raw:
            messages.append({
                "id": msg["id"],
                "role": msg["metadata"].get("role", "user"),
                "content": msg["text"],
                "timestamp": msg["metadata"].get("timestamp", ""),
                "metadata": {
                    k: v for k, v in msg["metadata"].items()
                    if k not in ["conversation_id", "role", "timestamp"]
                }
            })
        
        conversation["messages"] = messages
        return conversation
    
    async def list_all(self) -> list[dict]:
        """List all conversations (without full message history)."""
        await self._ensure_loaded()
        
        conversations = list(self._conversations.values())
        conversations.sort(key=lambda x: x.get("updated_at", ""), reverse=True)
        return conversations
    
    async def delete(self, conversation_id: str) -> bool:
        """Delete a conversation and its messages."""
        await self._ensure_loaded()
        
        if conversation_id not in self._conversations:
            return False
        
        # Delete from vector store
        await self.vector_store.delete_conversation(conversation_id)
        
        # Delete metadata
        del self._conversations[conversation_id]
        await self._save()
        
        return True
    
    async def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None
    ) -> str:
        """
        Add a message to a conversation.
        
        Args:
            conversation_id: Conversation ID
            role: Message role (user, assistant, system)
            content: Message content
            metadata: Additional metadata
            
        Returns:
            Message ID
        """
        await self._ensure_loaded()
        
        # Create conversation if it doesn't exist
        if conversation_id not in self._conversations:
            await self.create()
            self._conversations[conversation_id] = {
                "id": conversation_id,
                "title": f"Conversation {len(self._conversations) + 1}",
                "created_at": datetime.utcnow().isoformat(),
                "updated_at": datetime.utcnow().isoformat(),
                "codebase_path": None,
                "message_count": 0,
                "metadata": {}
            }
        
        # Add to vector store
        message_id = await self.vector_store.add(
            text=content,
            conversation_id=conversation_id,
            role=role,
            metadata=metadata
        )
        
        # Update conversation metadata
        self._conversations[conversation_id]["updated_at"] = datetime.utcnow().isoformat()
        self._conversations[conversation_id]["message_count"] += 1
        
        # Update title from first user message if default
        if role == "user" and self._conversations[conversation_id]["title"].startswith("Conversation "):
            self._conversations[conversation_id]["title"] = content[:50] + ("..." if len(content) > 50 else "")
        
        await self._save()
        
        return message_id
    
    async def attach_codebase(
        self,
        conversation_id: str,
        codebase_path: str
    ) -> bool:
        """
        Attach a codebase path to a conversation.
        
        Args:
            conversation_id: Conversation ID
            codebase_path: Path to the codebase
            
        Returns:
            Success status
        """
        await self._ensure_loaded()
        
        if conversation_id not in self._conversations:
            return False
        
        self._conversations[conversation_id]["codebase_path"] = codebase_path
        self._conversations[conversation_id]["updated_at"] = datetime.utcnow().isoformat()
        await self._save()
        
        return True
    
    async def search(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        limit: int = 10
    ) -> list[dict]:
        """
        Search across conversations.
        
        Args:
            query: Search query
            conversation_id: Filter by conversation
            limit: Maximum results
            
        Returns:
            Search results with relevance scores
        """
        return await self.vector_store.search(
            query=query,
            conversation_id=conversation_id,
            limit=limit
        )
    
    async def get_context(
        self,
        conversation_id: str,
        query: str,
        max_messages: int = 10
    ) -> str:
        """
        Get relevant context from a conversation for a query.
        
        Args:
            conversation_id: Conversation ID
            query: Query to find relevant context
            max_messages: Maximum messages to include
            
        Returns:
            Formatted context string
        """
        # Get recent messages
        conversation = await self.get(conversation_id)
        if not conversation:
            return ""
        
        messages = conversation.get("messages", [])[-max_messages:]
        
        # Get semantically similar messages
        similar = await self.search(query, conversation_id, max_messages)
        
        # Combine and deduplicate
        all_message_ids = set()
        context_parts = []
        
        for msg in messages:
            if msg["id"] not in all_message_ids:
                all_message_ids.add(msg["id"])
                context_parts.append(f"{msg['role']}: {msg['content']}")
        
        for result in similar:
            if result["id"] not in all_message_ids:
                all_message_ids.add(result["id"])
                role = result["metadata"].get("role", "unknown")
                context_parts.append(f"[Relevant] {role}: {result['text']}")
        
        return "\n".join(context_parts)
