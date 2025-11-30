"""
Vector Store using ChromaDB
Stores conversation data with semantic search capabilities.
"""
import asyncio
import uuid
from datetime import datetime
from typing import Optional
from pathlib import Path

from config import settings


class VectorStore:
    """
    ChromaDB-based vector store for conversation storage.
    
    Features:
    - Semantic search across conversations
    - Automatic embedding generation
    - Persistent storage
    - Metadata filtering
    """
    
    def __init__(self):
        self.persist_directory = Path(settings.chroma_persist_directory)
        self.collection_name = settings.chroma_collection_name
        self._client = None
        self._collection = None
        self._initialized = False
        
    async def _ensure_initialized(self):
        """Lazy initialization of ChromaDB."""
        if self._initialized:
            return
        
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            
            # Create persist directory
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            
            # Initialize client with persistence
            self._client = chromadb.Client(ChromaSettings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=str(self.persist_directory),
                anonymized_telemetry=False
            ))
            
            # Get or create collection
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Chain-of-thought conversation storage"}
            )
            
            self._initialized = True
            print(f"📦 ChromaDB initialized at {self.persist_directory}")
            
        except ImportError:
            print("⚠️ ChromaDB not installed. Using in-memory fallback.")
            self._use_fallback()
        except Exception as e:
            print(f"⚠️ ChromaDB error: {e}. Using in-memory fallback.")
            self._use_fallback()
    
    def _use_fallback(self):
        """Use in-memory fallback when ChromaDB is unavailable."""
        self._fallback_store = []
        self._initialized = True
    
    async def add(
        self,
        text: str,
        conversation_id: str,
        message_id: Optional[str] = None,
        role: str = "user",
        metadata: Optional[dict] = None
    ) -> str:
        """
        Add a message to the vector store.
        
        Args:
            text: Message content
            conversation_id: ID of the conversation
            message_id: Unique message ID (generated if not provided)
            role: Message role (user, assistant, system)
            metadata: Additional metadata
            
        Returns:
            Message ID
        """
        await self._ensure_initialized()
        
        message_id = message_id or str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        
        full_metadata = {
            "conversation_id": conversation_id,
            "role": role,
            "timestamp": timestamp,
            **(metadata or {})
        }
        
        if self._collection is not None:
            # Use ChromaDB
            await asyncio.to_thread(
                self._collection.add,
                documents=[text],
                ids=[message_id],
                metadatas=[full_metadata]
            )
        else:
            # Use fallback
            self._fallback_store.append({
                "id": message_id,
                "text": text,
                "metadata": full_metadata
            })
        
        return message_id
    
    async def search(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        limit: int = 10,
        min_score: float = 0.0
    ) -> list[dict]:
        """
        Search for similar messages.
        
        Args:
            query: Search query
            conversation_id: Filter by conversation (optional)
            limit: Maximum results
            min_score: Minimum similarity score
            
        Returns:
            List of matching messages with scores
        """
        await self._ensure_initialized()
        
        if self._collection is not None:
            # Build filter
            where_filter = None
            if conversation_id:
                where_filter = {"conversation_id": conversation_id}
            
            # Search ChromaDB
            results = await asyncio.to_thread(
                self._collection.query,
                query_texts=[query],
                n_results=limit,
                where=where_filter
            )
            
            # Format results
            formatted = []
            if results and results.get("documents"):
                for i, doc in enumerate(results["documents"][0]):
                    score = 1 - results["distances"][0][i] if results.get("distances") else 1.0
                    if score >= min_score:
                        formatted.append({
                            "id": results["ids"][0][i],
                            "text": doc,
                            "score": score,
                            "metadata": results["metadatas"][0][i] if results.get("metadatas") else {}
                        })
            
            return formatted
        else:
            # Fallback search (simple text matching)
            query_lower = query.lower()
            results = []
            
            for item in self._fallback_store:
                if conversation_id and item["metadata"].get("conversation_id") != conversation_id:
                    continue
                
                # Simple relevance score
                text_lower = item["text"].lower()
                if query_lower in text_lower:
                    score = len(query_lower) / len(text_lower)
                    results.append({
                        "id": item["id"],
                        "text": item["text"],
                        "score": score,
                        "metadata": item["metadata"]
                    })
            
            results.sort(key=lambda x: x["score"], reverse=True)
            return results[:limit]
    
    async def get_by_conversation(
        self,
        conversation_id: str,
        limit: int = 100
    ) -> list[dict]:
        """Get all messages for a conversation."""
        await self._ensure_initialized()
        
        if self._collection is not None:
            results = await asyncio.to_thread(
                self._collection.get,
                where={"conversation_id": conversation_id},
                limit=limit
            )
            
            messages = []
            if results and results.get("documents"):
                for i, doc in enumerate(results["documents"]):
                    messages.append({
                        "id": results["ids"][i],
                        "text": doc,
                        "metadata": results["metadatas"][i] if results.get("metadatas") else {}
                    })
            
            # Sort by timestamp
            messages.sort(key=lambda x: x["metadata"].get("timestamp", ""))
            return messages
        else:
            return [
                {"id": item["id"], "text": item["text"], "metadata": item["metadata"]}
                for item in self._fallback_store
                if item["metadata"].get("conversation_id") == conversation_id
            ]
    
    async def delete_conversation(self, conversation_id: str) -> bool:
        """Delete all messages for a conversation."""
        await self._ensure_initialized()
        
        if self._collection is not None:
            try:
                # Get all IDs for this conversation
                results = await asyncio.to_thread(
                    self._collection.get,
                    where={"conversation_id": conversation_id}
                )
                
                if results and results.get("ids"):
                    await asyncio.to_thread(
                        self._collection.delete,
                        ids=results["ids"]
                    )
                return True
            except Exception:
                return False
        else:
            self._fallback_store = [
                item for item in self._fallback_store
                if item["metadata"].get("conversation_id") != conversation_id
            ]
            return True
    
    async def get_stats(self) -> dict:
        """Get storage statistics."""
        await self._ensure_initialized()
        
        if self._collection is not None:
            count = self._collection.count()
            return {
                "total_messages": count,
                "storage_type": "chromadb",
                "persist_directory": str(self.persist_directory)
            }
        else:
            return {
                "total_messages": len(self._fallback_store),
                "storage_type": "in-memory"
            }
