"""
Chain-of-Thought Web UI - Main Application
Multi-agent AI Council: Gemini (research) + Ollama (code) + Grok (reasoning)
"""
import asyncio
import json
import uuid
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agents.orchestrator import AgentOrchestrator
from agents.gemini_research import GeminiResearchAgent
from agents.ollama_code import OllamaCodeAgent
from agents.grok_reasoning import GrokReasoningAgent
from storage.vector_store import VectorStore
from storage.conversation import ConversationManager
from config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources."""
    # Initialize components
    app.state.vector_store = VectorStore()
    app.state.conversation_manager = ConversationManager(app.state.vector_store)
    app.state.gemini_agent = GeminiResearchAgent()
    app.state.ollama_agent = OllamaCodeAgent()
    app.state.grok_agent = GrokReasoningAgent()
    app.state.orchestrator = AgentOrchestrator(
        gemini_agent=app.state.gemini_agent,
        ollama_agent=app.state.ollama_agent,
        grok_agent=app.state.grok_agent,
        conversation_manager=app.state.conversation_manager
    )
    app.state.active_connections: dict[str, WebSocket] = {}
    
    print("🚀 Chain-of-Thought Council Initialized (Gemini + Ollama + Grok)")
    yield
    
    # Cleanup
    print("👋 Shutting down...")


app = FastAPI(
    title="Chain-of-Thought Agent System",
    description="AutoGPT-style AI Council with Gemini (research), Ollama (code), and Grok (reasoning)",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Request/Response Models
# ============================================================================

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    codebase_path: Optional[str] = None
    include_codebase_context: bool = True


class ConversationCreate(BaseModel):
    title: Optional[str] = None
    codebase_path: Optional[str] = None


class CodebaseAttach(BaseModel):
    conversation_id: str
    codebase_path: str


# ============================================================================
# REST API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Serve the main UI."""
    return FileResponse("frontend/index.html")


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "agents": {
            "gemini": app.state.gemini_agent.is_available(),
            "ollama": app.state.ollama_agent.is_available(),
            "grok": app.state.grok_agent.is_available()
        }
    }


@app.post("/api/conversations")
async def create_conversation(data: ConversationCreate):
    """Create a new conversation."""
    conversation = await app.state.conversation_manager.create(
        title=data.title,
        codebase_path=data.codebase_path
    )
    return conversation


@app.get("/api/conversations")
async def list_conversations():
    """List all conversations."""
    return await app.state.conversation_manager.list_all()


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get a specific conversation with history."""
    conversation = await app.state.conversation_manager.get(conversation_id)
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a conversation."""
    success = await app.state.conversation_manager.delete(conversation_id)
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "deleted"}


@app.post("/api/conversations/{conversation_id}/attach-codebase")
async def attach_codebase(conversation_id: str, data: CodebaseAttach):
    """Attach a codebase to a conversation for context."""
    success = await app.state.conversation_manager.attach_codebase(
        conversation_id, data.codebase_path
    )
    if not success:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"status": "attached", "codebase_path": data.codebase_path}


@app.post("/api/chat")
async def chat(request: ChatRequest):
    """Synchronous chat endpoint (use WebSocket for streaming)."""
    conversation_id = request.conversation_id or str(uuid.uuid4())
    
    result = await app.state.orchestrator.process(
        message=request.message,
        conversation_id=conversation_id,
        codebase_path=request.codebase_path,
        include_codebase_context=request.include_codebase_context
    )
    
    return result


@app.get("/api/search")
async def semantic_search(query: str, conversation_id: Optional[str] = None, limit: int = 10):
    """Search conversation history using vector similarity."""
    results = await app.state.vector_store.search(
        query=query,
        conversation_id=conversation_id,
        limit=limit
    )
    return {"results": results}


# ============================================================================
# WebSocket for Real-time Chain-of-Thought Streaming
# ============================================================================

@app.websocket("/ws/{client_id}")
async def websocket_endpoint(websocket: WebSocket, client_id: str):
    """WebSocket endpoint for real-time CoT streaming."""
    await websocket.accept()
    app.state.active_connections[client_id] = websocket
    
    try:
        while True:
            data = await websocket.receive_json()
            
            if data.get("type") == "chat":
                conversation_id = data.get("conversation_id") or str(uuid.uuid4())
                message = data.get("message", "")
                codebase_path = data.get("codebase_path")
                
                # Stream chain-of-thought updates
                async for update in app.state.orchestrator.process_stream(
                    message=message,
                    conversation_id=conversation_id,
                    codebase_path=codebase_path
                ):
                    await websocket.send_json(update)
                    
            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
                
    except WebSocketDisconnect:
        del app.state.active_connections[client_id]
    except Exception as e:
        await websocket.send_json({"type": "error", "message": str(e)})
        del app.state.active_connections[client_id]


# ============================================================================
# Static Files (Frontend)
# ============================================================================

try:
    app.mount("/static", StaticFiles(directory="frontend/static"), name="static")
except RuntimeError:
    pass  # Static directory doesn't exist yet


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host=settings.backend_host,
        port=settings.backend_port,
        reload=True
    )
