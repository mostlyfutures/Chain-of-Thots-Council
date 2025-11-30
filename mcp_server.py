"""
MCP Server for Chain-of-Thought System
Allows VSCode, Zed, and other editors to connect via MCP protocol.
"""
import asyncio
import json
import sys
from typing import Any, Optional
from pathlib import Path


# MCP Protocol Types
class MCPMessage:
    """Base MCP message."""
    def __init__(self, jsonrpc: str = "2.0", id: Optional[int] = None):
        self.jsonrpc = jsonrpc
        self.id = id


class MCPRequest(MCPMessage):
    """MCP request message."""
    def __init__(self, method: str, params: dict = None, **kwargs):
        super().__init__(**kwargs)
        self.method = method
        self.params = params or {}


class MCPResponse(MCPMessage):
    """MCP response message."""
    def __init__(self, result: Any = None, error: dict = None, **kwargs):
        super().__init__(**kwargs)
        self.result = result
        self.error = error
    
    def to_dict(self) -> dict:
        d = {"jsonrpc": self.jsonrpc, "id": self.id}
        if self.error:
            d["error"] = self.error
        else:
            d["result"] = self.result
        return d


class ChainOfThoughtMCPServer:
    """
    MCP Server that exposes the Chain-of-Thought system to editors.
    
    Provides:
    - Tools for interacting with the CoT system
    - Resources for accessing conversation history
    - Prompts for common workflows
    """
    
    def __init__(self):
        self.name = "chain-of-thought"
        self.version = "1.0.0"
        self._backend_url = "http://localhost:8000"
        
        # Tool definitions
        self.tools = [
            {
                "name": "cot_chat",
                "description": "Send a message to the Chain-of-Thought system for research and code assistance. Gemini handles research, Ollama handles code with codebase context.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "Your question or request"
                        },
                        "conversation_id": {
                            "type": "string",
                            "description": "Optional conversation ID to continue a previous conversation"
                        },
                        "codebase_path": {
                            "type": "string",
                            "description": "Path to codebase for context (only visible to Ollama code agent)"
                        },
                        "include_codebase": {
                            "type": "boolean",
                            "description": "Whether to include codebase context",
                            "default": True
                        }
                    },
                    "required": ["message"]
                }
            },
            {
                "name": "cot_search",
                "description": "Search conversation history using semantic search",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query"
                        },
                        "conversation_id": {
                            "type": "string",
                            "description": "Optional: limit search to specific conversation"
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum results to return",
                            "default": 10
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "cot_list_conversations",
                "description": "List all conversations",
                "inputSchema": {
                    "type": "object",
                    "properties": {}
                }
            },
            {
                "name": "cot_get_conversation",
                "description": "Get a specific conversation with full history",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "conversation_id": {
                            "type": "string",
                            "description": "Conversation ID"
                        }
                    },
                    "required": ["conversation_id"]
                }
            },
            {
                "name": "cot_analyze_code",
                "description": "Analyze code using Ollama with full codebase context",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to file to analyze"
                        },
                        "question": {
                            "type": "string",
                            "description": "Specific question about the code"
                        },
                        "codebase_path": {
                            "type": "string",
                            "description": "Root path of codebase for context"
                        }
                    },
                    "required": ["file_path"]
                }
            },
            {
                "name": "cot_research",
                "description": "Perform research using Gemini (no codebase access)",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Research query"
                        }
                    },
                    "required": ["query"]
                }
            }
        ]
        
        # Resource definitions
        self.resources = [
            {
                "uri": "cot://conversations",
                "name": "Conversations",
                "description": "List of all conversations",
                "mimeType": "application/json"
            },
            {
                "uri": "cot://health",
                "name": "System Health",
                "description": "Health status of the CoT system",
                "mimeType": "application/json"
            }
        ]
        
        # Prompt definitions
        self.prompts = [
            {
                "name": "cot_code_review",
                "description": "Review code with CoT system",
                "arguments": [
                    {"name": "file_path", "description": "File to review", "required": True}
                ]
            },
            {
                "name": "cot_explain",
                "description": "Explain code or concept",
                "arguments": [
                    {"name": "topic", "description": "Topic to explain", "required": True}
                ]
            }
        ]
    
    async def handle_request(self, request: dict) -> dict:
        """Handle an MCP request."""
        method = request.get("method", "")
        params = request.get("params", {})
        request_id = request.get("id")
        
        try:
            if method == "initialize":
                result = await self._handle_initialize(params)
            elif method == "tools/list":
                result = {"tools": self.tools}
            elif method == "tools/call":
                result = await self._handle_tool_call(params)
            elif method == "resources/list":
                result = {"resources": self.resources}
            elif method == "resources/read":
                result = await self._handle_resource_read(params)
            elif method == "prompts/list":
                result = {"prompts": self.prompts}
            elif method == "prompts/get":
                result = await self._handle_prompt_get(params)
            else:
                return MCPResponse(
                    id=request_id,
                    error={"code": -32601, "message": f"Method not found: {method}"}
                ).to_dict()
            
            return MCPResponse(id=request_id, result=result).to_dict()
            
        except Exception as e:
            return MCPResponse(
                id=request_id,
                error={"code": -32603, "message": str(e)}
            ).to_dict()
    
    async def _handle_initialize(self, params: dict) -> dict:
        """Handle initialization request."""
        return {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {}
            },
            "serverInfo": {
                "name": self.name,
                "version": self.version
            }
        }
    
    async def _handle_tool_call(self, params: dict) -> dict:
        """Handle tool call request."""
        tool_name = params.get("name", "")
        arguments = params.get("arguments", {})
        
        import httpx
        
        if tool_name == "cot_chat":
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{self._backend_url}/api/chat",
                    json={
                        "message": arguments.get("message", ""),
                        "conversation_id": arguments.get("conversation_id"),
                        "codebase_path": arguments.get("codebase_path"),
                        "include_codebase_context": arguments.get("include_codebase", True)
                    }
                )
                return {"content": [{"type": "text", "text": json.dumps(response.json(), indent=2)}]}
        
        elif tool_name == "cot_search":
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(
                    f"{self._backend_url}/api/search",
                    params={
                        "query": arguments.get("query", ""),
                        "conversation_id": arguments.get("conversation_id"),
                        "limit": arguments.get("limit", 10)
                    }
                )
                return {"content": [{"type": "text", "text": json.dumps(response.json(), indent=2)}]}
        
        elif tool_name == "cot_list_conversations":
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(f"{self._backend_url}/api/conversations")
                return {"content": [{"type": "text", "text": json.dumps(response.json(), indent=2)}]}
        
        elif tool_name == "cot_get_conversation":
            conv_id = arguments.get("conversation_id", "")
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(f"{self._backend_url}/api/conversations/{conv_id}")
                return {"content": [{"type": "text", "text": json.dumps(response.json(), indent=2)}]}
        
        elif tool_name == "cot_analyze_code":
            file_path = arguments.get("file_path", "")
            question = arguments.get("question", f"Analyze this file: {file_path}")
            codebase_path = arguments.get("codebase_path", str(Path(file_path).parent))
            
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{self._backend_url}/api/chat",
                    json={
                        "message": f"Analyze file {file_path}: {question}",
                        "codebase_path": codebase_path,
                        "include_codebase_context": True
                    }
                )
                return {"content": [{"type": "text", "text": json.dumps(response.json(), indent=2)}]}
        
        elif tool_name == "cot_research":
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{self._backend_url}/api/chat",
                    json={
                        "message": arguments.get("query", ""),
                        "include_codebase_context": False
                    }
                )
                return {"content": [{"type": "text", "text": json.dumps(response.json(), indent=2)}]}
        
        return {"content": [{"type": "text", "text": f"Unknown tool: {tool_name}"}]}
    
    async def _handle_resource_read(self, params: dict) -> dict:
        """Handle resource read request."""
        uri = params.get("uri", "")
        
        import httpx
        
        if uri == "cot://conversations":
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(f"{self._backend_url}/api/conversations")
                return {
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(response.json(), indent=2)
                    }]
                }
        
        elif uri == "cot://health":
            async with httpx.AsyncClient(timeout=10) as client:
                response = await client.get(f"{self._backend_url}/api/health")
                return {
                    "contents": [{
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(response.json(), indent=2)
                    }]
                }
        
        return {"contents": []}
    
    async def _handle_prompt_get(self, params: dict) -> dict:
        """Handle prompt get request."""
        name = params.get("name", "")
        arguments = params.get("arguments", {})
        
        if name == "cot_code_review":
            file_path = arguments.get("file_path", "")
            return {
                "description": f"Review code in {file_path}",
                "messages": [{
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": f"Please review the code in {file_path}. Analyze for bugs, performance issues, and suggest improvements."
                    }
                }]
            }
        
        elif name == "cot_explain":
            topic = arguments.get("topic", "")
            return {
                "description": f"Explain: {topic}",
                "messages": [{
                    "role": "user",
                    "content": {
                        "type": "text",
                        "text": f"Please explain: {topic}"
                    }
                }]
            }
        
        return {"messages": []}
    
    async def run_stdio(self):
        """Run the MCP server over stdio."""
        print(f"🔌 MCP Server '{self.name}' v{self.version} starting...", file=sys.stderr)
        
        while True:
            try:
                # Read line from stdin
                line = await asyncio.get_event_loop().run_in_executor(
                    None, sys.stdin.readline
                )
                
                if not line:
                    break
                
                # Parse JSON-RPC request
                request = json.loads(line.strip())
                
                # Handle request
                response = await self.handle_request(request)
                
                # Write response to stdout
                print(json.dumps(response), flush=True)
                
            except json.JSONDecodeError:
                continue
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}", file=sys.stderr)


async def main():
    """Main entry point."""
    server = ChainOfThoughtMCPServer()
    await server.run_stdio()


if __name__ == "__main__":
    asyncio.run(main())
