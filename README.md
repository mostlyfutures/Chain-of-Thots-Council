# Chain-of-Thought Multi-Agent System

A web-based chain-of-thought interface powered by AutoGPT-style orchestration. The **AI Council** combines:
- **Gemini** for research and synthesis
- **Ollama** for code execution with exclusive codebase context  
- **Grok** for deep reasoning and critical analysis

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         User Interface                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │   Web UI    │  │   VSCode    │  │         Zed            │ │
│  │  (React)    │  │   (MCP)     │  │        (MCP)           │ │
│  └──────┬──────┘  └──────┬──────┘  └───────────┬─────────────┘ │
└─────────┼────────────────┼─────────────────────┼───────────────┘
          │                │                     │
          ▼                ▼                     ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend + MCP Server                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                  Agent Orchestrator                       │  │
│  │           (AutoGPT-style task planning)                   │  │
│  └──────────┬─────────────────┬─────────────────┬───────────┘  │
│             │                 │                 │               │
│  ┌──────────▼──────┐  ┌───────▼───────┐  ┌──────▼──────────┐   │
│  │  Gemini Agent   │  │  Grok Agent   │  │  Ollama Agent   │   │
│  │  (Research)     │  │  (Reasoning)  │  │  (Code)         │   │
│  │                 │  │               │  │                 │   │
│  │ • Web search    │  │ • Critical    │  │ • Codebase      │   │
│  │ • Task planning │  │   analysis    │  │   analysis      │   │
│  │ • Synthesis     │  │ • Plan eval   │  │ • Code gen      │   │
│  │ • NO codebase   │  │ • 2nd opinion │  │ • EXCLUSIVE     │   │
│  └─────────────────┘  └───────────────┘  └─────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              ChromaDB Vector Store                        │  │
│  │         (Semantic search, conversation history)           │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd /Users/gdove/Desktop/loop
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env with your API keys
```

**Required:**
- `GEMINI_API_KEY`: Get from [Google AI Studio](https://makersuite.google.com/app/apikey)

**Optional (Enhanced Reasoning):**
- `GROK_API_KEY`: Get from [xAI](https://x.ai)

**For Code Execution:**
- Install [Ollama](https://ollama.ai)
- Pull a code model: `ollama pull codellama:13b`

### 3. Start the Server

```bash
python app.py
```

Open http://localhost:8000 in your browser.

## 🔌 MCP Integration (VSCode/Zed)

### VSCode Setup

1. Install the MCP extension
2. Add to your VSCode settings.json:

```json
{
  "mcp.servers": {
    "chain-of-thought": {
      "command": "python",
      "args": ["/Users/gdove/Desktop/loop/mcp_server.py"],
      "env": {
        "PYTHONPATH": "/Users/gdove/Desktop/loop"
      }
    }
  }
}
```

### Zed Setup

Add to your Zed `settings.json`:

```json
{
  "assistant": {
    "mcp_servers": {
      "chain-of-thought": {
        "command": "python",
        "args": ["/Users/gdove/Desktop/loop/mcp_server.py"]
      }
    }
  }
}
```

### Available MCP Tools

| Tool | Description |
|------|-------------|
| `cot_chat` | Send messages to the CoT system |
| `cot_search` | Semantic search across conversations |
| `cot_list_conversations` | List all conversations |
| `cot_get_conversation` | Get conversation with full history |
| `cot_analyze_code` | Analyze code with codebase context |
| `cot_research` | Research using Gemini (no codebase) |

## 🧠 How It Works

### Agent Roles

**Orchestrator**
- Receives user requests
- Creates execution plans using Gemini
- Routes tasks to appropriate agents
- Synthesizes final responses

**Gemini Agent (Research)**
- Handles research and information gathering
- Creates task plans
- Synthesizes results
- **Does NOT have codebase access**

**Ollama Agent (Code)**
- Handles all code-related tasks
- **Has EXCLUSIVE access to codebase context**
- Can execute code safely
- Understands project structure

### Chain-of-Thought Process

1. **User sends message** → Orchestrator receives
2. **Planning** → Gemini creates execution plan
3. **Research steps** → Gemini gathers information
4. **Code steps** → Ollama analyzes with codebase context
5. **Synthesis** → Gemini combines all results
6. **Reflection** → Quality check
7. **Store** → Save to vector DB
8. **Response** → Return to user

### Vector Storage

- All conversations stored in ChromaDB
- Semantic search across history
- Persistent storage in `./data/chroma`

## 📁 Project Structure

```
loop/
├── app.py                 # FastAPI main application
├── config.py              # Configuration management
├── mcp_server.py          # MCP server for editor integration
├── requirements.txt       # Python dependencies
├── .env.example           # Environment template
├── mcp-config.json        # MCP configuration
│
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py    # AutoGPT-style orchestration
│   ├── gemini_research.py # Gemini research agent
│   └── ollama_code.py     # Ollama code agent
│
├── storage/
│   ├── __init__.py
│   ├── vector_store.py    # ChromaDB integration
│   └── conversation.py    # Conversation management
│
├── frontend/
│   └── index.html         # Web UI
│
└── data/
    ├── chroma/            # Vector DB storage
    └── conversations.json # Conversation metadata
```

## 🔧 Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `GEMINI_API_KEY` | Google AI API key | Required |
| `GEMINI_MODEL` | Gemini model | `gemini-pro` |
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `OLLAMA_MODEL` | Ollama model | `codellama:13b` |
| `CHROMA_PERSIST_DIRECTORY` | Vector DB path | `./data/chroma` |
| `BACKEND_HOST` | Server host | `0.0.0.0` |
| `BACKEND_PORT` | Server port | `8000` |

## 🎯 Use Cases

### Research + Code Analysis
```
"Explain the repository pattern and show how it's implemented in my codebase"
```
- Gemini researches repository pattern concepts
- Ollama finds and analyzes implementations in your code

### Code Generation with Context
```
"Create a new API endpoint following the existing patterns in my project"
```
- Ollama analyzes existing endpoints
- Generates new code matching your style

### Bug Investigation
```
"Find where the authentication bug might be in my Express routes"
```
- Ollama scans relevant files
- Gemini helps analyze the logic

## 📝 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/api/health` | GET | Health check |
| `/api/chat` | POST | Send message |
| `/api/conversations` | GET/POST | List/create conversations |
| `/api/conversations/{id}` | GET/DELETE | Get/delete conversation |
| `/api/search` | GET | Semantic search |
| `/ws/{client_id}` | WebSocket | Real-time streaming |

## 🔒 Security Notes

- Gemini never sees your codebase
- Ollama runs locally - code stays on your machine
- API keys should be in `.env` (gitignored)
- Code execution is sandboxed with timeout limits

## 📄 License

MIT
