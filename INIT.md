uv run python app.py
Open http://localhost:8000 in your browser to start using the Chain-of-Thought Agent System.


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