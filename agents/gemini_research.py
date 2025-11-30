"""
Gemini Research Agent
Handles all research, planning, and synthesis tasks using Google's Gemini API.
Does NOT have access to codebase context - that's exclusive to Ollama.
"""
import asyncio
from typing import Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings


class GeminiResearchAgent:
    """
    Research agent powered by Google Gemini.
    
    Responsibilities:
    - Web research and information gathering
    - Task planning and decomposition
    - Result synthesis and summarization
    - General reasoning and analysis
    
    NOTE: This agent does NOT have access to codebase context.
    All code-related tasks with codebase awareness go to Ollama.
    """
    
    def __init__(self):
        self.api_key = settings.gemini_api_key
        self.model = settings.gemini_model
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"
        self._available = None
        
    def is_available(self) -> bool:
        """Check if Gemini API is available."""
        if self._available is not None:
            return self._available
        
        if not self.api_key:
            self._available = False
            return False
        
        # Try a simple API call
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._available = True
        except Exception:
            self._available = False
        
        return self._available
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def research(
        self,
        query: str,
        context: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096
    ) -> str:
        """
        Perform research using Gemini.
        
        Args:
            query: The research query or task
            context: Additional context (conversation history, etc.)
            temperature: Creativity level (0-1)
            max_tokens: Maximum response length
            
        Returns:
            Research results as a string
        """
        if not self.api_key:
            return self._mock_response(query)
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            
            model = genai.GenerativeModel(self.model)
            
            # Build prompt
            full_prompt = self._build_prompt(query, context)
            
            # Generate response
            response = await asyncio.to_thread(
                model.generate_content,
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens
                )
            )
            
            return response.text
            
        except Exception as e:
            print(f"Gemini API error: {e}")
            return self._mock_response(query)
    
    async def web_search(self, query: str) -> list[dict]:
        """
        Perform web search for research (uses Gemini's grounding).
        
        Returns a list of search results with titles and snippets.
        """
        search_prompt = f"""
Search the web for: {query}

Provide relevant information in a structured format:
1. Key findings
2. Relevant sources
3. Summary of most important points
"""
        
        result = await self.research(search_prompt)
        return [{"content": result, "query": query}]
    
    async def analyze_task(self, task: str, context: str = "") -> dict:
        """
        Analyze a task and determine the best approach.
        
        Returns:
            Analysis with recommended agent routing
        """
        analysis_prompt = f"""
Analyze this task and determine the best approach:

Task: {task}

Context:
{context}

Determine:
1. Is this primarily a research task or a code task?
2. What information is needed?
3. What are the key steps?
4. What agent should handle each step?

Respond in JSON format:
{{
    "task_type": "research|code|mixed",
    "requires_codebase": true/false,
    "steps": [
        {{"agent": "gemini|ollama", "action": "description"}}
    ],
    "information_needed": ["list of info"],
    "complexity": "low|medium|high"
}}
"""
        
        result = await self.research(analysis_prompt)
        
        try:
            import json
            import re
            json_match = re.search(r'\{[\s\S]*\}', result)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            pass
        
        return {
            "task_type": "mixed",
            "requires_codebase": True,
            "steps": [{"agent": "gemini", "action": "research"}],
            "information_needed": [task],
            "complexity": "medium"
        }
    
    async def summarize(self, content: str, max_length: int = 500) -> str:
        """Summarize long content."""
        prompt = f"""
Summarize the following content in {max_length} characters or less:

{content}

Provide a concise summary that captures the key points.
"""
        return await self.research(prompt, max_tokens=max_length)
    
    async def explain_code(self, code: str, question: str = "") -> str:
        """
        Explain code without codebase context.
        For codebase-aware explanations, use Ollama.
        """
        prompt = f"""
Explain the following code:

```
{code}
```

{f"Specific question: {question}" if question else "Provide a clear explanation of what this code does."}

Note: I don't have access to the broader codebase context. For questions about how this code fits into a larger project, please consult the code-aware agent.
"""
        return await self.research(prompt)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build the full prompt with system instructions."""
        system_prompt = """You are a research assistant in a multi-agent system.

Your role:
- Research and gather information
- Analyze and synthesize data
- Plan tasks and workflows
- Provide clear, accurate information

You do NOT have access to:
- The user's codebase or files
- Code execution capabilities
- Local system access

For code-related tasks that need codebase context, recommend routing to the code agent.

Be thorough, accurate, and concise in your responses."""

        if context:
            return f"{system_prompt}\n\n{context}\n\nCurrent Query:\n{query}"
        return f"{system_prompt}\n\nQuery:\n{query}"
    
    def _mock_response(self, query: str) -> str:
        """Provide a mock response when API is unavailable."""
        return f"""[Gemini API not configured - Mock Response]

Research Query: {query}

To enable Gemini:
1. Get an API key from https://makersuite.google.com/app/apikey
2. Set GEMINI_API_KEY in your .env file

This is a placeholder response. With Gemini configured, you would receive:
- Detailed research and analysis
- Task planning and decomposition
- Web search results
- Synthesized insights

For now, the system will continue with available capabilities."""
