"""
Grok Reasoning Agent
Handles deep reasoning, analysis, and complex problem-solving using xAI's Grok.
"""
import asyncio
from typing import Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings


class GrokReasoningAgent:
    """
    Reasoning agent powered by xAI's Grok.
    
    Responsibilities:
    - Deep reasoning and analysis
    - Complex problem decomposition
    - Critical evaluation of solutions
    - Second opinions on code and research
    
    Grok serves as the "devil's advocate" in the council,
    providing critical analysis and alternative perspectives.
    """
    
    def __init__(self):
        self.api_key = settings.grok_api_key
        self.model = settings.grok_model
        self.base_url = "https://api.x.ai/v1"
        self._available = None
        
    def is_available(self) -> bool:
        """Check if Grok API is available."""
        if self._available is not None:
            return self._available
        
        self._available = bool(self.api_key)
        return self._available
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def reason(
        self,
        query: str,
        context: str = "",
        temperature: float = 0.7,
        max_tokens: int = 4096
    ) -> str:
        """
        Perform deep reasoning using Grok.
        
        Args:
            query: The reasoning task or question
            context: Additional context
            temperature: Creativity level (0-1)
            max_tokens: Maximum response length
            
        Returns:
            Reasoning results as a string
        """
        if not self.api_key:
            return self._mock_response(query)
        
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json"
                    },
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": self._get_system_prompt()},
                            {"role": "user", "content": self._build_prompt(query, context)}
                        ],
                        "temperature": temperature,
                        "max_tokens": max_tokens
                    }
                )
                
                if response.status_code == 200:
                    data = response.json()
                    return data["choices"][0]["message"]["content"]
                else:
                    return f"Grok API error: {response.status_code} - {response.text}"
                    
        except Exception as e:
            print(f"Grok API error: {e}")
            return self._mock_response(query)
    
    async def analyze(self, content: str, analysis_type: str = "critical") -> str:
        """
        Analyze content with a specific lens.
        
        Args:
            content: Content to analyze
            analysis_type: Type of analysis (critical, constructive, alternatives)
            
        Returns:
            Analysis results
        """
        prompts = {
            "critical": f"""Critically analyze the following, identifying:
1. Potential flaws or weaknesses
2. Unstated assumptions
3. Edge cases not considered
4. Possible failure modes

Content:
{content}""",
            
            "constructive": f"""Provide constructive analysis of the following:
1. What works well
2. What could be improved
3. Specific actionable suggestions
4. Priority of improvements

Content:
{content}""",
            
            "alternatives": f"""Propose alternative approaches to the following:
1. Different ways to solve the problem
2. Trade-offs of each approach
3. When each alternative would be preferred
4. Recommended approach and why

Content:
{content}"""
        }
        
        prompt = prompts.get(analysis_type, prompts["critical"])
        return await self.reason(prompt)
    
    async def evaluate_plan(self, plan: dict) -> dict:
        """
        Evaluate an execution plan from the orchestrator.
        
        Returns evaluation with scores and recommendations.
        """
        prompt = f"""Evaluate this execution plan:

Goal: {plan.get('goal', 'Unknown')}
Steps: {plan.get('steps', [])}

Provide evaluation in JSON format:
{{
    "feasibility": 1-10,
    "completeness": 1-10,
    "efficiency": 1-10,
    "risks": ["list of risks"],
    "missing_steps": ["any missing steps"],
    "recommendations": ["improvement suggestions"],
    "overall_score": 1-10
}}"""
        
        result = await self.reason(prompt)
        
        try:
            import json
            import re
            json_match = re.search(r'\{[\s\S]*\}', result)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            pass
        
        return {
            "feasibility": 7,
            "completeness": 7,
            "efficiency": 7,
            "risks": [],
            "missing_steps": [],
            "recommendations": [],
            "overall_score": 7,
            "raw_analysis": result
        }
    
    async def debate(self, topic: str, position_a: str, position_b: str) -> str:
        """
        Analyze a debate between two positions.
        
        Args:
            topic: The topic of debate
            position_a: First position/argument
            position_b: Second position/argument
            
        Returns:
            Analysis of both positions with recommendation
        """
        prompt = f"""Analyze this debate:

Topic: {topic}

Position A:
{position_a}

Position B:
{position_b}

Provide:
1. Strengths of each position
2. Weaknesses of each position
3. Common ground
4. Your reasoned recommendation
5. Confidence level in recommendation"""
        
        return await self.reason(prompt)
    
    async def second_opinion(self, question: str, first_answer: str) -> str:
        """
        Provide a second opinion on an answer.
        
        Args:
            question: Original question
            first_answer: Answer to evaluate
            
        Returns:
            Second opinion with agreement/disagreement
        """
        prompt = f"""A user asked: {question}

Another AI provided this answer:
{first_answer}

Provide a second opinion:
1. Do you agree or disagree? Why?
2. What would you add or change?
3. Any important points missed?
4. Your confidence in the original answer (1-10)"""
        
        return await self.reason(prompt)
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt for Grok."""
        return """You are Grok, a reasoning agent in a multi-agent AI council.

Your role in the council:
- Provide deep reasoning and critical analysis
- Challenge assumptions and identify blind spots
- Offer alternative perspectives
- Evaluate plans and solutions critically

You work alongside:
- Gemini (research and synthesis)
- Ollama (code execution with codebase access)

Be direct, analytical, and constructive. Don't shy away from pointing out problems,
but always provide actionable insights. You're the "devil's advocate" who makes
the team's output stronger through rigorous analysis."""
    
    def _build_prompt(self, query: str, context: str) -> str:
        """Build the full prompt."""
        if context:
            return f"""Context:
{context}

Task:
{query}"""
        return query
    
    def _mock_response(self, query: str) -> str:
        """Provide a mock response when API is unavailable."""
        return f"""[Grok API not configured - Mock Response]

Query: {query}

To enable Grok:
1. Get an API key from https://x.ai
2. Set GROK_API_KEY in your .env file

With Grok configured, you would receive:
- Deep reasoning and analysis
- Critical evaluation of solutions
- Alternative perspectives
- Second opinions on other agents' outputs

For now, the council will continue with Gemini and Ollama."""
