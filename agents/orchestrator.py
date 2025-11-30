"""
AutoGPT-style Agent Orchestrator
Coordinates the AI Council: Gemini (research), Ollama (code), and Grok (reasoning).
"""
import asyncio
import json
import uuid
from datetime import datetime
from typing import AsyncGenerator, Optional
from dataclasses import dataclass, field
from enum import Enum

from .gemini_research import GeminiResearchAgent
from .ollama_code import OllamaCodeAgent
from .grok_reasoning import GrokReasoningAgent


class ThoughtType(str, Enum):
    """Types of thoughts in the chain."""
    PLANNING = "planning"
    RESEARCH = "research"
    REASONING = "reasoning"
    CODE_ANALYSIS = "code_analysis"
    CODE_EXECUTION = "code_execution"
    SYNTHESIS = "synthesis"
    CRITICAL_ANALYSIS = "critical_analysis"
    REFLECTION = "reflection"
    CONCLUSION = "conclusion"


@dataclass
class Thought:
    """A single thought in the chain-of-thought."""
    id: str
    type: ThoughtType
    agent: str
    content: str
    timestamp: str
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self):
        return {
            "id": self.id,
            "type": self.type.value,
            "agent": self.agent,
            "content": self.content,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }


@dataclass
class TaskPlan:
    """A plan for executing a user request."""
    goal: str
    steps: list[dict]
    current_step: int = 0
    status: str = "pending"
    
    def to_dict(self):
        return {
            "goal": self.goal,
            "steps": self.steps,
            "current_step": self.current_step,
            "status": self.status
        }


class AgentOrchestrator:
    """
    AutoGPT-style orchestrator that coordinates the AI Council.
    
    The Council:
    - Gemini: Research, synthesis, and information gathering
    - Ollama: Code execution with EXCLUSIVE codebase context
    - Grok: Deep reasoning, critical analysis, devil's advocate
    
    Workflow:
    1. Receive user message
    2. Plan tasks using Gemini
    3. Grok evaluates the plan
    4. For research tasks → Gemini agent
    5. For reasoning tasks → Grok agent
    6. For code tasks → Ollama agent (with codebase context)
    7. Synthesize results (Gemini)
    8. Critical analysis (Grok)
    9. Store in vector DB
    """
    
    def __init__(
        self,
        gemini_agent: GeminiResearchAgent,
        ollama_agent: OllamaCodeAgent,
        grok_agent: GrokReasoningAgent,
        conversation_manager
    ):
        self.gemini = gemini_agent
        self.ollama = ollama_agent
        self.grok = grok_agent
        self.conversations = conversation_manager
        
    async def process(
        self,
        message: str,
        conversation_id: str,
        codebase_path: Optional[str] = None,
        include_codebase_context: bool = True
    ) -> dict:
        """Process a message and return the full response."""
        thoughts = []
        async for update in self.process_stream(
            message, conversation_id, codebase_path, include_codebase_context
        ):
            if update.get("type") == "thought":
                thoughts.append(update["thought"])
            elif update.get("type") == "final_response":
                return {
                    "conversation_id": conversation_id,
                    "thoughts": thoughts,
                    "response": update["content"],
                    "timestamp": datetime.utcnow().isoformat()
                }
        
        return {
            "conversation_id": conversation_id,
            "thoughts": thoughts,
            "response": "Processing completed.",
            "timestamp": datetime.utcnow().isoformat()
        }
    
    async def process_stream(
        self,
        message: str,
        conversation_id: str,
        codebase_path: Optional[str] = None,
        include_codebase_context: bool = True
    ) -> AsyncGenerator[dict, None]:
        """
        Stream chain-of-thought updates as they happen.
        Yields updates for real-time UI display.
        """
        # Get conversation context from vector store
        conversation = await self.conversations.get(conversation_id)
        history = conversation.get("messages", []) if conversation else []
        
        # If codebase path provided, use it; otherwise check conversation
        if not codebase_path and conversation:
            codebase_path = conversation.get("codebase_path")
        
        # Step 1: Initial Planning (Gemini)
        yield self._emit_thought(
            ThoughtType.PLANNING,
            "orchestrator",
            "Analyzing request and creating execution plan..."
        )
        
        plan = await self._create_plan(message, history)
        yield {
            "type": "plan",
            "plan": plan.to_dict()
        }
        
        # Step 1.5: Grok evaluates the plan
        if self.grok.is_available():
            yield self._emit_thought(
                ThoughtType.REASONING,
                "grok",
                "Evaluating execution plan..."
            )
            
            plan_evaluation = await self.grok.evaluate_plan(plan.to_dict())
            yield self._emit_thought(
                ThoughtType.REASONING,
                "grok",
                f"Plan evaluation: Score {plan_evaluation.get('overall_score', 'N/A')}/10. "
                f"Risks: {', '.join(plan_evaluation.get('risks', ['None identified']))}. "
                f"Recommendations: {', '.join(plan_evaluation.get('recommendations', ['Proceed as planned']))}",
                metadata={"evaluation": plan_evaluation}
            )
        
        # Step 2: Execute plan steps
        results = []
        for i, step in enumerate(plan.steps):
            plan.current_step = i
            step_type = step.get("type", "research")
            step_description = step.get("description", "")
            
            if step_type == "research":
                # Research step - use Gemini
                yield self._emit_thought(
                    ThoughtType.RESEARCH,
                    "gemini",
                    f"Researching: {step_description}"
                )
                
                research_result = await self.gemini.research(
                    query=step_description,
                    context=self._format_context(history, results)
                )
                
                yield self._emit_thought(
                    ThoughtType.RESEARCH,
                    "gemini",
                    research_result,
                    metadata={"step": i, "step_type": "research"}
                )
                results.append({"type": "research", "content": research_result})
            
            elif step_type == "reasoning":
                # Reasoning step - use Grok
                yield self._emit_thought(
                    ThoughtType.REASONING,
                    "grok",
                    f"Reasoning: {step_description}"
                )
                
                reasoning_result = await self.grok.reason(
                    query=step_description,
                    context=self._format_context(history, results)
                )
                
                yield self._emit_thought(
                    ThoughtType.REASONING,
                    "grok",
                    reasoning_result,
                    metadata={"step": i, "step_type": "reasoning"}
                )
                results.append({"type": "reasoning", "content": reasoning_result})
                
            elif step_type in ["code_analysis", "code_generation", "code_execution"]:
                # Code step - use Ollama with codebase context
                yield self._emit_thought(
                    ThoughtType.CODE_ANALYSIS,
                    "ollama",
                    f"Analyzing code: {step_description}"
                )
                
                # Get codebase context for Ollama (ONLY Ollama sees this)
                codebase_context = None
                if include_codebase_context and codebase_path:
                    codebase_context = await self.ollama.get_codebase_context(
                        codebase_path,
                        step_description
                    )
                    yield self._emit_thought(
                        ThoughtType.CODE_ANALYSIS,
                        "ollama",
                        f"Loaded codebase context from: {codebase_path}",
                        metadata={"files_analyzed": codebase_context.get("files", [])}
                    )
                
                # Execute code analysis/generation
                code_result = await self.ollama.execute(
                    task=step_description,
                    task_type=step_type,
                    context=self._format_context(history, results),
                    codebase_context=codebase_context
                )
                
                yield self._emit_thought(
                    ThoughtType.CODE_EXECUTION,
                    "ollama",
                    code_result.get("response", ""),
                    metadata={
                        "step": i,
                        "step_type": step_type,
                        "code": code_result.get("code"),
                        "execution_result": code_result.get("execution_result")
                    }
                )
                results.append({"type": step_type, "content": code_result})
        
        # Step 3: Synthesis - Combine results
        yield self._emit_thought(
            ThoughtType.SYNTHESIS,
            "gemini",
            "Synthesizing results from all agents..."
        )
        
        final_response = await self._synthesize(message, results, plan)
        
        # Step 4: Grok's Critical Analysis
        grok_critique = None
        if self.grok.is_available():
            yield self._emit_thought(
                ThoughtType.CRITICAL_ANALYSIS,
                "grok",
                "Providing critical analysis of the response..."
            )
            
            grok_critique = await self.grok.second_opinion(
                question=message,
                first_answer=final_response
            )
            
            yield self._emit_thought(
                ThoughtType.CRITICAL_ANALYSIS,
                "grok",
                grok_critique,
                metadata={"analysis_type": "second_opinion"}
            )
        
        # Step 5: Reflection
        yield self._emit_thought(
            ThoughtType.REFLECTION,
            "orchestrator",
            "Evaluating response quality and completeness..."
        )
        
        reflection = await self._reflect(message, final_response, results)
        if grok_critique:
            reflection["grok_critique"] = grok_critique
        
        # Step 5: Store in vector DB
        await self.conversations.add_message(
            conversation_id=conversation_id,
            role="user",
            content=message
        )
        await self.conversations.add_message(
            conversation_id=conversation_id,
            role="assistant",
            content=final_response,
            metadata={
                "thoughts": [r for r in results],
                "reflection": reflection
            }
        )
        
        # Final response
        yield self._emit_thought(
            ThoughtType.CONCLUSION,
            "orchestrator",
            final_response
        )
        
        yield {
            "type": "final_response",
            "content": final_response,
            "conversation_id": conversation_id
        }
    
    async def _create_plan(self, message: str, history: list) -> TaskPlan:
        """Use Gemini to create an execution plan."""
        planning_prompt = f"""
You are a task planner. Analyze the user's request and create a step-by-step plan.
For each step, specify:
- type: "research" for information gathering, "reasoning" for deep analysis,
        "code_analysis" for code review, "code_generation" for writing code, 
        "code_execution" for running code
- description: what needs to be done

User request: {message}

Respond in JSON format:
{{
    "goal": "main objective",
    "steps": [
        {{"type": "research|reasoning|code_analysis|code_generation|code_execution", "description": "step description"}}
    ]
}}
"""
        
        plan_response = await self.gemini.research(
            query=planning_prompt,
            context=self._format_context(history, [])
        )
        
        try:
            # Parse JSON from response
            plan_data = self._extract_json(plan_response)
            return TaskPlan(
                goal=plan_data.get("goal", message),
                steps=plan_data.get("steps", [{"type": "research", "description": message}])
            )
        except Exception:
            # Fallback plan
            return TaskPlan(
                goal=message,
                steps=[
                    {"type": "research", "description": f"Research: {message}"},
                    {"type": "code_analysis", "description": f"Analyze code for: {message}"}
                ]
            )
    
    async def _synthesize(self, original_message: str, results: list, plan: TaskPlan) -> str:
        """Synthesize all results into a coherent response."""
        synthesis_prompt = f"""
Synthesize the following results into a comprehensive, actionable response.

Original Request: {original_message}
Goal: {plan.goal}

Results:
{json.dumps(results, indent=2, default=str)}

Provide a clear, well-structured response that addresses the user's request.
Include any relevant code examples, explanations, and recommendations.
"""
        
        return await self.gemini.research(
            query=synthesis_prompt,
            context=""
        )
    
    async def _reflect(self, message: str, response: str, results: list) -> dict:
        """Reflect on the quality of the response."""
        reflection_prompt = f"""
Evaluate the quality of this response:

User Request: {message}
Response: {response}

Rate the following (1-10):
1. Completeness: Does it fully address the request?
2. Accuracy: Is the information correct?
3. Actionability: Can the user act on this?
4. Clarity: Is it well-explained?

Respond in JSON: {{"completeness": N, "accuracy": N, "actionability": N, "clarity": N, "notes": "any concerns"}}
"""
        
        reflection_response = await self.gemini.research(query=reflection_prompt, context="")
        
        try:
            return self._extract_json(reflection_response)
        except Exception:
            return {"completeness": 7, "accuracy": 7, "actionability": 7, "clarity": 7, "notes": ""}
    
    def _emit_thought(
        self,
        thought_type: ThoughtType,
        agent: str,
        content: str,
        metadata: dict = None
    ) -> dict:
        """Create a thought update message."""
        thought = Thought(
            id=str(uuid.uuid4()),
            type=thought_type,
            agent=agent,
            content=content,
            timestamp=datetime.utcnow().isoformat(),
            metadata=metadata or {}
        )
        return {
            "type": "thought",
            "thought": thought.to_dict()
        }
    
    def _format_context(self, history: list, results: list) -> str:
        """Format conversation history and intermediate results as context."""
        context_parts = []
        
        if history:
            context_parts.append("=== Conversation History ===")
            for msg in history[-10:]:  # Last 10 messages
                role = msg.get("role", "user")
                content = msg.get("content", "")
                context_parts.append(f"{role}: {content}")
        
        if results:
            context_parts.append("\n=== Previous Steps ===")
            for i, result in enumerate(results):
                context_parts.append(f"Step {i+1} ({result.get('type', 'unknown')}): {result.get('content', '')[:500]}")
        
        return "\n".join(context_parts)
    
    def _extract_json(self, text: str) -> dict:
        """Extract JSON from text that may contain other content."""
        import re
        
        # Try to find JSON block
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            return json.loads(json_match.group())
        
        # Try to parse entire text as JSON
        return json.loads(text)
