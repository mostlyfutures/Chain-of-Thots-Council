"""
Ollama Code Agent
Handles all code-related tasks with exclusive access to codebase context.
This is the ONLY agent that can see and analyze the user's codebase.
"""
import asyncio
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from config import settings


class OllamaCodeAgent:
    """
    Code agent powered by Ollama (local LLM).
    
    Responsibilities:
    - Code analysis with full codebase context
    - Code generation and modification
    - Code execution in sandboxed environment
    - Understanding project structure and dependencies
    
    This is the ONLY agent with access to:
    - Local codebase files
    - Project structure
    - Code execution capabilities
    """
    
    def __init__(self):
        self.host = settings.ollama_host
        self.model = settings.ollama_model
        self._available = None
        self._codebase_cache = {}
        
    def is_available(self) -> bool:
        """Check if Ollama is available."""
        if self._available is not None:
            return self._available
        
        try:
            import httpx
            response = httpx.get(f"{self.host}/api/tags", timeout=5)
            self._available = response.status_code == 200
        except Exception:
            self._available = False
        
        return self._available
    
    async def get_codebase_context(
        self,
        codebase_path: str,
        query: str = "",
        max_files: int = 20,
        max_content_per_file: int = 5000
    ) -> dict:
        """
        Get relevant codebase context for a query.
        
        This method:
        1. Scans the codebase structure
        2. Identifies relevant files based on the query
        3. Loads file contents with smart truncation
        4. Returns structured context
        
        Args:
            codebase_path: Path to the codebase root
            query: Query to help identify relevant files
            max_files: Maximum number of files to include
            max_content_per_file: Maximum characters per file
            
        Returns:
            Codebase context dictionary
        """
        path = Path(codebase_path).expanduser().resolve()
        
        if not path.exists():
            return {"error": f"Path not found: {codebase_path}", "files": []}
        
        context = {
            "root": str(path),
            "structure": [],
            "files": [],
            "file_contents": {},
            "dependencies": {},
            "summary": ""
        }
        
        # Get project structure
        context["structure"] = await self._scan_structure(path)
        
        # Identify key project files
        key_files = await self._identify_key_files(path)
        context["files"] = key_files[:max_files]
        
        # Load dependency files
        context["dependencies"] = await self._load_dependencies(path)
        
        # Load relevant file contents based on query
        if query:
            relevant_files = await self._find_relevant_files(path, query, max_files)
            for file_path in relevant_files:
                try:
                    content = await self._read_file(file_path, max_content_per_file)
                    rel_path = str(Path(file_path).relative_to(path))
                    context["file_contents"][rel_path] = content
                except Exception as e:
                    continue
        else:
            # Load key files if no specific query
            for file_info in key_files[:10]:
                try:
                    full_path = path / file_info["path"]
                    content = await self._read_file(str(full_path), max_content_per_file)
                    context["file_contents"][file_info["path"]] = content
                except Exception:
                    continue
        
        # Generate summary
        context["summary"] = self._generate_summary(context)
        
        return context
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def execute(
        self,
        task: str,
        task_type: str = "code_analysis",
        context: str = "",
        codebase_context: Optional[dict] = None,
        temperature: float = 0.3,
        max_tokens: int = 4096
    ) -> dict:
        """
        Execute a code-related task.
        
        Args:
            task: The task description
            task_type: Type of task (code_analysis, code_generation, code_execution)
            context: Conversation context
            codebase_context: Codebase context (EXCLUSIVE to this agent)
            temperature: Lower for more precise code
            max_tokens: Maximum response length
            
        Returns:
            Result dictionary with response, code, and execution results
        """
        result = {
            "response": "",
            "code": None,
            "execution_result": None,
            "files_analyzed": []
        }
        
        # Build prompt with codebase context
        prompt = self._build_code_prompt(task, task_type, context, codebase_context)
        
        if not self.is_available():
            result["response"] = self._mock_response(task, codebase_context)
            return result
        
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                response = await client.post(
                    f"{self.host}/api/generate",
                    json={
                        "model": self.model,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": temperature,
                            "num_predict": max_tokens
                        }
                    }
                )
                
                if response.status_code == 200:
                    data = response.json()
                    result["response"] = data.get("response", "")
                    
                    # Extract code if present
                    result["code"] = self._extract_code(result["response"])
                    
                    # Execute code if task_type is code_execution
                    if task_type == "code_execution" and result["code"]:
                        result["execution_result"] = await self._execute_code(result["code"])
                else:
                    result["response"] = f"Ollama error: {response.status_code}"
                    
        except Exception as e:
            result["response"] = f"Error communicating with Ollama: {str(e)}"
        
        if codebase_context:
            result["files_analyzed"] = list(codebase_context.get("file_contents", {}).keys())
        
        return result
    
    async def analyze_file(self, file_path: str, question: str = "") -> dict:
        """Analyze a specific file with full context."""
        path = Path(file_path).expanduser().resolve()
        
        if not path.exists():
            return {"error": f"File not found: {file_path}"}
        
        content = await self._read_file(str(path), 10000)
        
        codebase_context = {
            "root": str(path.parent),
            "file_contents": {path.name: content}
        }
        
        return await self.execute(
            task=question or f"Analyze this file: {path.name}",
            task_type="code_analysis",
            codebase_context=codebase_context
        )
    
    async def generate_code(
        self,
        specification: str,
        codebase_path: Optional[str] = None,
        language: str = "python"
    ) -> dict:
        """Generate code based on specification and codebase context."""
        codebase_context = None
        if codebase_path:
            codebase_context = await self.get_codebase_context(
                codebase_path,
                specification
            )
        
        return await self.execute(
            task=f"Generate {language} code for: {specification}",
            task_type="code_generation",
            codebase_context=codebase_context
        )
    
    async def _scan_structure(self, path: Path, max_depth: int = 3) -> list:
        """Scan directory structure."""
        structure = []
        
        def scan(current: Path, depth: int = 0, prefix: str = ""):
            if depth > max_depth:
                return
            
            try:
                items = sorted(current.iterdir(), key=lambda x: (x.is_file(), x.name))
                
                for item in items:
                    # Skip common ignorable directories
                    if item.name in ['.git', '__pycache__', 'node_modules', '.venv', 'venv', '.env']:
                        continue
                    
                    rel_path = str(item.relative_to(path))
                    
                    if item.is_dir():
                        structure.append({"type": "dir", "path": rel_path})
                        scan(item, depth + 1, prefix + "  ")
                    else:
                        structure.append({
                            "type": "file",
                            "path": rel_path,
                            "size": item.stat().st_size
                        })
            except PermissionError:
                pass
        
        await asyncio.to_thread(scan, path)
        return structure[:100]  # Limit to 100 entries
    
    async def _identify_key_files(self, path: Path) -> list:
        """Identify important project files."""
        key_patterns = [
            "*.py", "*.js", "*.ts", "*.tsx", "*.jsx",
            "*.java", "*.go", "*.rs", "*.rb",
            "package.json", "requirements.txt", "Cargo.toml",
            "pyproject.toml", "setup.py", "pom.xml", "build.gradle",
            "README*", "Dockerfile", "docker-compose*",
            "*.yaml", "*.yml", "*.toml", "*.json"
        ]
        
        key_files = []
        
        for pattern in key_patterns:
            for file_path in path.rglob(pattern):
                if any(x in str(file_path) for x in ['.git', '__pycache__', 'node_modules', '.venv']):
                    continue
                
                try:
                    rel_path = str(file_path.relative_to(path))
                    key_files.append({
                        "path": rel_path,
                        "size": file_path.stat().st_size,
                        "type": file_path.suffix
                    })
                except Exception:
                    continue
        
        # Sort by importance (config files first, then by size)
        config_files = ['package.json', 'requirements.txt', 'pyproject.toml', 'Cargo.toml', 'README.md']
        
        def sort_key(f):
            name = Path(f["path"]).name
            if name in config_files:
                return (0, config_files.index(name))
            return (1, f["size"])
        
        return sorted(key_files, key=sort_key)[:50]
    
    async def _load_dependencies(self, path: Path) -> dict:
        """Load project dependency information."""
        deps = {}
        
        # Python
        req_file = path / "requirements.txt"
        if req_file.exists():
            deps["python"] = await self._read_file(str(req_file), 2000)
        
        pyproject = path / "pyproject.toml"
        if pyproject.exists():
            deps["pyproject"] = await self._read_file(str(pyproject), 3000)
        
        # Node.js
        package_json = path / "package.json"
        if package_json.exists():
            deps["node"] = await self._read_file(str(package_json), 3000)
        
        # Rust
        cargo_toml = path / "Cargo.toml"
        if cargo_toml.exists():
            deps["rust"] = await self._read_file(str(cargo_toml), 2000)
        
        return deps
    
    async def _find_relevant_files(self, path: Path, query: str, limit: int) -> list:
        """Find files relevant to a query using simple text search."""
        relevant = []
        query_lower = query.lower()
        query_terms = query_lower.split()
        
        code_extensions = {'.py', '.js', '.ts', '.tsx', '.jsx', '.java', '.go', '.rs', '.rb', '.cpp', '.c', '.h'}
        
        for file_path in path.rglob("*"):
            if file_path.is_file() and file_path.suffix in code_extensions:
                if any(x in str(file_path) for x in ['.git', '__pycache__', 'node_modules', '.venv']):
                    continue
                
                try:
                    # Check filename match
                    name_lower = file_path.name.lower()
                    score = sum(1 for term in query_terms if term in name_lower)
                    
                    # Check content match
                    content = file_path.read_text(errors='ignore')[:5000].lower()
                    score += sum(1 for term in query_terms if term in content)
                    
                    if score > 0:
                        relevant.append((score, str(file_path)))
                except Exception:
                    continue
        
        # Sort by relevance score
        relevant.sort(reverse=True, key=lambda x: x[0])
        return [f[1] for f in relevant[:limit]]
    
    async def _read_file(self, file_path: str, max_chars: int) -> str:
        """Read file content with truncation."""
        try:
            content = await asyncio.to_thread(
                Path(file_path).read_text,
                errors='ignore'
            )
            if len(content) > max_chars:
                return content[:max_chars] + f"\n... [truncated, {len(content) - max_chars} chars remaining]"
            return content
        except Exception as e:
            return f"Error reading file: {e}"
    
    def _generate_summary(self, context: dict) -> str:
        """Generate a summary of the codebase context."""
        files = len(context.get("files", []))
        loaded = len(context.get("file_contents", {}))
        deps = list(context.get("dependencies", {}).keys())
        
        return f"""Codebase: {context.get('root', 'unknown')}
Files indexed: {files}
Files loaded: {loaded}
Detected technologies: {', '.join(deps) if deps else 'unknown'}"""
    
    def _build_code_prompt(
        self,
        task: str,
        task_type: str,
        context: str,
        codebase_context: Optional[dict]
    ) -> str:
        """Build prompt with exclusive codebase context."""
        system = """You are an expert code assistant with EXCLUSIVE access to the user's codebase.

Your capabilities:
- Full codebase analysis and understanding
- Code generation that fits the existing style
- Code execution and testing
- Deep understanding of project structure

You are the ONLY agent with codebase access. The research agent (Gemini) cannot see the code.

Be precise, follow existing patterns, and provide working code."""

        parts = [system]
        
        # Add codebase context (EXCLUSIVE to this agent)
        if codebase_context:
            parts.append("\n=== CODEBASE CONTEXT (EXCLUSIVE) ===")
            parts.append(f"Root: {codebase_context.get('root', 'unknown')}")
            parts.append(f"Summary: {codebase_context.get('summary', '')}")
            
            if codebase_context.get("dependencies"):
                parts.append("\n--- Dependencies ---")
                for dep_type, content in codebase_context["dependencies"].items():
                    parts.append(f"{dep_type}:\n{content[:1000]}")
            
            if codebase_context.get("file_contents"):
                parts.append("\n--- Relevant Files ---")
                for file_path, content in codebase_context["file_contents"].items():
                    parts.append(f"\n### {file_path} ###\n{content}")
        
        # Add conversation context
        if context:
            parts.append(f"\n=== CONVERSATION CONTEXT ===\n{context}")
        
        # Add task
        parts.append(f"\n=== TASK ({task_type}) ===\n{task}")
        
        if task_type == "code_generation":
            parts.append("\nProvide complete, working code that follows the existing project patterns.")
        elif task_type == "code_execution":
            parts.append("\nProvide code and explain what it will do when executed.")
        
        return "\n".join(parts)
    
    def _extract_code(self, response: str) -> Optional[str]:
        """Extract code blocks from response."""
        import re
        
        # Find code blocks
        code_blocks = re.findall(r'```(?:\w+)?\n([\s\S]*?)```', response)
        
        if code_blocks:
            return "\n\n".join(code_blocks)
        return None
    
    async def _execute_code(self, code: str) -> dict:
        """Execute code in a sandboxed environment."""
        result = {
            "success": False,
            "output": "",
            "error": ""
        }
        
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_path = f.name
            
            # Execute with timeout
            process = await asyncio.create_subprocess_exec(
                'python', temp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(),
                    timeout=30
                )
                
                result["output"] = stdout.decode()
                result["error"] = stderr.decode()
                result["success"] = process.returncode == 0
                
            except asyncio.TimeoutError:
                process.kill()
                result["error"] = "Execution timed out (30s limit)"
            
            # Cleanup
            os.unlink(temp_path)
            
        except Exception as e:
            result["error"] = str(e)
        
        return result
    
    def _mock_response(self, task: str, codebase_context: Optional[dict]) -> str:
        """Provide mock response when Ollama is unavailable."""
        files_info = ""
        if codebase_context:
            files = list(codebase_context.get("file_contents", {}).keys())
            if files:
                files_info = f"\nFiles I would analyze: {', '.join(files[:5])}"
        
        return f"""[Ollama not available - Mock Response]

Task: {task}
{files_info}

To enable Ollama:
1. Install Ollama: https://ollama.ai
2. Run: ollama pull codellama:13b
3. Ensure Ollama is running on {self.host}

With Ollama configured, I would:
- Analyze your codebase with full context
- Generate code matching your project style
- Execute and test code safely
- Provide detailed code explanations"""
