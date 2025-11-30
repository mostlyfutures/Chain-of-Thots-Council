"""Configuration management for the CoT system."""
import os
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Gemini Configuration
    gemini_api_key: str = Field(default="", env="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-pro", env="GEMINI_MODEL")
    
    # Grok Configuration (xAI)
    grok_api_key: str = Field(default="", env="GROK_API_KEY")
    grok_model: str = Field(default="grok-beta", env="GROK_MODEL")
    
    # Ollama Configuration
    ollama_host: str = Field(default="http://localhost:11434", env="OLLAMA_HOST")
    ollama_model: str = Field(default="codellama:13b", env="OLLAMA_MODEL")
    
    # ChromaDB Configuration
    chroma_persist_directory: str = Field(default="./data/chroma", env="CHROMA_PERSIST_DIRECTORY")
    chroma_collection_name: str = Field(default="cot_conversations", env="CHROMA_COLLECTION_NAME")
    
    # PostgreSQL (optional)
    database_url: str = Field(default="", env="DATABASE_URL")
    
    # MCP Server
    mcp_server_host: str = Field(default="localhost", env="MCP_SERVER_HOST")
    mcp_server_port: int = Field(default=3000, env="MCP_SERVER_PORT")
    
    # Backend
    backend_host: str = Field(default="0.0.0.0", env="BACKEND_HOST")
    backend_port: int = Field(default=8000, env="BACKEND_PORT")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
