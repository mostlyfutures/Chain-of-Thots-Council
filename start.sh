#!/bin/bash

# Chain-of-Thought Multi-Agent System Startup Script

echo "🧠 Chain-of-Thought Multi-Agent System"
echo "======================================="

# Check for virtual environment
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies if needed
if [ ! -f "venv/.installed" ]; then
    echo "📦 Installing dependencies..."
    pip install -r requirements.txt
    touch venv/.installed
fi

# Check for .env file
if [ ! -f ".env" ]; then
    echo "⚠️  No .env file found. Copying from .env.example..."
    cp .env.example .env
    echo "📝 Please edit .env with your GEMINI_API_KEY"
fi

# Check Ollama
echo ""
echo "🔍 Checking services..."
if curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "✅ Ollama is running"
else
    echo "⚠️  Ollama not detected. Code execution will use mock responses."
    echo "   Install from: https://ollama.ai"
fi

# Start the server
echo ""
echo "🚀 Starting server on http://localhost:8000"
echo "   Press Ctrl+C to stop"
echo ""
python app.py
