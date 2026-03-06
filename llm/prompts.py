# Prompts are now defined inline in agents/mcp_agents.py
# This module is kept for backward compatibility

BASE_PROMPT = """Global rules:
1. Use only data provided or retrieved from tools — do not hallucinate.
2. All prices must be in INR (₹).
3. Be concise — running on Groq free tier.
"""
