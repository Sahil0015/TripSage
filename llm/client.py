import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GENERAL_MODEL = "llama-3.3-70b-versatile"
AGENT_MODEL = "llama-3.1-8b-instant"
TOOL_MODEL = "qwen-qwq-32b"


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Add it to your .env file."
        )
    return Groq(api_key=api_key)
