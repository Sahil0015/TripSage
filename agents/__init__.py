def extract_text_from_response(response_stream) -> str | None:
    """Extract text content from Agno RunResponse object."""
    try:
        if hasattr(response_stream, "content"):
            return response_stream.content
        elif hasattr(response_stream, "messages") and response_stream.messages:
            last_message = response_stream.messages[-1]
            if hasattr(last_message, "content"):
                return last_message.content
            elif isinstance(last_message, dict) and "content" in last_message:
                return last_message["content"]
        elif isinstance(response_stream, str):
            return response_stream
        else:
            return str(response_stream)
    except Exception:
        return None
