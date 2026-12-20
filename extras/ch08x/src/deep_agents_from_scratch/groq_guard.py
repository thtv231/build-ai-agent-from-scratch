"""ADDED in the adapted copy (not in the original repo): the guard of 'Agent from Scratch' chapter 8 for Groq.

Groq checks every tool call on its side. When gpt-oss-20b calls a tool the agent does not have, or sends bad
arguments, Groq answers 400 `tool_use_failed` and the run would stop with an error. This guard prints one line,
shows the model the error and asks once more. The original Anthropic model did not need it.
"""

from groq import BadRequestError
from langchain.agents.middleware import wrap_model_call
from langchain_core.messages import HumanMessage


@wrap_model_call
def fix_tool_args(request, handler):
    """Groq rejected the tool call (400): show the model the error and ask once more."""
    try:
        return handler(request)
    except BadRequestError as e:
        error = e.body.get("error", {}).get("message", str(e)) if isinstance(e.body, dict) else str(e)
        print("   guard: tool call rejected ->", error[-90:])
        note = HumanMessage(f"Your tool call was rejected: {error} Call the tool again with valid arguments.")
        return handler(request.override(messages=[*request.messages, note]))
