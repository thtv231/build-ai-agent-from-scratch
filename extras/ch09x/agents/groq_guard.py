"""ADDED in the adapted copy (not in the original repo): the two guards of 'Agent from Scratch' chapters 8-9 for Groq.

`fix_tool_args` (below) and `keep_going` (at the end).

Groq checks every tool call on its side. When gpt-oss-20b calls a tool the agent does not have, or sends bad
arguments, Groq answers 400 `tool_use_failed` and the run would stop with an error. This guard prints one line,
shows the model the error and asks once more. The original OpenAI / Anthropic models did not need it.
Sync and async hooks: subagents dispatched from interpreter code run async.
"""

from groq import BadRequestError
from langchain.agents.middleware import AgentMiddleware, after_model
from langchain_core.messages import HumanMessage


def _retry_note(e: BadRequestError) -> HumanMessage:
    error = e.body.get("error", {}).get("message", str(e)) if isinstance(e.body, dict) else str(e)
    print("   guard: tool call rejected ->", error[-90:])
    return HumanMessage(f"Your tool call was rejected: {error} Call the tool again with valid arguments.")


class FixToolArgs(AgentMiddleware):
    """Groq rejected the tool call (400): show the model the error and ask once more."""

    def wrap_model_call(self, request, handler):
        try:
            return handler(request)
        except BadRequestError as e:
            return handler(request.override(messages=[*request.messages, _retry_note(e)]))

    async def awrap_model_call(self, request, handler):
        try:
            return await handler(request)
        except BadRequestError as e:
            return await handler(request.override(messages=[*request.messages, _retry_note(e)]))


fix_tool_args = FixToolArgs()


@after_model(can_jump_to=["model"])
def keep_going(state, runtime):
    """An empty reply with no tool call: ask the model to continue (at most twice).

    gpt-oss on Groq sometimes ends with an empty message after its tool calls. A specialist that
    returns "" makes the main agent dispatch the same task again and again.
    """
    last = state["messages"][-1]
    nudges = sum(m.type == "human" and m.text.startswith("(empty reply)") for m in state["messages"])
    if last.type == "ai" and not last.tool_calls and not last.text.strip() and nudges < 2:
        print("   guard: empty reply -> continue")
        return {"messages": [HumanMessage("(empty reply) Continue the task and give your full answer.")], "jump_to": "model"}
