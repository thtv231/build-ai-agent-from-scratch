"""Reusable middleware for the TechHub support agents."""

from agents.middleware.customer_scope import customer_scope_guard, verified_customer_prompt
from agents.middleware.fault_tolerance import fault_tolerance_middleware

# ADAPTED COPY: was a plain import. jev_tool_gate needs langchain-typesafe, which is not installed in our
# pinned environment; the Jev bonus is left out of our copy, so JevToolGate is None when the package is missing.
try:
    from agents.middleware.jev_tool_gate import JevToolGate
except ImportError:
    JevToolGate = None

__all__ = ["JevToolGate", "customer_scope_guard", "fault_tolerance_middleware", "verified_customer_prompt"]
