"""Agent Flight: a flight recorder for AI agents.

Connect an app:        agentflight.wrap(client), @agentflight.tool, @agentflight.agent(...)
Write a native agent:  AgentSpec + ctx.chat() / ctx.tool(), registered with register()
"""

from .agents import AgentSpec, execute, fork, get, record, register, replay
from .model import Run, Step
from .sdk import agent, current_session, flush, init, run, tool, wrap
from .session import Divergence, Session, Tool, ToolError

__all__ = ["AgentSpec", "Divergence", "Run", "Session", "Step", "Tool", "ToolError",
           "agent", "current_session", "execute", "flush", "fork", "get", "init", "record", "register",
           "replay", "run", "tool", "wrap"]
__version__ = "0.2.0"
