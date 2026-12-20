"""An LLM agent that works the claim through the environment's tools, using the Anthropic API.

The loop is plain tool use: the model calls tools, gets results (text, or the
form image for view_document), and ends by calling submit. The environment
enforces the step limit, so a model that never submits just scores zero.
"""

import base64
import os
import time

from claimbench.agents.base import Agent
from claimbench.env import Episode, tool_specs

SYSTEM = """You are a claims examiner at Harbor Health Plan. You get one health insurance claim form per task.

1. Read the claim and extract every field exactly as written. Dates as YYYY-MM-DD. The received date is on
   the RECEIVED stamp. Use an empty string for a prior authorization or diagnosis that's blank on the form.
2. Check the claim against the plan policy using the tools: the NPI check digit, provider enrollment, member
   eligibility on the date of service, timely filing, prior authorization, diagnoses on every line, and totals.
3. Call submit with the fields, a decision (approve, deny, or pend), every reason code that applies, and the
   policy sections you relied on.

Look up the policy before deciding. Don't guess at values you can't read; use the tools to check them."""


def _tool_result(call_id: str, obs: dict) -> dict:
    if obs["type"] == "image":
        data = base64.standard_b64encode(open(obs["path"], "rb").read()).decode()
        content = [{"type": "image", "source": {"type": "base64", "media_type": obs["media_type"], "data": data}}]
    else:
        content = obs["text"]
    return {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": bool(obs.get("is_error"))}


class ClaudeAgent(Agent):
    name = "claude"

    def __init__(self, model: str | None = None, client=None, max_tokens: int = 2500):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("CLAIMBENCH_MODEL", "claude-sonnet-5-5")
        self.max_tokens = max_tokens
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "seconds": 0.0}

    def usage(self) -> dict:
        return dict(self._usage)

    def run(self, ep: Episode) -> None:
        self._usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0, "seconds": 0.0}
        tools = tool_specs(ep.toolset)
        messages = [{"role": "user", "content": f"Task {ep.task.id}: adjudicate this claim. "
                                                 f"You have at most {ep.max_steps} tool calls."}]
        while not ep.done:
            t0 = time.perf_counter()
            resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, temperature=0,
                                               system=SYSTEM, tools=tools, messages=messages)
            self._usage["seconds"] += time.perf_counter() - t0
            self._usage["calls"] += 1
            self._usage["input_tokens"] += resp.usage.input_tokens
            self._usage["output_tokens"] += resp.usage.output_tokens

            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                # A text-only reply still costs a step, so a model that stalls can't loop forever.
                ep.steps += 1
                messages.append({"role": "user", "content": "Use the tools, and finish by calling submit."})
                continue
            results = []
            for c in calls:
                obs = ep.step(c.name, dict(c.input))
                results.append(_tool_result(c.id, obs))
                if ep.done:
                    break
            if not ep.done:
                messages.append({"role": "user", "content": results})
