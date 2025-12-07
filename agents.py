"""
Lightweight helper to create three LLM agents + one executor agent:
1) gpt-5.1              -> 默认 https://api.qingyuntop.top/v1（可用 GPT51_BASE_URL 覆盖）
2) grok-4-fast          -> 默认 https://api.qingyuntop.top/v1（可用 GROK_BASE_URL 覆盖）
3) qwen3-vl-flash       -> 默认 https://dashscope.aliyuncs.com/compatible-mode/v1（可用 QWEN_BASE_URL 覆盖）
4) deepseek executor    -> 默认 https://api.deepseek.com/v1（可用 DEEPSEEK_BASE_URL 覆盖）

密钥：
- GPT51_API_KEY   -> gpt-5.1
- GROK_API_KEY    -> grok-4-fast
- DASHSCOPE_API_KEY (or QWEN_API_KEY) -> qwen3-vl-flash
- DEEPSEEK_API_KEY -> deepseek 执行 agent

gpt 与 grok 默认走 qingyuntop 入口；qwen 用 dashscope；如需自定义可设置对应 BASE_URL 环境变量。
"""

import os
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional, Union

from openai import OpenAI

Message = Mapping[str, str]
DEFAULT_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "18"))


@dataclass
class Agent:
    name: str
    model: str
    client: Optional[OpenAI]

    def chat(self, messages: Iterable[Message], **kwargs):
        """Thin wrapper for chat.completions.create."""
        if not self.client:
            raise RuntimeError(f"Agent {self.name} has no API key configured.")
        timeout = kwargs.pop("timeout", None)
        # Prefer explicit params; fall back to env/default.
        if timeout is None:
            timeout = DEFAULT_TIMEOUT
        return self.client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            timeout=timeout,
            **kwargs,
        )


def make_agent(model: str, api_key_env: str, base_env: str, default_base: str) -> Agent:
    api_key = os.getenv(api_key_env, "")
    base_url = os.getenv(base_env, default_base)
    # if not api_key:
    #     raise RuntimeError(f"{api_key_env} is missing")
    if not api_key:
        print(f"Warning: {api_key_env} is missing. Agent {model} will fail if used.")
        return Agent(name=model, model=model, client=None)
        
    client = OpenAI(api_key=api_key, base_url=base_url)
    return Agent(name=model, model=model, client=client)


def _coerce_parts(content) -> str:
    """Best-effort to flatten OpenAI-style content parts into text."""
    parts = []
    for part in content or []:
        if isinstance(part, str):
            parts.append(part)
            continue
        if isinstance(part, Mapping):
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
                continue
            # OpenAI SDK may nest {"type": "text", "text": "..."}
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                parts.append(part["text"])
                continue
        text = getattr(part, "text", None)
        if isinstance(text, str):
            parts.append(text)
    return "\n".join(parts)


def message_text(message) -> str:
    """Extract content, covering string/list/parts (and reasoning_content for compatible models)."""
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        flattened = _coerce_parts(content)
        if flattened:
            return flattened
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning:
        return reasoning
    # Try model_dump() for newer clients
    dump_fn = getattr(message, "model_dump", None)
    if callable(dump_fn):
        data = dump_fn()
        if isinstance(data, Mapping):
            c = data.get("content")
            if isinstance(c, str) and c:
                return c
            if isinstance(c, list):
                flattened = _coerce_parts(c)
                if flattened:
                    return flattened
            r = data.get("reasoning_content")
            if isinstance(r, str) and r:
                return r
    return ""


def build_agents():
    gpt_model = os.getenv("GPT_MODEL", "gpt-5.1")
    # 默认使用 grok-4-fast；如需不同版本可通过 GROK_MODEL 覆盖
    gemini_model = os.getenv("GROK_MODEL", "grok-4-fast")
    qwen_model = os.getenv("QWEN_MODEL", "qwen3-vl-flash")

    gpt = make_agent(gpt_model, "GPT51_API_KEY", "GPT51_BASE_URL", "https://api.qingyuntop.top/v1")
    grok = make_agent(gemini_model, "GROK_API_KEY", "GROK_BASE_URL", "https://api.qingyuntop.top/v1")
    qwen = make_agent(qwen_model, "DASHSCOPE_API_KEY", "QWEN_BASE_URL", os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    return gpt, grok, qwen


def build_executor():
    """Create the execution agent (DeepSeek)."""
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    return make_agent(model, "DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")


if __name__ == "__main__":
    # Example usage (will call real APIs — ensure envs are set)
    gpt51, gemini, qwen = build_agents()
    sample_messages: List[Message] = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Say hello in one sentence."},
    ]
    for agent in (gpt51, gemini, qwen):
        resp = agent.chat(sample_messages, max_tokens=60)
        print(f"[{agent.name}] {message_text(resp.choices[0].message)}")
