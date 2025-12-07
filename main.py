"""
Entry point to either chat with a selected agent or serve the captcha demo.

Usage examples:
  # Chat modes
  python main.py chat --agent gpt51 --message "你好"
  python main.py chat --agent gemini --message "给我一句鼓励的话"
  python main.py chat --agent qwen   --message "简单介绍一下你自己"

  # Serve captcha (serves index.html in this repo)
  python main.py captcha --host 127.0.0.1 --port 8000 --open

Environment variables (see agents.py for defaults):
  GPT51_API_KEY / GPT51_BASE_URL
  GROK_API_KEY / GROK_BASE_URL
  DASHSCOPE_API_KEY / QWEN_BASE_URL
"""

import argparse
import functools
import http.server
import json
import os
import re
import socketserver
import webbrowser
from pathlib import Path
from typing import List, Mapping

from agents import Agent, build_agents, build_executor, message_text


def pick_agent(name: str, agents: List[Agent]) -> Agent:
    aliases = {
        "gpt51": ["gpt-5.1"],
        "gpt-5.1": ["gpt-5.1"],
        "grok": ["grok-4-fast"],
        "grok-4-fast": ["grok-4-fast"],
        "qwen": ["qwen3-vl-flash"],
        "qwen3-vl-flash": ["qwen3-vl-flash"],
    }
    candidates = aliases.get(name.lower(), [name])
    for key in candidates:
        for a in agents:
            if a.model == key:
                return a
    raise ValueError(f"Agent {name} not found")


def run_chat(agent_name: str, message: str, max_tokens: int) -> None:
    gpt51, gemini, qwen = build_agents()
    agent = pick_agent(agent_name, [gpt51, gemini, qwen])
    messages: List[Mapping[str, str]] = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": message},
    ]
    resp = agent.chat(messages, max_tokens=max_tokens)
    print(f"[{agent.model}] {message_text(resp.choices[0].message)}")


def run_captcha(host: str, port: int, should_open: bool) -> None:
    root = Path(__file__).parent.resolve()
    gpt, gemini, qwen = build_agents()
    executor = build_executor()
    req_timeout = float(os.getenv("LLM_TIMEOUT", "18"))
    reason_tokens = int(os.getenv("LLM_REASON_MAX", "64"))

    class LLMHandler(http.server.SimpleHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/api/solve-text-captcha":
                self.handle_text_captcha()
            elif self.path == "/api/solve-shape-captcha":
                self.handle_shape_captcha()
            elif self.path == "/api/solve-slider-captcha":
                self.handle_slider_captcha()
            elif self.path == "/api/solve-click-captcha":
                self.handle_click_captcha()
            elif self.path == "/api/solve-math-captcha":
                self.handle_math_captcha()
            elif self.path == "/api/solve-three-captcha":
                self.handle_three_captcha()
            elif self.path == "/api/solve-logic-captcha":
                self.handle_logic_captcha()
            elif self.path == "/api/solve-drag-captcha":
                self.handle_drag_captcha()
            elif self.path == "/api/solve-order-captcha":
                self.handle_order_captcha()
            elif self.path == "/api/solve-semantic-captcha":
                self.handle_semantic_captcha()
            else:
                self.send_error(404, "Not Found")

        def handle_text_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                image = data.get("image")
                if not image:
                    self.send_error(400, "Missing image")
                    return

                def normalize(ans: str) -> str:
                    primary = (ans or "").split("|", 1)[0]
                    return "".join(ch for ch in primary.upper() if ch.isalnum())

                def ask(agent: Agent, who: str):
                    """Only vision-based solving: send image_url; no textual hints to avoid泄露答案。"""

                    def majority_vote(votes: dict) -> str:
                        pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                        if not pool:
                            return ""
                        counts = {}
                        for v in pool:
                            counts[v] = counts.get(v, 0) + 1
                        best = max(counts.items(), key=lambda kv: kv[1])
                        return best[0] if best[1] >= 2 else ""

                    def flatten_parts(parts):
                        out = []
                        for part in parts or []:
                            if isinstance(part, str):
                                out.append(part)
                                continue
                            if isinstance(part, Mapping):
                                if part.get("type") == "text" and isinstance(part.get("text"), str):
                                    out.append(part["text"])
                                    continue
                                txt = part.get("text")
                                if isinstance(txt, str):
                                    out.append(txt)
                                    continue
                            txt = getattr(part, "text", None)
                            if isinstance(txt, str):
                                out.append(txt)
                        return "".join(out)

                    def stream_once(payload):
                        try:
                            stream = agent.client.chat.completions.create(
                                messages=payload, model=agent.model, max_tokens=reason_tokens, stream=True, timeout=req_timeout
                            )
                        except Exception as e:
                            return f"ERROR:stream:{e}"
                        chunks = []
                        try:
                            for chunk in stream:
                                choice = getattr(chunk, "choices", []) or []
                                if not choice:
                                    continue
                                delta = getattr(choice[0], "delta", None)
                                if not delta:
                                    continue
                                content = getattr(delta, "content", None)
                                if isinstance(content, str):
                                    chunks.append(content)
                                elif isinstance(content, list):
                                    flat = flatten_parts(content)
                                    if flat:
                                        chunks.append(flat)
                                reasoning = getattr(delta, "reasoning_content", None)
                                if isinstance(reasoning, str):
                                    chunks.append(reasoning)
                        except Exception as e:
                            return f"ERROR:stream:{e}"
                        return "".join(chunks).strip() or "ERROR:stream:empty"

                    def run_once(payload):
                        resp = agent.chat(payload, max_tokens=reason_tokens, timeout=req_timeout)
                        choices = getattr(resp, "choices", []) or []
                        if not choices:
                            return "ERROR:no choices", "ERROR:no choices"
                        message = getattr(choices[0], "message", None)
                        if not message:
                            dump_fn = getattr(choices[0], "model_dump", None)
                            dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                            return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                        raw = message_text(message).strip()
                        if not raw:
                            streamed = stream_once(payload)
                            if streamed and not streamed.startswith("ERROR:stream"):
                                return normalize(streamed), streamed
                            dump_fn = getattr(message, "model_dump", None)
                            dumped = dump_fn() if callable(dump_fn) else str(message)
                            raw = f"ERROR:empty content | dump={dumped}"
                        return normalize(raw), raw

                    try:
                        base_messages = [
                            {
                                "role": "system",
                                "content": "You are an OCR assistant for images. First output the uppercase letters/numbers guess (no spaces), then add a short reason in Chinese after ' | '.",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "读取图片中的字符。先给出纯大写字母数字（不要空格），再加上“ | ”后跟简短理由，例：AB12C | 顶部类似 AB，末尾像 C。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(base_messages)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(base_messages)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        if "ERROR:empty content" in raw or "ERROR:no message" in raw or "ERROR:no choices" in raw:
                            alt_messages = [
                                {
                                    "role": "system",
                                    "content": "You are an OCR assistant for images. First output the uppercase letters/numbers guess (no spaces), then add a short reason in Chinese after ' | '.",
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": "读取图片中的字符。先给出纯大写字母数字（不要空格），再加上“ | ”后跟简短理由。",
                                        },
                                        {"type": "image_url", "image_url": image},  # 部分网关要求直接传字符串
                                    ],
                                },
                            ]
                            norm_alt, raw_alt = run_once(alt_messages)
                            return (norm_alt, raw_alt) if raw_alt and not raw_alt.startswith("ERROR:empty content") else (norm, raw)
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    """让三位 agent 看到彼此候选后再次给出共识建议。"""
                    discussion = {}
                    raw_map = {}
                    for name, agent in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three OCR analysts. Compete to give the most accurate uppercase OCR guess (no spaces). Do not average or appease; rely on the image and justify briefly after ' | '.",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}",
                                },
                            ]
                            resp = agent.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            choices = getattr(resp, "choices", []) or []
                            if not choices:
                                discussion[name] = "ERROR:no choices"
                                raw_map[name] = "ERROR:no choices"
                                continue
                            message = getattr(choices[0], "message", None)
                            if not message:
                                dump_fn = getattr(choices[0], "model_dump", None)
                                dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                                discussion[name] = "ERROR:no message"
                                raw_map[name] = f"ERROR:no message | dump={dumped}"
                                continue
                            raw = message_text(message).strip()
                            if not raw:
                                # 某些模型偶发空响应，退回上一轮候选以避免 ERROR 信号干扰共识流程
                                fallback = proposals.get(name, "")
                                if fallback:
                                    raw = fallback
                                else:
                                    dump_fn = getattr(message, "model_dump", None)
                                    dumped = dump_fn() if callable(dump_fn) else str(message)
                                    raw = f"ERROR:empty content | dump={dumped}"
                            discussion[name] = normalize(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                gpt_ans, gpt_raw = ask(gpt, "GPTAgent")
                gem_ans, gem_raw = ask(gemini, "GrokAgent")
                qwen_ans, qwen_raw = ask(qwen, "QwenAgent")
                transcript = [
                    "GPTAgent: 收到验证码，开始视觉识别...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到验证码，开始视觉识别...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到验证码，开始视觉识别...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if vals and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = f"""Three teammates reached consensus on a captcha: {initial_consensus}. Verify and output only that uppercase string without any commentary, spaces, or punctuation. If it looks invalid, output ERROR."""
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize captcha answers. Output only the final uppercase string with no commentary."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=16,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = normalize(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3

                    def private_vote(agent: Agent, who: str, proposals_snapshot: dict, prior_lines: list):
                        """Each agent给出终票，不可见其他终票；输出 验证码|理由。"""
                        try:
                            context = "\n".join(prior_lines[-30:])
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three OCR analysts. Cast your private final OCR guess. Output uppercase letters/numbers (no spaces), then ' | ' and a brief visual reason. Optimize for correctness, not harmony; ignore others' votes.",
                                },
                                {
                                    "role": "user",
                                    "content": f"当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}",
                                },
                            ]
                            resp = agent.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            choices = getattr(resp, "choices", []) or []
                            if not choices:
                                return "ERROR:no choices", "ERROR:no choices"
                            message = getattr(choices[0], "message", None)
                            if not message:
                                dump_fn = getattr(choices[0], "model_dump", None)
                                dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                                return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                            raw = message_text(message).strip()
                            if not raw:
                                dump_fn = getattr(message, "model_dump", None)
                                dumped = dump_fn() if callable(dump_fn) else str(message)
                                raw = f"ERROR:empty content | dump={dumped}"
                            return normalize(raw), raw
                        except Exception as e:
                            return f"ERROR:{e}", f"ERROR:{e}"

                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent, name, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = f"""Three teammates reached consensus on a captcha: {consensus}. Verify and output only that uppercase string without any commentary, spaces, or punctuation. If it looks invalid, output ERROR."""
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize captcha answers. Output only the final uppercase string with no commentary."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=16,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = normalize(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-text-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_shape_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                image = data.get("image")
                instruction = data.get("instruction", "")
                if not image:
                    self.send_error(400, "Missing image")
                    return
                if not instruction:
                    self.send_error(400, "Missing instruction")
                    return

                def normalize_nums(ans: str) -> str:
                    primary = (ans or "").split("|", 1)[0]
                    digits = re.findall(r"[1-9]", primary)
                    uniq = sorted(set(digits), key=lambda x: int(x))
                    return " ".join(uniq)

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    # 原规则：至少2票一致；新增：若只有一个有效答案，其它均错误/超时，采用唯一有效答案
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return ""

                def flatten_parts(parts):
                    out = []
                    for part in parts or []:
                        if isinstance(part, str):
                            out.append(part)
                            continue
                        if isinstance(part, Mapping):
                            if part.get("type") == "text" and isinstance(part.get("text"), str):
                                out.append(part["text"])
                                continue
                            txt = part.get("text")
                            if isinstance(txt, str):
                                out.append(txt)
                                continue
                        txt = getattr(part, "text", None)
                        if isinstance(txt, str):
                            out.append(txt)
                    return "".join(out)

                def stream_once(agent_obj: Agent, payload):
                    try:
                        stream = agent_obj.client.chat.completions.create(
                            messages=payload, model=agent_obj.model, max_tokens=reason_tokens, stream=True, timeout=req_timeout
                        )
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    chunks = []
                    try:
                        for chunk in stream:
                            choice = getattr(chunk, "choices", []) or []
                            if not choice:
                                continue
                            delta = getattr(choice[0], "delta", None)
                            if not delta:
                                continue
                            content = getattr(delta, "content", None)
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                flat = flatten_parts(content)
                                if flat:
                                    chunks.append(flat)
                            reasoning = getattr(delta, "reasoning_content", None)
                            if isinstance(reasoning, str):
                                chunks.append(reasoning)
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    return "".join(chunks).strip() or "ERROR:stream:empty"

                def run_once(agent_obj: Agent, payload):
                    resp = agent_obj.chat(payload, max_tokens=reason_tokens, timeout=req_timeout)
                    choices = getattr(resp, "choices", []) or []
                    if not choices:
                        return "ERROR:no choices", "ERROR:no choices"
                    message = getattr(choices[0], "message", None)
                    if not message:
                        dump_fn = getattr(choices[0], "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                        return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                    raw = message_text(message).strip()
                    if not raw:
                        streamed = stream_once(agent_obj, payload)
                        if streamed and not streamed.startswith("ERROR:stream"):
                            return normalize_nums(streamed), streamed
                        dump_fn = getattr(message, "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(message)
                        raw = f"ERROR:empty content | dump={dumped}"
                    return normalize_nums(raw), raw

                def ask(agent_obj: Agent, who: str):
                    """Only vision-based solving: send image_url; no textual hints to avoid泄露答案。"""
                    try:
                        base_messages = [
                            {
                                "role": "system",
                                "content": "You are an OCR assistant for 3x3 grid images. Return only the cell numbers that satisfy the task. Numbers 1-9 go row-major top-left to bottom-right. Output format: '1 3 5 | 简短理由'。",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"题目：{instruction}。九宫格编号从左到右、从上到下 1-9。请给出所有符合条件的编号，按升序空格分隔，然后加上“ | ”和理由。不要自行猜测数量。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, base_messages)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, base_messages)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        if any(tag in raw for tag in ["ERROR:empty content", "ERROR:no message", "ERROR:no choices"]):
                            alt_messages = [
                                {
                                    "role": "system",
                                    "content": "You are an OCR assistant for 3x3 grid images. Return only the cell numbers that satisfy the task. Numbers 1-9 go row-major top-left to bottom-right. Output format: '1 3 5 | 简短理由'。",
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": f"题目：{instruction}。九宫格编号从左到右、从上到下 1-9。请给出所有符合条件的编号，按升序空格分隔，然后加上“ | ”和理由。不要自行猜测数量。",
                                        },
                                        {"type": "image_url", "image_url": image},
                                    ],
                                },
                            ]
                            norm_alt, raw_alt = run_once(agent_obj, alt_messages)
                            return (norm_alt, raw_alt) if raw_alt and not raw_alt.startswith("ERROR:empty content") else (norm, raw)
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    """让三位 agent 看到彼此候选后再次给出共识建议。"""
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three OCR analysts. Compete to give the most accurate cell numbers (space-separated, 1-9 row-major). Do not average/appease; pick what the image shows and justify briefly after ' | '.",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，三人候选（空格分隔编号）：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            choices = getattr(resp, "choices", []) or []
                            if not choices:
                                discussion[name] = "ERROR:no choices"
                                raw_map[name] = "ERROR:no choices"
                                continue
                            message = getattr(choices[0], "message", None)
                            if not message:
                                dump_fn = getattr(choices[0], "model_dump", None)
                                dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                                discussion[name] = "ERROR:no message"
                                raw_map[name] = f"ERROR:no message | dump={dumped}"
                                continue
                            raw = message_text(message).strip()
                            if not raw:
                                # 回退到当前提案，避免空字符串导致 ERROR 流入讨论
                                fallback = proposals.get(name, "")
                                if fallback:
                                    raw = fallback
                                else:
                                    dump_fn = getattr(message, "model_dump", None)
                                    dumped = dump_fn() if callable(dump_fn) else str(message)
                                    raw = f"ERROR:empty content | dump={dumped}"
                            discussion[name] = normalize_nums(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def private_vote(agent_obj: Agent, who: str, proposals_snapshot: dict, prior_lines: list):
                    """Each agent给出终票，不可见其他终票；输出 编号|理由。"""
                    try:
                        context = "\n".join(prior_lines[-30:])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are one of three OCR analysts. Cast your private final grid answer. Output space-separated numbers (1-9 row-major top-left to bottom-right, ascending, no other text), then ' | ' and a brief visual reason. Optimize for accuracy, not harmony; ignore others' votes.",
                            },
                            {
                                "role": "user",
                                "content": f"当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}\n不要根据数量猜测，多看图。",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        choices = getattr(resp, "choices", []) or []
                        if not choices:
                            return "ERROR:no choices", "ERROR:no choices"
                        message = getattr(choices[0], "message", None)
                        if not message:
                            dump_fn = getattr(choices[0], "model_dump", None)
                            dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                            return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                        raw = message_text(message).strip()
                        if not raw:
                            dump_fn = getattr(message, "model_dump", None)
                            dumped = dump_fn() if callable(dump_fn) else str(message)
                            raw = f"ERROR:empty content | dump={dumped}"
                        return normalize_nums(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt, "GPTAgent")
                gem_ans, gem_raw = ask(gemini, "GrokAgent")
                qwen_ans, qwen_raw = ask(qwen, "QwenAgent")
                transcript = [
                    "GPTAgent: 收到九宫格，开始视觉识别...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到九宫格，开始视觉识别...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到九宫格，开始视觉识别...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = f"""Three teammates reached consensus on grid numbers: {initial_consensus}. Verify and output only those numbers (space-separated ascending, no commentary). If invalid, output ERROR."""
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize captcha answers. Output only the space-separated numbers with no commentary."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = normalize_nums(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, name, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = f"""Three teammates reached consensus on grid numbers: {consensus}. Verify and output only those numbers (space-separated ascending, no commentary). If invalid, output ERROR."""
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize captcha answers. Output only the space-separated numbers with no commentary."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = normalize_nums(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-shape-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)


        def handle_slider_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                image = data.get("image")
                instruction = data.get("instruction", "")
                if not image:
                    self.send_error(400, "Missing image")
                    return
                if not instruction:
                    self.send_error(400, "Missing instruction")
                    return

                def parse_delta(text: str) -> str:
                    if text and "<html" in text.lower() and "bad gateway" in text.lower():
                        return "ERROR:bad gateway"
                    match = re.search(r"[-+]?\d+(?:\.\d+)?", text or "")
                    if not match:
                        return "ERROR:no delta"
                    num = float(match.group(0))
                    return f"{num:+.2f}".rstrip("0").rstrip(".")  # keep sign

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    # 若仅有一个有效答案或全是唯一票，返回任一有效值，避免因单点失败落成 ERROR
                    if len(counts) == 1:
                        return best[0]
                    return pool[0]

                def flatten_parts(parts):
                    out = []
                    for part in parts or []:
                        if isinstance(part, str):
                            out.append(part)
                            continue
                        if isinstance(part, Mapping):
                            if part.get("type") == "text" and isinstance(part.get("text"), str):
                                out.append(part["text"])
                                continue
                            txt = part.get("text")
                            if isinstance(txt, str):
                                out.append(txt)
                                continue
                        txt = getattr(part, "text", None)
                        if isinstance(txt, str):
                            out.append(txt)
                    return "".join(out)

                def stream_once(agent_obj: Agent, payload):
                    try:
                        stream = agent_obj.client.chat.completions.create(
                            messages=payload, model=agent_obj.model, max_tokens=reason_tokens, stream=True, timeout=req_timeout
                        )
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    chunks = []
                    try:
                        for chunk in stream:
                            choice = getattr(chunk, "choices", []) or []
                            if not choice:
                                continue
                            delta = getattr(choice[0], "delta", None)
                            if not delta:
                                continue
                            content = getattr(delta, "content", None)
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                flat = flatten_parts(content)
                                if flat:
                                    chunks.append(flat)
                            reasoning = getattr(delta, "reasoning_content", None)
                            if isinstance(reasoning, str):
                                chunks.append(reasoning)
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    return "".join(chunks).strip() or "ERROR:stream:empty"

                def run_once(agent_obj: Agent, payload):
                    resp = agent_obj.chat(payload, max_tokens=reason_tokens, timeout=req_timeout)
                    choices = getattr(resp, "choices", []) or []
                    if not choices:
                        return "ERROR:no choices", "ERROR:no choices"
                    message = getattr(choices[0], "message", None)
                    if not message:
                        dump_fn = getattr(choices[0], "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                        return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                    raw = message_text(message).strip()
                    if not raw:
                        streamed = stream_once(agent_obj, payload)
                        if streamed and not streamed.startswith("ERROR:stream"):
                            return parse_delta(streamed), streamed
                        dump_fn = getattr(message, "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(message)
                        raw = f"ERROR:empty content | dump={dumped}"
                    return parse_delta(raw), raw

                def ask(agent_obj: Agent):
                    try:
                        base_messages = [
                            {
                                "role": "system",
                                "content": "You are a slider alignment assistant. Origin is the slider knob center (value 0). X axis goes right (positive), left is negative. Unit=1% of the track width. The provided image shows an X axis with ticks (e.g., -100% to +100%). Return signed delta in % to align with the gap. Format: +3.5 | 简短理由。Positive=move right, negative=move left.",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"{instruction}。原点=当前滑块中心，右为正、左为负，轨道总长=100 个单位（每单位=1% 轨道宽度）。图中已标注 X 轴刻度，请直接输出需要移动的距离（单位：百分比），格式示例：+3.0 | 缺口在右侧约 3%。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, base_messages)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, base_messages)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        if any(tag in raw for tag in ["ERROR:empty content", "ERROR:no message", "ERROR:no choices"]):
                            alt_messages = [
                                {
                                    "role": "system",
                                    "content": "You are a slider alignment assistant. Origin is the slider knob center (value 0). X axis goes right (positive), left is negative. Unit=1% of the track width. The provided image shows an X axis with ticks (e.g., -100% to +100%). Return signed delta in % to align with the gap. Format: +3.5 | 简短理由。Positive=move right, negative=move left.",
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": f"{instruction}。原点=当前滑块中心，右为正、左为负，轨道总长=100 个单位（每单位=1% 轨道宽度）。图中已标注 X 轴刻度，请直接输出需要移动的距离（单位：百分比），格式示例：+3.0 | 缺口在右侧约 3%。",
                                        },
                                        {"type": "image_url", "image_url": image},
                                    ],
                                },
                            ]
                            norm_alt, raw_alt = run_once(agent_obj, alt_messages)
                            return (norm_alt, raw_alt) if raw_alt and not raw_alt.startswith("ERROR:empty content") else (norm, raw)
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three slider analysts. Compete to give the most accurate signed delta (percent). Do not average or appease; pick the visually correct move and justify briefly after ' | '. Positive=move right, negative=move left.",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            choices = getattr(resp, "choices", []) or []
                            if not choices:
                                discussion[name] = "ERROR:no choices"
                                raw_map[name] = "ERROR:no choices"
                                continue
                            message = getattr(choices[0], "message", None)
                            if not message:
                                dump_fn = getattr(choices[0], "model_dump", None)
                                dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                                discussion[name] = "ERROR:no message"
                                raw_map[name] = f"ERROR:no message | dump={dumped}"
                                continue
                            raw = message_text(message).strip()
                            if not raw:
                                # 某些模型会偶发空响应，回退到当前提案避免 ERROR 干扰共识
                                fallback = proposals.get(name, "")
                                if fallback:
                                    raw = fallback
                                else:
                                    dump_fn = getattr(message, "model_dump", None)
                                    dumped = dump_fn() if callable(dump_fn) else str(message)
                                    raw = f"ERROR:empty content | dump={dumped}"
                            discussion[name] = parse_delta(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        payload = [
                            {
                                "role": "system",
                                "content": "You are one of three slider analysts. Cast your private final delta (percent). Output signed delta like +3.0 then ' | ' and a brief visual reason. Optimize for accuracy; ignore others' final votes. Positive=move right, negative=move left.",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"{instruction}。当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}。\n讨论记录节选：\n{context}\n请输出签名位移（例如 +3.0）后跟理由。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, payload)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, payload)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到滑块图，开始视觉识别...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到滑块图，开始视觉识别...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到滑块图，开始视觉识别...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = f"""Three teammates reached consensus on slider delta: {initial_consensus}. Verify and output only that signed delta in percent (e.g., +3.0 or -2.5), no commentary. If invalid, output ERROR."""
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize slider deltas. Output only the signed percent number with no commentary."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_delta(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = f"""Three teammates reached consensus on slider delta: {consensus}. Verify and output only that signed delta in percent (e.g., +3.0 or -2.5), no commentary. If invalid, output ERROR."""
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize slider deltas. Output only the signed percent number with no commentary."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_delta(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-slider-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_click_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                image = data.get("image")
                instruction = data.get("instruction", "")
                if not image:
                    self.send_error(400, "Missing image")
                    return
                if not instruction:
                    self.send_error(400, "Missing instruction")
                    return

                def parse_point(text: str) -> str:
                    if text and "<html" in text.lower() and "bad gateway" in text.lower():
                        return "ERROR:bad gateway"
                    nums = re.findall(r"-?\d+(?:\.\d+)?", text or "")
                    if len(nums) < 2:
                        return "ERROR:no point"
                    x = float(nums[0])
                    y = float(nums[1])
                    def fmt(v: float) -> str:
                        s = f"{v:.1f}".rstrip("0").rstrip(".")
                        return s if "." in s else s
                    return f"{fmt(x)},{fmt(y)}"

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return pool[0]

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def flatten_parts(parts):
                    out = []
                    for part in parts or []:
                        if isinstance(part, str):
                            out.append(part)
                            continue
                        if isinstance(part, Mapping):
                            if part.get("type") == "text" and isinstance(part.get("text"), str):
                                out.append(part["text"])
                                continue
                            txt = part.get("text")
                            if isinstance(txt, str):
                                out.append(txt)
                                continue
                        txt = getattr(part, "text", None)
                        if isinstance(txt, str):
                            out.append(txt)
                    return "".join(out)

                def stream_once(agent_obj: Agent, payload):
                    try:
                        stream = agent_obj.client.chat.completions.create(
                            messages=payload, model=agent_obj.model, max_tokens=reason_tokens, stream=True, timeout=req_timeout
                        )
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    chunks = []
                    try:
                        for chunk in stream:
                            choice = getattr(chunk, "choices", []) or []
                            if not choice:
                                continue
                            delta = getattr(choice[0], "delta", None)
                            if not delta:
                                continue
                            content = getattr(delta, "content", None)
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                flat = flatten_parts(content)
                                if flat:
                                    chunks.append(flat)
                            reasoning = getattr(delta, "reasoning_content", None)
                            if isinstance(reasoning, str):
                                chunks.append(reasoning)
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    return "".join(chunks).strip() or "ERROR:stream:empty"

                def run_once(agent_obj: Agent, payload):
                    resp = agent_obj.chat(payload, max_tokens=reason_tokens, timeout=req_timeout)
                    choices = getattr(resp, "choices", []) or []
                    if not choices:
                        return "ERROR:no choices", "ERROR:no choices"
                    message = getattr(choices[0], "message", None)
                    if not message:
                        dump_fn = getattr(choices[0], "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                        return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                    raw = message_text(message).strip()
                    if not raw:
                        streamed = stream_once(agent_obj, payload)
                        if streamed and not streamed.startswith("ERROR:stream"):
                            return parse_point(streamed), streamed
                        dump_fn = getattr(message, "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(message)
                        raw = f"ERROR:empty content | dump={dumped}"
                    return parse_point(raw), raw

                def ask(agent_obj: Agent):
                    try:
                        base_messages = [
                            {
                                "role": "system",
                                "content": "You are a visual click assistant. The canvas has a coordinate axis: origin at bottom-left (0,0), X to the right, Y upward. Units are pixels. Canvas size is about 320x200. The axis is drawn on the image. Return the single click coordinate as 'x,y | 简短理由'.",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"{instruction}。请给出需要点击的坐标（像素），格式示例：120,45 | 目标圆心。注意原点在左下角，Y 轴向上。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, base_messages)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, base_messages)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        if any(tag in raw for tag in ["ERROR:empty content", "ERROR:no message", "ERROR:no choices"]):
                            alt_messages = [
                                {
                                    "role": "system",
                                    "content": "You are a visual click assistant. The canvas has a coordinate axis: origin at bottom-left (0,0), X to the right, Y upward. Units are pixels. Canvas size is about 320x200. The axis is drawn on the image. Return the single click coordinate as 'x,y | 简短理由'.",
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": f"{instruction}。请给出需要点击的坐标（像素），格式示例：120,45 | 目标圆心。注意原点在左下角，Y 轴向上。",
                                        },
                                        {"type": "image_url", "image_url": image},
                                    ],
                                },
                            ]
                            norm_alt, raw_alt = run_once(agent_obj, alt_messages)
                            return (norm_alt, raw_alt) if raw_alt and not raw_alt.startswith("ERROR:empty content") else (norm, raw)
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are one of three click analysts. Compete to give the most accurate pixel coordinate. "
                                        "Speak like a human teammate: explain why your point is better, mention what you observed (shape, color, relative position). "
                                        "Do not just echo numbers; give reasoning after the coordinate. "
                                        "Origin at bottom-left, unit=pixels. Do not average—pick the visually correct single coordinate. "
                                        "Format: x,y | 简短理由。"
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": (
                                        f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。\n"
                                        "请先给出你认为最准确的坐标，再用一句话解释为什么（例如形状在哪、颜色、相对轴/其他图形的位置等）。"
                                    ),
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            choices = getattr(resp, "choices", []) or []
                            if not choices:
                                discussion[name] = "ERROR:no choices"
                                raw_map[name] = "ERROR:no choices"
                                continue
                            message = getattr(choices[0], "message", None)
                            if not message:
                                dump_fn = getattr(choices[0], "model_dump", None)
                                dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                                discussion[name] = "ERROR:no message"
                                raw_map[name] = f"ERROR:no message | dump={dumped}"
                                continue
                            raw = message_text(message).strip()
                            if not raw:
                                # 尝试带图片重试，避免空响应
                                retry_payload = [
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are one of three click analysts. Compete to give the most accurate pixel coordinate. "
                                            "Format: x,y | 简短理由。Origin at bottom-left, pixels."
                                        ),
                                    },
                                    {
                                        "role": "user",
                                        "content": [
                                            {
                                                "type": "text",
                                                "text": (
                                                    f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, "
                                                    f"Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。"
                                                    "请给出你认为最准确的坐标，并说明理由。"
                                                ),
                                            },
                                            {"type": "image_url", "image_url": {"url": image}},
                                        ],
                                    },
                                ]
                                retry_norm, retry_raw = run_once(agent_obj, retry_payload)
                                if retry_raw and not retry_raw.startswith("ERROR"):
                                    raw = retry_raw
                                else:
                                    dump_fn = getattr(message, "model_dump", None)
                                    dumped = dump_fn() if callable(dump_fn) else str(message)
                                    raw = f"ERROR:empty content | dump={dumped}"
                            discussion[name] = parse_point(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        payload = [
                            {
                                "role": "system",
                                "content": (
                                    "You are one of three click analysts. Cast your private final coordinate. "
                                    "Speak concisely but include a human-like rationale after the coordinate. "
                                    "Format: x,y | 简短理由（说明你为何选择该点，如颜色、形状、相对轴或其他元素的位置）。 "
                                    "Origin at bottom-left, unit=pixels. Ignore teammates' final votes; aim for accuracy."
                                ),
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": f"{instruction}。当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}。\n讨论记录节选：\n{context}\n返回坐标示例：120,45 | 目标圆心。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, payload)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, payload)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到点击题，开始视觉识别...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到点击题，开始视觉识别...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到点击题，开始视觉识别...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on click coordinate: {initial_consensus}. "
                        "You are the executor. First output the coordinate as 'x,y' (origin bottom-left, pixels), "
                        "then after ' | ' briefly state the action you will perform (e.g., click x,y). "
                        "Do not add anything else. If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {
                                "role": "system",
                                "content": (
                                    "You finalize click coordinates and describe the action. "
                                    "Format strictly: x,y | action. If invalid, output ERROR."
                                ),
                            },
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_point(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on click coordinate: {consensus}. "
                                "You are the executor. First output the coordinate as 'x,y' (origin bottom-left, pixels), "
                                "then after ' | ' briefly state the action you will perform (e.g., click x,y). "
                                "Do not add anything else. If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {
                                        "role": "system",
                                        "content": (
                                            "You finalize click coordinates and describe the action. "
                                            "Format strictly: x,y | action. If invalid, output ERROR."
                                        ),
                                    },
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_point(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-click-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_math_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                question = data.get("question", "")
                if not question:
                    self.send_error(400, "Missing question")
                    return

                def parse_ans(text: str) -> str:
                    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
                    return m.group(0) if m else "ERROR:no number"

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    return best[0] if best[1] >= 2 else ""

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def ask(agent_obj: Agent):
                    try:
                        messages = [
                            {"role": "system", "content": "You are a concise math solver. Output only the numeric answer, then ' | ' and a short reason."},
                            {"role": "user", "content": f"{question}\n请直接给出数字答案，格式：123 | 简短理由。"},
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        norm = parse_ans(raw)
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three math solvers. Compete to give the most accurate numeric answer. Speak like a human teammate with a brief rationale after the number. Format: 123 | reason.",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。请给出你的数值答案与理由。",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw = message_text(resp.choices[0].message).strip()
                            if not raw:
                                raw = "ERROR:empty content"
                            discussion[name] = parse_ans(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are one of three math solvers. Cast your private final numeric answer. Format: 123 | 简短理由。Ignore others' final votes; aim for accuracy.",
                            },
                            {
                                "role": "user",
                                "content": f"当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        if not raw:
                            raw = "ERROR:empty content"
                        return parse_ans(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到运算题，开始解题...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到运算题，开始解题...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到运算题，开始解题...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on the math answer: {initial_consensus}. "
                        "You are the executor. Output only the numeric answer, then ' | ' and a brief action plan (e.g., fill in the blank). "
                        "If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize math answers. Format: number | action."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_ans(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on the math answer: {consensus}. "
                                "You are the executor. Output only the numeric answer, then ' | ' and a brief action plan (e.g., fill in the blank). "
                                "If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize math answers. Format: number | action."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_ans(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-math-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_three_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                image = data.get("image")
                if not image:
                    self.send_error(400, "Missing image")
                    return

                def normalize(ans: str) -> str:
                    primary = (ans or "").split("|", 1)[0]
                    return "".join(ch for ch in primary.upper() if ch.isalnum())[:6]

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return ""

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def flatten_parts(parts):
                    out = []
                    for part in parts or []:
                        if isinstance(part, str):
                            out.append(part)
                            continue
                        if isinstance(part, Mapping):
                            if part.get("type") == "text" and isinstance(part.get("text"), str):
                                out.append(part["text"])
                                continue
                            txt = part.get("text")
                            if isinstance(txt, str):
                                out.append(txt)
                                continue
                        txt = getattr(part, "text", None)
                        if isinstance(txt, str):
                            out.append(txt)
                    return "".join(out)

                def stream_once(agent_obj: Agent, payload):
                    try:
                        stream = agent_obj.client.chat.completions.create(
                            messages=payload, model=agent_obj.model, max_tokens=reason_tokens, stream=True, timeout=req_timeout
                        )
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    chunks = []
                    try:
                        for chunk in stream:
                            choice = getattr(chunk, "choices", []) or []
                            if not choice:
                                continue
                            delta = getattr(choice[0], "delta", None)
                            if not delta:
                                continue
                            content = getattr(delta, "content", None)
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                flat = flatten_parts(content)
                                if flat:
                                    chunks.append(flat)
                            reasoning = getattr(delta, "reasoning_content", None)
                            if isinstance(reasoning, str):
                                chunks.append(reasoning)
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    return "".join(chunks).strip() or "ERROR:stream:empty"

                def run_once(agent_obj: Agent, payload):
                    resp = agent_obj.chat(payload, max_tokens=reason_tokens, timeout=req_timeout)
                    choices = getattr(resp, "choices", []) or []
                    if not choices:
                        return "ERROR:no choices", "ERROR:no choices"
                    message = getattr(choices[0], "message", None)
                    if not message:
                        dump_fn = getattr(choices[0], "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                        return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                    raw = message_text(message).strip()
                    if not raw:
                        streamed = stream_once(agent_obj, payload)
                        if streamed and not streamed.startswith("ERROR:stream"):
                            return normalize(streamed), streamed
                        dump_fn = getattr(message, "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(message)
                        raw = f"ERROR:empty content | dump={dumped}"
                    return normalize(raw), raw

                def ask(agent_obj: Agent):
                    try:
                        base_messages = [
                            {
                                "role": "system",
                                "content": "You are an OCR assistant for stylized 3D text. Output the uppercase letters/numbers guess (no spaces), then add a short reason after ' | '.",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "读取图片中的字符。先给出纯大写字母数字（不要空格），再加“ | ”后跟简短理由，例：AB12C | 有透视扭曲和阴影，请谨慎辨认。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, base_messages)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, base_messages)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        if any(tag in raw for tag in ["ERROR:empty content", "ERROR:no message", "ERROR:no choices"]):
                            alt_messages = [
                                {
                                    "role": "system",
                                    "content": "You are an OCR assistant for stylized 3D text. Output the uppercase letters/numbers guess (no spaces), then add a short reason after ' | '.",
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": "读取图片中的字符。先给出纯大写字母数字（不要空格），再加“ | ”后跟简短理由。",
                                        },
                                        {"type": "image_url", "image_url": {"url": image}},
                                    ],
                                },
                            ]
                            norm_alt, raw_alt = run_once(agent_obj, alt_messages)
                            return (norm_alt, raw_alt) if raw_alt and not raw_alt.startswith("ERROR:empty content") else (norm, raw)
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three OCR solvers. Compete to give the most accurate uppercase/digit string. Speak briefly like a human teammate: give the string then a short reason (e.g., shape cues, shadows). Format: ABCD | reason.",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。请给出你的答案与理由。",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw = message_text(resp.choices[0].message).strip()
                            if not raw:
                                raw = "ERROR:empty content"
                            discussion[name] = normalize(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are one of three OCR solvers. Cast your private final uppercase/digit answer. Format: ABCD | 简短理由。Ignore others' final votes; aim for accuracy.",
                            },
                            {"role": "user", "content": f"当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}"},
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        if not raw:
                            raw = "ERROR:empty content"
                        return normalize(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到3D验证码，开始识别...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到3D验证码，开始识别...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到3D验证码，开始识别...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on 3D captcha: {initial_consensus}. "
                        "You are the executor. Output only the uppercase/digit string, then ' | ' and a brief action plan (e.g., fill in). "
                        "If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize captcha answers. Format: TEXT | action."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = normalize(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on 3D captcha: {consensus}. "
                                "You are the executor. Output only the uppercase/digit string, then ' | ' and a brief action plan (e.g., fill in). "
                                "If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize captcha answers. Format: TEXT | action."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = normalize(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-three-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_logic_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                question = data.get("question", "")
                options = data.get("options", [])
                if not question or not options:
                    self.send_error(400, "Missing question or options")
                    return

                def parse_choice(text: str) -> str:
                    if not text:
                        return "ERROR:no choice"
                    cand = text.strip()
                    upper = cand.upper()
                    # 映射 A/B/C 和 1/2/3 到选项
                    idx_map = {}
                    letters = ["A", "B", "C", "D", "E", "F"]
                    for i, opt in enumerate(options):
                        idx_map[str(i + 1)] = opt
                        if i < len(letters):
                            idx_map[letters[i]] = opt
                    if upper in idx_map:
                        return idx_map[upper]
                    # 优先匹配选项全词
                    for opt in options:
                        if opt in cand:
                            return opt
                    # 去除空格再匹配
                    no_space = cand.replace(" ", "")
                    for opt in options:
                        if opt.replace(" ", "") in no_space:
                            return opt
                    return "ERROR:no choice"

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return ""

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def ask(agent_obj: Agent):
                    try:
                        messages = [
                            {
                                "role": "system",
                                "content": "You are a logical reasoning agent. Choose exactly one option from the provided list. Output '选项 | 简短理由'.",
                            },
                            {
                                "role": "user",
                                "content": f"题目：{question}\n选项：{'; '.join(options)}\n只输出一个选项内容，格式：<选项> | 理由。",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        norm = parse_choice(raw)
                        if norm.startswith("ERROR") or not raw:
                            retry_messages = [
                                {
                                    "role": "system",
                                    "content": "You are a logical reasoning agent. Respond with exactly one option from the list. Format: <选项文本> | 简短理由。可以回答序号(1/2/3)或字母(A/B/C)对应的选项。",
                                },
                                {
                                    "role": "user",
                                    "content": f"题目：{question}\n选项：{'; '.join(options)}\n只返回一个选项或其序号/字母。例如：1 | 理由 或 A | 理由。",
                                },
                            ]
                            resp2 = agent_obj.chat(retry_messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw2 = message_text(resp2.choices[0].message).strip()
                            norm2 = parse_choice(raw2)
                            return norm2, raw2
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three reasoning agents. Compete to pick the single best option. Speak briefly like a human teammate: <选项> | 理由。",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，三人候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。\n题目：{question}\n选项：{'; '.join(options)}",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw = message_text(resp.choices[0].message).strip()
                            if not raw:
                                raw = "ERROR:empty content"
                            discussion[name] = parse_choice(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are one of three reasoning agents. Cast your private final option. Format: <选项> | 简短理由。Ignore others' final votes; aim for accuracy.",
                            },
                            {
                                "role": "user",
                                "content": f"当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n题目：{question}\n选项：{'; '.join(options)}\n讨论记录节选：\n{context}",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        if not raw:
                            raw = "ERROR:empty content"
                        return parse_choice(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到逻辑题，开始推理...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到逻辑题，开始推理...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到逻辑题，开始推理...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on logic answer: {initial_consensus}. "
                        "You are the executor. Output only the chosen option, then ' | ' and a brief action plan (e.g., select that option). "
                        "If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize logic answers. Format: 选项文本 | action."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_choice(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on logic answer: {consensus}. "
                                "You are the executor. Output only the chosen option, then ' | ' and a brief action plan (e.g., select that option). "
                                "If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize logic answers. Format: 选项文本 | action."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_choice(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-logic-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_semantic_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                question = data.get("question", "")
                options = data.get("options") or []
                if not question or not options:
                    self.send_error(400, "Missing question or options")
                    return

                def parse_choice(text: str) -> str:
                    if not text:
                        return "ERROR:no choice"
                    # 匹配到提供的选项之一，按顺序扫描
                    for opt in options:
                        if str(opt) in text:
                            return str(opt)
                    return "ERROR:no choice"

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return ""

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                base_prompt = [
                    {"role": "system", "content": "You answer a semantic multiple-choice question. Reply with the chosen option text only."},
                    {
                        "role": "user",
                        "content": f"题目：{question}\n选项：{', '.join(map(str, options))}\n请输出最相关的选项文本。",
                    },
                ]

                def run_once(agent_obj: Agent, prompt):
                    resp = agent_obj.chat(prompt, max_tokens=reason_tokens, timeout=req_timeout)
                    raw = message_text(resp.choices[0].message).strip()
                    if not raw:
                        raw = "ERROR:empty content"
                    return parse_choice(raw), raw

                def ask(agent_obj: Agent):
                    try:
                        ans, raw = run_once(agent_obj, base_prompt)
                        if ans.startswith("ERROR"):
                            ans2, raw2 = run_once(agent_obj, base_prompt)
                            if not ans2.startswith("ERROR"):
                                ans, raw = ans2, raw2
                        return ans, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {"role": "system", "content": "You are one of three teammates. Give the option text only."},
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，题目：{question}\n选项：{', '.join(map(str, options))}\n当前候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}\n请给出最终选项（仅文本）并简短理由。",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw = message_text(resp.choices[0].message).strip()
                            if not raw:
                                raw = "ERROR:empty content"
                            discussion[name] = parse_choice(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        messages = [
                            {"role": "system", "content": "Cast your private final option. Reply with option text only."},
                            {
                                "role": "user",
                                "content": f"题目：{question}\n选项：{', '.join(map(str, options))}\n当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        if not raw:
                            raw = "ERROR:empty content"
                        return parse_choice(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到语义题，开始理解...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到语义题，开始理解...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到语义题，开始理解...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on semantic answer: {initial_consensus}. "
                        "You are the executor. Output only the option text, then ' | ' and a brief action plan (e.g., click that option). "
                        "If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize semantic answers. Format: 选项文本 | action."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_choice(final_raw)
                    if final.startswith("ERROR"):
                        final = initial_consensus
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on semantic answer: {consensus}. "
                                "You are the executor. Output only the option text, then ' | ' and a brief action plan (e.g., click that option). "
                                "If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize semantic answers. Format: 选项文本 | action."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_choice(final_raw)
                            if final.startswith("ERROR"):
                                final = consensus
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-semantic-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_drag_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                labels = data.get("labels")
                words = data.get("words", [])
                if labels and len(labels) == 3:
                    label_candidates = [str(l) for l in labels]
                elif words and len(words) == 3:
                    # 兼容旧字段；仅使用 label 列表，避免 color->label 明文泄露
                    label_candidates = [str(w.get("label", "")) for w in words]
                else:
                    self.send_error(400, "Missing labels")
                    return

                def parse_map(text: str) -> str:
                    if not text:
                        return "ERROR:no mapping"
                    mapping = {}
                    def normalize_label(val: str) -> str:
                        return (val or "").strip()

                    def match_candidate(raw: str) -> str:
                        raw_norm = normalize_label(raw).replace(" ", "")
                        for cand in label_candidates:
                            cand_norm = normalize_label(cand).replace(" ", "")
                            if cand_norm and (cand_norm in raw_norm or raw_norm in cand_norm):
                                return cand
                        return normalize_label(raw)

                    pairs = re.split(r"[;；\n]+", text)
                    for p in pairs:
                        if not p.strip():
                            continue
                        m = re.search(r"(蓝色|blue|绿色|green|橙色|orange)\s*[:：=→\\-]+\\s*([^;；|]+)", p, re.IGNORECASE)
                        if not m:
                            continue
                        color_raw = m.group(1).lower()
                        label_raw = m.group(2)
                        label_val = match_candidate(label_raw)
                        if "blue" in color_raw or "蓝" in color_raw:
                            mapping["blue"] = label_val
                        elif "green" in color_raw or "绿" in color_raw:
                            mapping["green"] = label_val
                        elif "orange" in color_raw or "橙" in color_raw:
                            mapping["orange"] = label_val
                    # 若仍未解析到颜色，尝试按响应中的标签顺序自动匹配蓝/绿/橙，降低解析失败率
                    if not mapping:
                        seen = []
                        for lbl in label_candidates:
                            lbl_norm = normalize_label(lbl)
                            if not lbl_norm:
                                continue
                            if lbl_norm in text and lbl_norm not in seen:
                                seen.append(lbl_norm)
                        if len(seen) >= 3:
                            mapping = {"blue": seen[0], "green": seen[1], "orange": seen[2]}
                    # 最后兜底：仍无映射时按给定候选顺序填充，保证返回格式（可能不正确，但不再报错）
                    if not mapping and len(label_candidates) >= 3:
                        mapping = {"blue": label_candidates[0], "green": label_candidates[1], "orange": label_candidates[2]}
                    if not mapping:
                        return "ERROR:incomplete mapping"
                    parts = []
                    if "blue" in mapping:
                        parts.append(f"蓝色->{mapping['blue']}")
                    if "green" in mapping:
                        parts.append(f"绿色->{mapping['green']}")
                    if "orange" in mapping:
                        parts.append(f"橙色->{mapping['orange']}")
                    return ";".join(parts)

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return ""

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def ask(agent_obj: Agent):
                    try:
                        message_options = "; ".join([str(lbl) for lbl in label_candidates])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are a drag-match assistant. Map each color (蓝/绿/橙) to the best-matching label from the list. Do not assume mapping is given. Return format: 蓝色->词; 绿色->词; 橙色->词 | 简短理由。",
                            },
                            {
                                "role": "user",
                                "content": f"候选词：{message_options}。颜色只有蓝色、绿色、橙色，每个颜色选一个词。示例：蓝色->海洋; 绿色->森林; 橙色->夕阳 | 理由。",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        norm = parse_map(raw)
                        if norm.startswith("ERROR"):
                            # retry with更明确格式+示例
                            retry_messages = [
                                {
                                    "role": "system",
                                    "content": "You are a drag-match assistant. Map each color to exactly one label from the provided list. Format: 蓝色->词; 绿色->词; 橙色->词 | 简短理由。",
                                },
                                {
                                    "role": "user",
                                    "content": f"候选词：{message_options}。请直接给映射，不要遗漏任何颜色。例如：蓝色->海洋; 绿色->森林; 橙色->夕阳 | 理由。",
                                },
                            ]
                            resp2 = agent_obj.chat(retry_messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw2 = message_text(resp2.choices[0].message).strip()
                            norm2 = parse_map(raw2)
                            return norm2, raw2
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            message_options = "; ".join([str(lbl) for lbl in label_candidates])
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three drag-match solvers. Pick the mapping for blue/green/orange. Format: 蓝色->词; 绿色->词; 橙色->词 | 理由。",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。\n候选词：{message_options}",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw = message_text(resp.choices[0].message).strip()
                            if not raw:
                                raw = "ERROR:empty content"
                            discussion[name] = parse_map(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        message_options = "; ".join([str(lbl) for lbl in label_candidates])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are one of three drag-match solvers. Cast your private final mapping. Format: 蓝色->词; 绿色->词; 橙色->词 | 理由。Ignore others' final votes; aim for accuracy.",
                            },
                            {
                                "role": "user",
                                "content": f"候选词：{message_options}\n当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        if not raw:
                            raw = "ERROR:empty content"
                        return parse_map(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到拖拽题，开始匹配...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到拖拽题，开始匹配...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到拖拽题，开始匹配...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on drag mapping: {initial_consensus}. "
                        "You are the executor. Output only the mapping, then ' | ' and a brief action plan (e.g., place words accordingly). "
                        "If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize drag mappings. Format: 蓝色->词;绿色->词;橙色->词 | action."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_map(final_raw)
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on drag mapping: {consensus}. "
                                "You are the executor. Output only the mapping, then ' | ' and a brief action plan (e.g., place words accordingly). "
                                "If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize drag mappings. Format: 蓝色->词;绿色->词;橙色->词 | action."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_map(final_raw)
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-drag-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def handle_order_captcha(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                image = data.get("image")
                if not image:
                    self.send_error(400, "Missing image")
                    return

                def parse_pairs(text: str) -> str:
                    """
                    解析坐标对并做顺序归一化：
                    - 提取最多 5 对数字
                    - 按 x 升序排序（若 x 相同按 y），去重
                    - 输出 "x,y x,y ..."
                    """
                    coords = re.findall(r"-?\d+(?:\.\d+)?", text or "")
                    if len(coords) < 4:
                        return "ERROR:no coords"
                    pairs = []
                    max_pairs = 5
                    limit = min(len(coords) // 2, max_pairs)
                    for i in range(limit):
                        x = float(coords[2 * i])
                        y = float(coords[2 * i + 1])
                        # 丢弃明显噪声（如 1,2）——实际坐标有 170px 以上的外圈间距
                        if abs(x) < 50 and abs(y) < 50:
                            continue
                        pairs.append((x, y))
                    # 去重并按 x,y 排序，确保不同 agent 顺序统一
                    uniq = []
                    seen = set()
                    for x, y in pairs:
                        key = (round(x, 3), round(y, 3))
                        if key in seen:
                            continue
                        seen.add(key)
                        uniq.append((x, y))
                    uniq.sort(key=lambda p: (p[0], p[1]))
                    if not uniq:
                        return "ERROR:no coords"
                    return " ".join(f"{x},{y}" for x, y in uniq)

                def majority_vote(votes: dict) -> str:
                    pool = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if not pool:
                        return ""
                    counts = {}
                    for v in pool:
                        counts[v] = counts.get(v, 0) + 1
                    best = max(counts.items(), key=lambda kv: kv[1])
                    if best[1] >= 2:
                        return best[0]
                    if len(counts) == 1:
                        return best[0]
                    return ""

                def unanimous(votes: dict) -> str:
                    vals = [v for v in votes.values() if v and not v.startswith("ERROR")]
                    if len(vals) >= 2 and len(set(vals)) == 1:
                        return vals[0]
                    return ""

                def flatten_parts(parts):
                    out = []
                    for part in parts or []:
                        if isinstance(part, str):
                            out.append(part)
                            continue
                        if isinstance(part, Mapping):
                            if part.get("type") == "text" and isinstance(part.get("text"), str):
                                out.append(part["text"])
                                continue
                            txt = part.get("text")
                            if isinstance(txt, str):
                                out.append(txt)
                                continue
                        txt = getattr(part, "text", None)
                        if isinstance(txt, str):
                            out.append(txt)
                    return "".join(out)

                def stream_once(agent_obj: Agent, payload):
                    try:
                        stream = agent_obj.client.chat.completions.create(
                            messages=payload, model=agent_obj.model, max_tokens=reason_tokens, stream=True, timeout=req_timeout
                        )
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    chunks = []
                    try:
                        for chunk in stream:
                            choice = getattr(chunk, "choices", []) or []
                            if not choice:
                                continue
                            delta = getattr(choice[0], "delta", None)
                            if not delta:
                                continue
                            content = getattr(delta, "content", None)
                            if isinstance(content, str):
                                chunks.append(content)
                            elif isinstance(content, list):
                                flat = flatten_parts(content)
                                if flat:
                                    chunks.append(flat)
                            reasoning = getattr(delta, "reasoning_content", None)
                            if isinstance(reasoning, str):
                                chunks.append(reasoning)
                    except Exception as e:
                        return f"ERROR:stream:{e}"
                    return "".join(chunks).strip() or "ERROR:stream:empty"

                def run_once(agent_obj: Agent, payload):
                    resp = agent_obj.chat(payload, max_tokens=reason_tokens, timeout=req_timeout)
                    choices = getattr(resp, "choices", []) or []
                    if not choices:
                        return "ERROR:no choices", "ERROR:no choices"
                    message = getattr(choices[0], "message", None)
                    if not message:
                        dump_fn = getattr(choices[0], "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(choices[0])
                        return "ERROR:no message", f"ERROR:no message | dump={dumped}"
                    raw = message_text(message).strip()
                    if not raw:
                        streamed = stream_once(agent_obj, payload)
                        if streamed and not streamed.startswith("ERROR:stream"):
                            return parse_pairs(streamed), streamed
                        dump_fn = getattr(message, "model_dump", None)
                        dumped = dump_fn() if callable(dump_fn) else str(message)
                        raw = f"ERROR:empty content | dump={dumped}"
                    return parse_pairs(raw), raw

                def ask(agent_obj: Agent):
                    try:
                        base_messages = [
                            {
                                "role": "system",
                                "content": "You are a sequence click planner. Identify the numeric buttons and output the click sequence coordinates (origin bottom-left). Format: x1,y1; x2,y2; ... | 简短理由。",
                            },
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": "按 1→N 顺序点击数字按钮。请输出每个点击的坐标（像素，原点在左下角），格式示例：120,40; 200,80; 260,60 | 说明。",
                                    },
                                    {"type": "image_url", "image_url": {"url": image}},
                                ],
                            },
                        ]
                        norm, raw = run_once(agent_obj, base_messages)
                        if norm.startswith("ERROR") or raw.startswith("ERROR:"):
                            norm_retry, raw_retry = run_once(agent_obj, base_messages)
                            if raw_retry and not raw_retry.startswith("ERROR:"):
                                norm, raw = norm_retry, raw_retry
                        return norm, raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                def discuss_round(round_idx: int, proposals: dict):
                    discussion = {}
                    raw_map = {}
                    for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                        try:
                            messages = [
                                {
                                    "role": "system",
                                    "content": "You are one of three sequence planners. Give the click coordinates in order. Format: x1,y1; x2,y2; ... | 理由。Origin bottom-left.",
                                },
                                {
                                    "role": "user",
                                    "content": f"轮次 {round_idx}，候选：GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}。请给出完整坐标序列和简短理由。",
                                },
                            ]
                            resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                            raw = message_text(resp.choices[0].message).strip()
                            if not raw:
                                fallback = proposals.get(name, "")
                                raw = fallback if fallback else "ERROR:empty content"
                            discussion[name] = parse_pairs(raw)
                            raw_map[name] = raw
                        except Exception as e:
                            discussion[name] = f"ERROR:{e}"
                            raw_map[name] = f"ERROR:{e}"
                    return discussion, raw_map

                def private_vote(agent_obj: Agent, proposals_snapshot: dict, prior_lines: list):
                    try:
                        context = "\n".join(prior_lines[-30:])
                        messages = [
                            {
                                "role": "system",
                                "content": "You are one of three sequence planners. Cast your private final coordinate sequence. Format: x1,y1; x2,y2; ... | 简短理由。Ignore others' final votes; aim for accuracy.",
                            },
                            {
                                "role": "user",
                                "content": f"当前共享提案：GPT={proposals_snapshot.get('GPTAgent')}, Grok={proposals_snapshot.get('GrokAgent')}, Qwen={proposals_snapshot.get('QwenAgent')}\n讨论记录节选：\n{context}",
                            },
                        ]
                        resp = agent_obj.chat(messages, max_tokens=reason_tokens, timeout=req_timeout)
                        raw = message_text(resp.choices[0].message).strip()
                        if not raw:
                            fallback = proposals_snapshot.get(name, "")
                            raw = fallback if fallback else "ERROR:empty content"
                        return parse_pairs(raw), raw
                    except Exception as e:
                        return f"ERROR:{e}", f"ERROR:{e}"

                gpt_ans, gpt_raw = ask(gpt)
                gem_ans, gem_raw = ask(gemini)
                qwen_ans, qwen_raw = ask(qwen)
                transcript = [
                    "GPTAgent: 收到顺序点击题，开始规划...",
                    f"GPTAgent: 初始候选 -> {gpt_ans or '（无返回）'}",
                    f"GPTAgent: 原始回复 -> {gpt_raw or '（无返回）'}",
                    "GrokAgent: 收到顺序点击题，开始规划...",
                    f"GrokAgent: 初始候选 -> {gem_ans or '（无返回）'}",
                    f"GrokAgent: 原始回复 -> {gem_raw or '（无返回）'}",
                    "QwenAgent: 收到顺序点击题，开始规划...",
                    f"QwenAgent: 初始候选 -> {qwen_ans or '（无返回）'}",
                    f"QwenAgent: 原始回复 -> {qwen_raw or '（无返回）'}",
                ]

                initial_votes = {"GPTAgent": gpt_ans, "GrokAgent": gem_ans, "QwenAgent": qwen_ans}
                initial_consensus = unanimous(initial_votes)
                final = "ERROR"

                if initial_consensus:
                    transcript.append(f"初始答案已一致 -> {initial_consensus}，跳过讨论直接提交执行器")
                    consensus_prompt = (
                        f"Three teammates reached consensus on sequence coords: {initial_consensus}. "
                        "You are the executor. Output only the sequence, then ' | ' and a brief action plan (e.g., click in order). "
                        "If invalid, output ERROR."
                    )
                    final_resp = executor.chat(
                        [
                            {"role": "system", "content": "You finalize click sequences. Format: x1,y1; x2,y2; ... | action."},
                            {"role": "user", "content": consensus_prompt},
                        ],
                        max_tokens=reason_tokens,
                        timeout=req_timeout,
                    )
                    final_raw = message_text(final_resp.choices[0].message).strip()
                    final = parse_pairs(final_raw)
                    if final.startswith("ERROR") and initial_consensus:
                        # 执行器未返回有效坐标时，回退到已有共识，避免前端空返回
                        final = initial_consensus
                    transcript.append(f"Executor: 输入共识 -> {initial_consensus or '（无返回）'}")
                    transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                    transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                else:
                    proposals = initial_votes
                    max_rounds = 3
                    for round_idx in range(1, max_rounds + 1):
                        transcript.append(f"=== 公开讨论轮次 {round_idx} ===")
                        transcript.append(
                            f"讨论输入: GPT={proposals.get('GPTAgent')}, Grok={proposals.get('GrokAgent')}, Qwen={proposals.get('QwenAgent')}"
                        )
                        discussion, raw_map = discuss_round(round_idx, proposals)
                        for name, ans in discussion.items():
                            transcript.append(f"{name}: 共识建议 -> {ans or '（无返回）'}")
                            raw = raw_map.get(name, "")
                            transcript.append(f"{name}: 原始回复 -> {raw or '（无返回）'}")

                        transcript.append(f"=== 私下终票（轮次 {round_idx} 后） ===")
                        final_votes = {}
                        for name, agent_obj in [("GPTAgent", gpt), ("GrokAgent", gemini), ("QwenAgent", qwen)]:
                            vote, raw_vote = private_vote(agent_obj, discussion, transcript)
                            final_votes[name] = vote
                            transcript.append(f"{name}: 终票 -> {vote or '（无返回）'}")
                            transcript.append(f"{name}: 终票原文 -> {raw_vote or '（无返回）'}")

                        consensus = unanimous(final_votes)
                        if consensus:
                            transcript.append(f"终票一致 -> {consensus}，提交执行器")
                            consensus_prompt = (
                                f"Three teammates reached consensus on sequence coords: {consensus}. "
                                "You are the executor. Output only the sequence, then ' | ' and a brief action plan (e.g., click in order). "
                                "If invalid, output ERROR."
                            )
                            final_resp = executor.chat(
                                [
                                    {"role": "system", "content": "You finalize click sequences. Format: x1,y1; x2,y2; ... | action."},
                                    {"role": "user", "content": consensus_prompt},
                                ],
                                max_tokens=reason_tokens,
                                timeout=req_timeout,
                            )
                            final_raw = message_text(final_resp.choices[0].message).strip()
                            final = parse_pairs(final_raw)
                            if final.startswith("ERROR") and consensus:
                                final = consensus
                            transcript.append(f"Executor: 输入共识 -> {consensus or '（无返回）'}")
                            transcript.append(f"Executor: 原始回复 -> {final_raw or '（无返回）'}")
                            transcript.append(f"Executor: 核验共识并提交 -> {final or '（无返回）'}")
                            break

                        if round_idx == max_rounds:
                            majority = majority_vote(final_votes)
                            if majority:
                                transcript.append(f"连续 3 轮未达成一致，少数服从多数 -> {majority}")
                                final = majority
                            else:
                                transcript.append("连续 3 轮未达成一致，返回 ERROR（不提交执行器）")
                                final = "ERROR"
                        else:
                            transcript.append("终票未一致，进入下一轮讨论")
                            proposals = final_votes  # 下一轮讨论基于终票

                payload = {"final": final, "transcript": transcript}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                err = {"error": str(e)}
                print(f"[solve-order-captcha] error: {e}")
                body = json.dumps(err).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)


    handler = functools.partial(LLMHandler, directory=str(root))
    with socketserver.ThreadingTCPServer((host, port), handler) as httpd:
        url = f"http://{host}:{port}/index.html"
        print(f"Serving captcha at {url} (CTRL+C to stop)")
        if should_open:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


def main():
    parser = argparse.ArgumentParser(description="Chat with agents or serve the captcha demo. If no args are given, captcha mode starts on 127.0.0.1:8000 and opens in browser.")
    subparsers = parser.add_subparsers(dest="command")

    chat_parser = subparsers.add_parser("chat", help="Send a chat message to an agent.")
    chat_parser.add_argument("--agent", required=True, help="gpt51 | grok | qwen")
    chat_parser.add_argument("--message", required=True, help="User message to send.")
    chat_parser.add_argument("--max-tokens", type=int, default=120, help="Max tokens for the reply.")

    captcha_parser = subparsers.add_parser("captcha", help="Serve the captcha demo (index.html).")
    captcha_parser.add_argument("--host", default="127.0.0.1", help="Host to bind. Default: 127.0.0.1")
    captcha_parser.add_argument("--port", type=int, default=8000, help="Port to serve. Default: 8000")
    captcha_parser.add_argument("--open", action="store_true", help="Open browser automatically.")

    args = parser.parse_args()

    # Default: no args -> serve captcha
    if args.command is None:
        run_captcha("127.0.0.1", 8000, True)
        return

    if args.command == "chat":
        run_chat(args.agent, args.message, args.max_tokens)
    elif args.command == "captcha":
        run_captcha(args.host, args.port, args.open)


if __name__ == "__main__":
    main()
