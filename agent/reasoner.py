"""Client gọi Qwen3.5-4B qua vLLM HTTP (httpx) hoặc fallback transformers cục bộ – bước 7.

Không phụ thuộc SDK openai để đảm bảo tuân thủ chặt thể lệ chạy offline.
"""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache

import httpx

from agent import config

# Tham số sinh khuyến nghị trong README của Qwen3.5.
SAMPLING = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
    "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
}


def answer_schema(letters: list[str], multi: bool = False) -> dict:
    """Schema JSON cho câu trả lời trắc nghiệm. `giai_thich` đứng trước để model lập luận ngắn rồi mới chọn."""
    item = {"type": "string", "enum": letters}
    # vLLM (xgrammar) không hỗ trợ "uniqueItems" → lọc trùng bằng normalize_answer().
    ans = {"type": "array", "items": item, "minItems": 1, "maxItems": len(letters)} if multi else item
    return {
        "type": "object",
        "properties": {"giai_thich": {"type": "string", "maxLength": 600}, "dap_an": ans},
        "required": ["giai_thich", "dap_an"],
        "additionalProperties": False,
    }


def normalize_answer(ans, letters: list[str]) -> list[str]:
    """Đáp án từ JSON → danh sách chữ cái hợp lệ, không trùng, theo thứ tự A, B, C..."""
    picked = {ans} if isinstance(ans, str) else set(ans or [])
    return [x for x in letters if x in picked]


def server_ready(base_url: str = config.VLLM_URL) -> bool:
    try:
        r = httpx.get(f"{base_url.rstrip('/')}/models", timeout=3.0)
        if r.status_code != 200:
            return False
        data = r.json().get("data", [])
        return any(m.get("id") == config.VLLM_MODEL for m in data)
    except Exception:
        return False


def backend_ready() -> bool:
    """Kiểm tra có ít nhất một backend suy luận khả dụng (vLLM hoặc transformers local)."""
    if config.INFER_BACKEND == "transformers":
        return config.LLM_PATH.exists()
    if config.INFER_BACKEND == "vllm":
        return server_ready()
    return server_ready() or config.LLM_PATH.exists()


CUT_NOTE = "Đã hết thời gian suy nghĩ. Tôi sẽ chọn đáp án hợp lý nhất dựa trên những gì đã phân tích."


def _parse(content: str, schema: dict | None):
    if schema is None:
        return None
    txt = (content or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.DOTALL).strip()
    try:
        return json.loads(txt)
    except (json.JSONDecodeError, TypeError):
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except (json.JSONDecodeError, TypeError):
                return None
        return None


def _post_chat(payload: dict, base_url: str = config.VLLM_URL, timeout: float | None = None) -> dict:
    r = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=payload,
        timeout=timeout or 90.0,
    )
    r.raise_for_status()
    return r.json()


def _rescue(messages: list[dict], reasoning: str, schema: dict | None, max_tokens: int, seed, timeout) -> dict:
    """Mẫu thinking bị cắt giữa chừng (hết max_tokens khi chưa trả lời): đóng </think> rồi bắt trả lời ngay."""
    prefix = f"<think>\n{reasoning.rstrip()}\n\n{CUT_NOTE}\n</think>\n\n"
    msgs = messages + [{"role": "assistant", "content": prefix}]
    payload: dict = {
        "model": config.VLLM_MODEL,
        "messages": msgs,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "presence_penalty": 1.5,
        "continue_final_message": True,
        "add_generation_prompt": False,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    if seed is not None:
        payload["seed"] = seed
    if schema is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    r = _post_chat(payload, timeout=timeout)
    ch = r["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
    return {
        "content": content,
        "parsed": _parse(content, schema),
        "finish": ch.get("finish_reason"),
        "tokens": (r.get("usage") or {}).get("completion_tokens", 0),
    }


@lru_cache(maxsize=1)
def _load_transformers_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = str(config.LLM_PATH)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()
    return tok, model


def _chat_transformers(
    messages: list[dict],
    *,
    schema: dict | None,
    thinking: bool,
    max_tokens: int,
    n: int,
    seed: int | None,
    **overrides,
) -> dict:
    import torch

    t0 = time.time()
    tok, model = _load_transformers_llm()
    if seed is not None:
        torch.manual_seed(seed)
    msgs = list(messages)
    if schema is not None:
        schema_hint = (
            "\n\nHãy trả lời DUY NHẤT một đối tượng JSON hợp lệ theo schema sau (không kèm markdown): "
            + json.dumps(schema, ensure_ascii=False)
        )
        msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + schema_hint}

    try:
        prompt_text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
    except TypeError:
        prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    inputs = tok([prompt_text], return_tensors="pt").to(model.device)
    params = dict(SAMPLING["thinking" if thinking else "instruct"])
    params.update(overrides)
    temp = float(params.get("temperature", 0.7))
    gen_kwargs: dict = {
        "max_new_tokens": max_tokens,
        "num_return_sequences": max(1, n),
        "do_sample": temp > 0 and n > 1,
        "pad_token_id": tok.eos_token_id,
    }
    if gen_kwargs["do_sample"]:
        gen_kwargs["temperature"] = temp
        gen_kwargs["top_p"] = float(params.get("top_p", 0.8))
        gen_kwargs["top_k"] = int(params.get("top_k", 20))

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    in_len = inputs["input_ids"].shape[1]
    out = []
    total_toks = 0
    for seq in outputs:
        gen_ids = seq[in_len:]
        total_toks += len(gen_ids)
        raw = tok.decode(gen_ids, skip_special_tokens=True)
        reasoning = ""
        m = re.search(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
        if m:
            reasoning = m.group(1).strip()
            content = raw[m.end() :].strip()
        else:
            content = raw.strip()
        finish = "length" if len(gen_ids) >= max_tokens else "stop"
        out.append({
            "content": content,
            "reasoning": reasoning,
            "parsed": _parse(content, schema),
            "finish": finish,
            "rescued": False,
        })
    return {
        "choices": out,
        "usage": {"prompt_tokens": int(in_len), "completion_tokens": int(total_toks)},
        "latency": time.time() - t0,
    }


def chat(
    messages: list[dict],
    *,
    schema: dict | None = None,
    thinking: bool = False,
    max_tokens: int = 1024,
    n: int = 1,
    seed: int | None = None,
    timeout: float | None = None,
    rescue_tokens: int = 400,
    **overrides,
) -> dict:
    """Gọi model một lần (n mẫu). Trả về {choices: [{content, reasoning, parsed, finish, rescued}], usage, latency}."""
    use_tf = config.INFER_BACKEND == "transformers" or (
        config.INFER_BACKEND == "auto" and not server_ready() and config.LLM_PATH.exists()
    )
    if use_tf:
        return _chat_transformers(
            messages, schema=schema, thinking=thinking, max_tokens=max_tokens, n=n, seed=seed, **overrides
        )

    params = dict(SAMPLING["thinking" if thinking else "instruct"])
    params.update(overrides)
    payload: dict = {
        "model": config.VLLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "n": n,
        "top_k": params.pop("top_k"),
        "chat_template_kwargs": {"enable_thinking": thinking},
        **params,
    }
    if schema is not None:
        payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    if seed is not None:
        payload["seed"] = seed

    t0 = time.time()
    r = _post_chat(payload, timeout=timeout)
    out = []
    for ch in r.get("choices", []):
        msg = ch["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        out.append({
            "content": content,
            "reasoning": reasoning,
            "parsed": _parse(content, schema),
            "finish": ch.get("finish_reason"),
            "rescued": False,
        })
    usage = dict(r.get("usage") or {})

    def broken(o):
        return o["finish"] == "length" and (not o["content"].strip() or (schema is not None and o["parsed"] is None))

    todo = [o for o in out if thinking and rescue_tokens and broken(o)]
    if todo:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(len(todo)) as ex:
            res = list(ex.map(lambda o: _rescue(messages, o["reasoning"], schema, rescue_tokens, seed, timeout), todo))
        for o, rr in zip(todo, res):
            o.update(content=rr["content"], parsed=rr["parsed"], finish=rr["finish"], rescued=True)
            usage["completion_tokens"] = usage.get("completion_tokens", 0) + rr["tokens"]
    return {"choices": out, "usage": usage, "latency": time.time() - t0}
