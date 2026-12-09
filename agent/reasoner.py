"""Client gọi Qwen3.5-4B qua vLLM (API kiểu OpenAI) – bước 7.

Chỉ lo phần gọi model: thinking bật/tắt, JSON theo schema, giới hạn token, đo thời gian.
Các nhánh suy luận (lookup / calc / multi) dựng ở bước 8–10 dùng lại hàm `chat`.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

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


@lru_cache(maxsize=1)
def client(base_url: str = config.VLLM_URL, timeout: float = 90.0):
    from openai import OpenAI

    return OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)


def server_ready(base_url: str = config.VLLM_URL) -> bool:
    try:
        return any(m.id == config.VLLM_MODEL for m in client(base_url, 5.0).models.list().data)
    except Exception:
        return False


CUT_NOTE = "Đã hết thời gian suy nghĩ. Tôi sẽ chọn đáp án hợp lý nhất dựa trên những gì đã phân tích."


def _parse(content: str, schema: dict | None):
    if schema is None:
        return None
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None


def _rescue(messages: list[dict], reasoning: str, schema: dict | None, max_tokens: int, seed, timeout) -> dict:
    """Mẫu thinking bị cắt giữa chừng (hết max_tokens khi chưa trả lời): đóng </think> rồi bắt trả lời ngay.

    Template Qwen3.5 giữ nguyên khối <think> của tin nhắn assistant đứng sau câu hỏi cuối, nên dùng
    continue_final_message để model viết tiếp ngay sau </think>.
    """
    prefix = f"<think>\n{reasoning.rstrip()}\n\n{CUT_NOTE}\n</think>\n\n"
    msgs = messages + [{"role": "assistant", "content": prefix}]
    extra = {"top_k": 20, "continue_final_message": True, "add_generation_prompt": False,
             "chat_template_kwargs": {"enable_thinking": True}}
    kwargs = {"seed": seed} if seed is not None else {}
    if schema is not None:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    c = client() if timeout is None else client().with_options(timeout=timeout)
    r = c.chat.completions.create(model=config.VLLM_MODEL, messages=msgs, max_tokens=max_tokens, temperature=0.7,
                                  top_p=0.8, presence_penalty=1.5, extra_body=extra, **kwargs)
    ch = r.choices[0]
    # Phần sinh thêm có thể bị reasoning parser xếp vào reasoning nếu nó không thấy </think> trong đầu ra.
    content = ch.message.content or getattr(ch.message, "reasoning_content", None) or \
        getattr(ch.message, "reasoning", None) or ""
    return {"content": content, "parsed": _parse(content, schema), "finish": ch.finish_reason,
            "tokens": r.usage.completion_tokens if r.usage else 0}


def chat(messages: list[dict], *, schema: dict | None = None, thinking: bool = False, max_tokens: int = 1024,
         n: int = 1, seed: int | None = None, timeout: float | None = None, rescue_tokens: int = 400,
         **overrides) -> dict:
    """Gọi model một lần (n mẫu). Trả về {choices: [{content, reasoning, parsed, finish, rescued}], usage, latency}.

    - thinking=False tắt chế độ suy nghĩ qua chat_template_kwargs.
    - schema: ép đầu ra đúng JSON schema (structured outputs của vLLM). Với thinking=True, ràng buộc
      chỉ áp lên phần trả lời sau khi model nghĩ xong.
    - max_tokens tính cả phần thinking, nên đó cũng là giới hạn thinking.
    - Mẫu thinking hết token khi chưa trả lời được cứu bằng một lần gọi ngắn (rescue_tokens; 0 = tắt).
    """
    params = dict(SAMPLING["thinking" if thinking else "instruct"])
    params.update(overrides)
    extra = {"top_k": params.pop("top_k"), "chat_template_kwargs": {"enable_thinking": thinking}}
    kwargs = {}
    if schema is not None:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
    if seed is not None:
        kwargs["seed"] = seed
    c = client() if timeout is None else client().with_options(timeout=timeout)
    t0 = time.time()
    r = c.chat.completions.create(model=config.VLLM_MODEL, messages=messages, max_tokens=max_tokens, n=n,
                                  extra_body=extra, **params, **kwargs)
    out = []
    for ch in r.choices:
        content = ch.message.content or ""
        reasoning = getattr(ch.message, "reasoning_content", None) or getattr(ch.message, "reasoning", None) or ""
        out.append({"content": content, "reasoning": reasoning, "parsed": _parse(content, schema),
                    "finish": ch.finish_reason, "rescued": False})
    usage = r.usage.model_dump() if r.usage else {}

    # Cứu khi hết token mà chưa có câu trả lời dùng được: chưa trả lời gì, hoặc JSON bị cụt giữa chừng.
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
