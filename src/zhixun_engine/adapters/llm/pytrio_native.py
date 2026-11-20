"""PyTRiO 原生采样 SDK 桥接脚本（在安装了 ``pytrio`` 的解释器下运行）。

由引擎侧 ``adapters/llm/native_provider.py`` 以子进程方式调用：

    <pytrio-python> pytrio_native.py   （stdin 一个 JSON 请求，stdout 一个 JSON 响应）

请求字段（mode=models 时只需要 mode）：
    mode: models | sample
    model_id, messages, enable_thinking, max_tokens, temperature, top_p, top_k,
    seed, timeout_s

响应字段：ok/status/model_id/text/finish_reason/usage/prompt_tokens/output_tokens/
latency_ms/models/error{code,type,message}/tokenizer_class。

约束：
- 不在 stdout/stderr 打印任何凭据；凭据只由 PyTRiO SDK 从全局登录配置或运行时 env 加载。
- 本脚本只做一次逻辑请求，不重试；超时/鉴权/模型不可用分类后返回结构化错误。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from traceback import extract_tb


def _classify(error: Exception) -> str:
    if isinstance(error, TimeoutError):
        return "PROVIDER_TIMEOUT"
    status = getattr(error, "status_code", 0)
    if status in (401, 403):
        return "PROVIDER_AUTH_FAILED"
    if status in (408, 504):
        return "PROVIDER_TIMEOUT"
    if isinstance(status, int) and 500 <= status < 600:
        return "PROVIDER_UNAVAILABLE"
    text = "{}: {}".format(type(error).__name__, error).lower()
    if "timeout" in text or "timed out" in text:
        return "PROVIDER_TIMEOUT"
    if any(token in text for token in ("auth", "api key", "unauthorized",
                                       "credential", "403", "401")):
        return "PROVIDER_AUTH_FAILED"
    if "not supported" in text or "unsupported_model" in text or \
            "model" in text and "not found" in text:
        return "PROVIDER_MODEL_UNAVAILABLE"
    if any(token in text for token in ("connect", "unavailable", "network",
                                       "dns", "refused")):
        return "PROVIDER_UNAVAILABLE"
    if any(token in text for token in ("json", "validation", "parse",
                                       "pydantic")):
        return "PROVIDER_RESPONSE_INVALID"
    return "PROVIDER_DEGRADED"


def _models_response(client) -> dict:  # type: ignore[no-untyped-def]
    capabilities = client.get_server_capabilities()
    models = []
    for model in capabilities.supported_models:
        models.append({
            "model_id": model.model_name,
            "max_context_length": model.max_context_length,
            "sampling_available": bool(model.sampling.available),
            "sampling_max_tokens": model.sampling.max_tokens_per_request,
            "sampling_max_seq_len": model.sampling.max_seq_len,
            "training_available": bool(model.training.available),
            "training_max_tokens": model.training.max_tokens_per_request,
        })
    return {"ok": True, "status": "MODELS", "models": models,
            "n_models": len(models), "model_id": None}


class SamplingResponseError(ValueError):
    pass


def _sample_response(client, request: dict, progress: dict) -> dict:  # type: ignore[no-untyped-def]
    from pytrio.types import ModelInput, SamplingParams

    model_id = str(request["model_id"])
    progress["stage"] = "create_sampling_client"
    adapter = request.get("adapter_path")
    sampling = (client.create_sampling_client(model_id, model_path=adapter)
                if adapter else client.create_sampling_client(model_id))
    progress["stage"] = "load_tokenizer"
    tokenizer_started = time.perf_counter()
    tokenizer_dir = request.get("tokenizer_dir")
    if tokenizer_dir:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    else:
        tokenizer = sampling.get_tokenizer()
    progress["tokenizer_ms"] = round((time.perf_counter() - tokenizer_started) * 1000, 1)
    messages = list(request.get("messages") or [])
    if not messages:
        raise ValueError("messages 不能为空")
    enable_thinking = bool(request.get("enable_thinking", False))
    progress["stage"] = "render_chat_template"
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=enable_thinking)
    if not isinstance(text, str):
        raise TypeError("聊天模板未返回单条文本")
    progress["stage"] = "encode_prompt"
    input_ids = tokenizer.encode(text, add_special_tokens=False)
    progress["rendered_input_tokens"] = len(input_ids)
    max_input_tokens = request.get("max_input_tokens")
    if max_input_tokens is not None and len(input_ids) > int(max_input_tokens):
        return {"ok": False, "status": "FAILED",
                "error": {"code": "RENDERED_PROMPT_OVERSIZE", "stage": "encode_prompt"}}
    prompt = ModelInput.from_ints(input_ids)
    seed = request.get("seed")
    progress["stage"] = "prepare_sampling"
    params = SamplingParams(
        max_tokens=int(request.get("max_tokens") or 1024),
        seed=None if seed is None else int(seed),
        temperature=float(request.get("temperature", 0.0)),
        top_p=float(request.get("top_p", 1.0)),
        top_k=int(request.get("top_k", -1)))
    progress.update(stage="submit_sampling", http_attempts=1)
    submit_started = time.perf_counter()
    response = sampling.sample(prompt, num_samples=1,
                               sampling_params=params)
    progress["submit_ms"] = round((time.perf_counter() - submit_started) * 1000, 1)
    progress["stage"] = "await_sampling"
    if hasattr(response, "result"):
        # SDK 返回 APIFuture（已提交的线程安全异步结果），阻塞等待逻辑响应
        wait_started = time.perf_counter()
        try:
            response = response.result()
        finally:
            progress["await_ms"] = round((time.perf_counter() - wait_started) * 1000, 1)
    progress["stage"] = "parse_sampling_response"
    if not response.sequences:
        raise SamplingResponseError("采样响应没有序列")
    sequence = response.sequences[0]
    text = sequence.text
    # The Actor can include the tokenizer's EOS marker in decoded text.
    eos = getattr(tokenizer, "eos_token", None)
    if isinstance(text, str) and sequence.stop_reason == "stop" and eos:
        text = text.removesuffix(eos)
    if not isinstance(text, str) or not text.strip():
        raise SamplingResponseError("采样响应没有可用文本")
    return {
        "ok": True, "status": "SAMPLED", "model_id": model_id,
        "text": text,
        "finish_reason": sequence.stop_reason,
        "prompt_tokens": int(response.input_tokens),
        "output_tokens": int(response.output_tokens),
        "usage": {"input_tokens": int(response.input_tokens),
                  "output_tokens": int(response.output_tokens),
                  "total_tokens": int(response.input_tokens) +
                  int(response.output_tokens)},
        "tokenizer_class": type(tokenizer).__name__,
        "enable_thinking": enable_thinking,
    }


def _sanitize_sys_path() -> None:
    """移除脚本所在目录，避免同目录的引擎适配器 ``pytrio.py`` 遮蔽 PyTRiO SDK。"""

    import os

    script_dir = os.path.dirname(os.path.abspath(__file__))
    cleaned = []
    for entry in sys.path:
        try:
            resolved = os.path.abspath(entry or os.getcwd())
        except (OSError, ValueError):
            resolved = ""
        if resolved == script_dir:
            continue
        cleaned.append(entry)
    sys.path[:] = cleaned


def main() -> int:
    started = time.perf_counter()
    _sanitize_sys_path()
    try:
        request = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        print(json.dumps({"ok": False, "status": "FAILED",
                          "error": {"code": "PROVIDER_RESPONSE_INVALID",
                                    "type": "RequestJSONError",
                                    "message": "桥接请求不是合法 JSON"}},
                         ensure_ascii=False))
        return 0
    output: dict = {"ok": False, "status": "FAILED", "http_attempts": 0,
                    "mode": request.get("mode", "sample")}
    progress = {"stage": "configure_sdk", "http_attempts": 0}
    try:
        import pytrio

        timeout = float(request.get("timeout_s") or 120.0)
        pytrio.configure(
            sampling_timeout_seconds=int(max(30, timeout)),
            sampling_first_chunk_timeout_seconds=float(max(10, timeout)),
            sampling_chunk_idle_timeout_seconds=float(max(10, min(60, timeout))),
            request_timeout_seconds=int(max(10, timeout)),
            retry_max_attempts=1, sampling_retry_timeout_seconds=0,
            log_level="ERROR")
        progress["stage"] = "create_service_client"
        client = pytrio.ServiceClient()
        if request.get("mode") == "models":
            progress.update(stage="get_models", http_attempts=1)
            output.update(_models_response(client))
        else:
            output.update(_sample_response(client, request, progress))
    except Exception as error:
        # SDK exception messages and frame locals can include credentials or requests.
        stage = progress["stage"]
        status = getattr(error, "status_code", None)
        code = _classify(error)
        if code == "PROVIDER_DEGRADED" and stage in (
                "load_tokenizer", "render_chat_template", "encode_prompt"):
            code = "TOKENIZER_UNAVAILABLE"
        elif isinstance(error, SamplingResponseError):
            code = "PROVIDER_RESPONSE_INVALID"
        output.update({
            "ok": False, "status": "FAILED",
            "error": {"code": code,
                      "type": type(error).__name__,
                      "message": "PyTRiO 调用失败 ({})".format(stage),
                      "stage": stage,
                      "http_status": status if isinstance(status, int) else None,
                      "frames": [{"file": Path(frame.filename).name,
                                  "line": frame.lineno, "function": frame.name}
                                 for frame in extract_tb(error.__traceback__)]}})
    output["http_attempts"] = progress["http_attempts"]
    output["sampling_diagnostics"] = {
        key: progress[key] for key in
        ("stage", "tokenizer_ms", "rendered_input_tokens", "submit_ms", "await_ms")
        if key in progress}
    output["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    print(json.dumps(output, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
