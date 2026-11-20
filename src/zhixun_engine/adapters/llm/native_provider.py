"""引擎侧 PyTRiO 原生采样 SDK Provider（在工程 .venv 内运行）。

职责：
- 统一配置加载与参数校验（模型 ID / 后端 / 思考开关 / max_tokens / temperature /
  top_p / top_k / seed / 超时 / 调用预算），并记录脱敏后的实际生效配置；
- 通过外部解释器（已安装 pytrio 且复用全局登录）执行桥接脚本
  ``adapters/llm/pytrio_native.py``，请求/响应走 stdin/stdout JSON；
- 结构化失败分类、调用次数/Token 预算、脱敏审计；
- 决策提案解析（严格 JSON + 截断识别），供统一执行器校验后执行。

凭据不进入本进程：只由 PyTRiO SDK 在桥接解释器内从全局登录配置或运行时环境读取。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[4]
BRIDGE_PATH = Path(__file__).resolve().parent / "pytrio_native.py"
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "llm" / "native_provider.json"

CONFIG_SCHEMA = "zxe-native-pytrio/1.0"
FAILURE_CODES = (
    "PROVIDER_TIMEOUT", "PROVIDER_AUTH_FAILED", "PROVIDER_UNAVAILABLE",
    "PROVIDER_MODEL_UNAVAILABLE", "PROVIDER_RESPONSE_INVALID",
    "PROVIDER_DEGRADED", "PROVIDER_NOT_CONFIGURED", "BUDGET_EXHAUSTED",
    "TOKENIZER_UNAVAILABLE")


class NativeProviderError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message


class ProviderBudgetExceeded(NativeProviderError):
    def __init__(self, message: str) -> None:
        super().__init__("BUDGET_EXHAUSTED", message)


@dataclass
class ProviderUsage:
    calls: int = 0
    http_attempts: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    calls_log: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, *, kind: str, result: Mapping[str, Any],
               elapsed_s: float) -> None:
        usage = dict(result.get("usage") or {})
        self.calls += 1
        self.http_attempts += int(result.get("http_attempts", 1))
        self.prompt_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)
        self.total_tokens += int(usage.get("total_tokens") or 0)
        self.calls_log.append({
            "kind": kind, "at_epoch": round(time.time(), 3),
            "status": result.get("status"),
            "finish_reason": result.get("finish_reason"),
            "prompt_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
            "latency_ms": result.get("latency_ms"),
            "elapsed_s": round(elapsed_s, 3),
            "error_code": (result.get("error") or {}).get("code"),
        })

    def to_json(self) -> Dict[str, Any]:
        return {"calls": self.calls, "http_attempts": self.http_attempts,
                "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "calls_log": self.calls_log}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NativeProviderError("PROVIDER_NOT_CONFIGURED", message)


def validate_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """校验配置并返回规范化副本（不含任何凭据字段）。"""

    data = dict(config)
    _require(data.get("schema") == CONFIG_SCHEMA,
             "配置 schema 必须为 {}".format(CONFIG_SCHEMA))
    backend = str(data.get("backend") or "")
    _require(backend == "native_sdk",
             "后端必须是 native_sdk（PyTRiO 原生采样 SDK）")
    model_id = str(data.get("model_id") or "").strip()
    _require(bool(model_id), "model_id 不能为空")
    thinking = data.get("enable_thinking", False)
    _require(isinstance(thinking, bool), "enable_thinking 必须是布尔值")
    max_tokens = int(data.get("max_tokens", 1024))
    _require(16 <= max_tokens <= 8192, "max_tokens 必须在 [16, 8192]")
    temperature = float(data.get("temperature", 0.0))
    _require(0.0 <= temperature <= 2.0, "temperature 必须在 [0, 2]")
    top_p = float(data.get("top_p", 1.0))
    _require(0.0 < top_p <= 1.0, "top_p 必须在 (0, 1]")
    top_k = int(data.get("top_k", -1))
    _require(-1 <= top_k <= 1000, "top_k 必须在 [-1, 1000]")
    seed = data.get("seed", 0)
    _require(seed is None or isinstance(seed, int),
             "seed 必须是整数或 null")
    timeout_s = float(data.get("timeout_s", 120))
    _require(5 <= timeout_s <= 600, "timeout_s 必须在 [5, 600]")
    bridge_overhead_s = float(data.get("bridge_overhead_s", 90))
    _require(0 <= bridge_overhead_s <= 90, "bridge_overhead_s 必须在 [0, 90]")
    budget = dict(data.get("budget") or {})
    max_calls = int(budget.get("max_calls", 3))
    max_total_tokens = int(budget.get("max_total_tokens", 8192))
    _require(max_calls >= 0, "budget.max_calls 不能为负")
    _require(max_total_tokens >= 0, "budget.max_total_tokens 不能为负")
    interpreter_env = str(data.get("interpreter_env")
                          or "ZHIXUN_PYTRIO_PYTHON")
    interpreter_default = str(data.get("interpreter_default") or "python")
    normalized = {
        "schema": CONFIG_SCHEMA,
        "backend": backend,
        "model_id": model_id,
        "enable_thinking": bool(thinking),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "timeout_s": timeout_s,
        "bridge_overhead_s": bridge_overhead_s,
        "budget": {"max_calls": max_calls,
                   "max_total_tokens": max_total_tokens},
        "interpreter_env": interpreter_env,
        "interpreter_default": interpreter_default,
        "note": str(data.get("note") or ""),
    }
    adapter_env = data.get("adapter_path_env")
    if adapter_env is not None:
        _require(isinstance(adapter_env, str) and re.fullmatch(r"[A-Z_][A-Z0-9_]*", adapter_env),
                 "adapter_path_env 必须是环境变量名")
        normalized["adapter_path_env"] = adapter_env
    forbidden = [key for key in normalized
                 if any(token in key.lower()
                        for token in ("key", "secret", "token_"))]
    _require(not forbidden, "配置中不得包含凭据字段")
    return normalized


class NativePyTrioProvider:
    """PyTRiO 原生 SDK Provider（子进程桥接，复用全局登录）。"""

    def __init__(self, *, config_path: Optional[Path] = None,
                 config: Optional[Mapping[str, Any]] = None,
                 interpreter: Optional[str] = None,
                 evidence_dir: Optional[Path] = None) -> None:
        if config is None:
            path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
            config = json.loads(Path(path).read_text(encoding="utf-8"))
        self.config = validate_config(config)
        self.interpreter = str(
            interpreter
            or os.environ.get(self.config["interpreter_env"])
            or self.config["interpreter_default"])
        self.usage = ProviderUsage()
        self.models_log: List[Dict[str, Any]] = []
        self.evidence_dir = Path(evidence_dir) if evidence_dir else None
        self._audit_path = (self.evidence_dir / "native_provider_audit.jsonl"
                            if self.evidence_dir else None)

    # -- 脱敏配置 ------------------------------------------------------
    def sanitized_config(self) -> Dict[str, Any]:
        payload = dict(self.config)
        payload["interpreter"] = _mask_path(self.interpreter)
        payload["bridge"] = str(BRIDGE_PATH)
        payload["credentials"] = "由 PyTRiO SDK 在桥接解释器内加载，未进入本进程"
        return payload

    def readiness(self, *, live_enabled: Optional[bool] = None) -> Dict[str, Any]:
        enabled = (os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") == "1"
                   if live_enabled is None else bool(live_enabled))
        interpreter_exists = _interpreter_exists(self.interpreter)
        return {
            "ready": bool(enabled and interpreter_exists),
            "live_enabled": enabled,
            "interpreter_present": interpreter_exists,
            "interpreter_masked": _mask_path(self.interpreter),
            "bridge_present": BRIDGE_PATH.is_file(),
            "model_id": self.config["model_id"],
            "backend": self.config["backend"],
            "enable_thinking": self.config["enable_thinking"],
            "budget": dict(self.config["budget"]),
            "sanitized_config": self.sanitized_config(),
        }

    # -- 调用 ----------------------------------------------------------
    def _budget_check(self) -> None:
        budget = self.config["budget"]
        if self.usage.calls >= int(budget["max_calls"]):
            raise ProviderBudgetExceeded(
                "真实逻辑请求预算已用尽: {}/{}".format(
                    self.usage.calls, budget["max_calls"]))
        if self.usage.total_tokens >= int(budget["max_total_tokens"]):
            raise ProviderBudgetExceeded(
                "真实 Token 预算已用尽: {}/{}".format(
                    self.usage.total_tokens,
                    int(budget["max_total_tokens"])))

    def _run(self, request: Mapping[str, Any], *, kind: str) -> Dict[str, Any]:
        if kind != "models":
            # 控制面模型清单查询不计入采样逻辑请求预算
            self._budget_check()
        payload = dict(request)
        payload.setdefault("timeout_s", self.config["timeout_s"])
        payload.setdefault("model_id", self.config["model_id"])
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [self.interpreter, "-X", "utf8", str(BRIDGE_PATH)],
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True, text=True, encoding="utf-8",
                errors="replace",
                timeout=self.config["timeout_s"] + self.config["bridge_overhead_s"])
        except (subprocess.TimeoutExpired, OSError) as error:
            timed_out = isinstance(error, subprocess.TimeoutExpired)
            result = {"ok": False, "status": "FAILED",
                      "http_attempts": int(timed_out),
                      "error": {"code": ("PROVIDER_TIMEOUT" if timed_out else
                                         "PROVIDER_NOT_CONFIGURED"),
                                "type": ("SubprocessTimeout" if timed_out else
                                         "BridgeLaunchError"),
                                "message": ("桥接脚本执行超时" if timed_out else
                                            "无法启动桥接解释器")}}
        else:
            stdout = (completed.stdout or "").strip()
            try:
                start = stdout.find("{")
                result = json.loads(stdout[start:]) if start >= 0 else {}
                if not isinstance(result, dict) or not isinstance(result.get("ok"), bool):
                    raise ValueError("桥接输出不是预期 JSON")
            except ValueError:
                result = {"ok": False, "status": "FAILED", "http_attempts": 1,
                          "error": {"code": "PROVIDER_RESPONSE_INVALID",
                                    "type": "BridgeOutputError",
                                    "message": "桥接输出不是预期 JSON"}}
            result["returncode"] = completed.returncode
        elapsed = time.perf_counter() - started
        if not result.get("ok"):
            result.setdefault("http_attempts", 1)
        if kind == "models":
            self.models_log.append({"status": result.get("status"),
                                    "latency_ms": result.get("latency_ms")})
        else:
            self.usage.record(kind=kind, result=result, elapsed_s=elapsed)
        self._write_audit(kind, payload, result)
        return result

    def _write_audit(self, kind: str, request: Mapping[str, Any],
                     result: Mapping[str, Any]) -> None:
        if self._audit_path is None:
            return
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        sanitized_request = {key: value for key, value in request.items()
                             if key == "mode" or key == "max_tokens"}
        record = {"at_epoch": round(time.time(), 3), "kind": kind,
                  "request_sanitized": sanitized_request,
                  "result": {key: result.get(key) for key in
                             ("ok", "status", "finish_reason",
                              "prompt_tokens", "output_tokens", "usage",
                              "latency_ms", "http_attempts")},
                  "error": result.get("error"),
                  "credentials_logged": False}
        with self._audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    # -- 高层 API ------------------------------------------------------
    def models(self) -> Dict[str, Any]:
        return self._run({"mode": "models"}, kind="models")

    def sample(self, messages: Sequence[Mapping[str, str]],
               overrides: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        request = {
            "mode": "sample",
            "messages": [dict(message) for message in messages],
            "enable_thinking": self.config["enable_thinking"],
            "max_tokens": self.config["max_tokens"],
            "temperature": self.config["temperature"],
            "top_p": self.config["top_p"],
            "top_k": self.config["top_k"],
            "seed": self.config["seed"],
        }
        if overrides:
            request.update({key: value for key, value in overrides.items()
                            if key in ("enable_thinking", "max_tokens", "max_input_tokens", "tokenizer_dir",
                                       "temperature", "top_p", "top_k",
                                       "seed", "timeout_s")})
        adapter_env = self.config.get("adapter_path_env")
        if adapter_env:
            adapter = os.environ.get(adapter_env, "")
            if not re.fullmatch(r"trio://[A-Za-z0-9._/-]+", adapter):
                return {"ok": False, "status": "FAILED", "http_attempts": 0,
                        "error": {"code": "PROVIDER_NOT_CONFIGURED",
                                  "message": "缺少合法的 PyTRiO sampler adapter URI"}}
            request["adapter_path"] = adapter
        return self._run(request, kind="sample")

    # -- 决策提案 ------------------------------------------------------
    def propose(self, *, evidence_pack: Mapping[str, Any],
                menu: Mapping[str, Any],
                system_prompt: Optional[str] = None) -> Dict[str, Any]:
        """向 Qwen 发送只含聚合证据的决策输入，返回结构化提案/失败码。"""

        allowed_actions = list(menu.get("menu_actions") or ["KEEP", "TRAIN"])
        presets = list(menu.get("menu_presets") or [])
        evidence_ids = [str(item) for item in
                        evidence_pack.get("evidence_ids") or []]
        system = system_prompt or (
            "你是工业模型演进决策器。只能从给定动作集合中选择一个动作，"
            "只能引用给定证据 ID，只能选择已登记的训练预设。"
            "只输出一个 JSON 对象，不要输出任何其他文字。")
        user = json.dumps({
            "task": "choose_one_action",
            "allowed_actions": allowed_actions,
            "registered_training_presets": presets,
            "evidence_ids": evidence_ids,
            "evidence_pack": evidence_pack,
            "output_schema": {
                "decision": "KEEP|TRAIN",
                "preset_id": "必须来自 registered_training_presets（TRAIN 时必填）",
                "evidence_ids": "证据 ID 列表（必须是 evidence_ids 子集）",
                "reason": "一句话理由",
                "expected_gain": "数字（相对改善估计，可为 0）",
                "risk": "low|mid|high",
            },
        }, ensure_ascii=False, sort_keys=True)
        prompt_material = "{}\n{}".format(system, user)
        result = self.sample([
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ])
        if not result.get("ok"):
            error = dict(result.get("error") or {})
            return {"status": "FAILED",
                    "reason_code": error.get("code") or "PROVIDER_DEGRADED",
                    "proposal": None, "usage": self.usage.to_json(),
                    "prompt_sha256": _sha256_text(prompt_material),
                    "system_prompt_sha256": _sha256_text(system),
                    "user_payload_sha256": _sha256_text(user),
                    "error": error}
        text = str(result.get("text") or "")
        finish_reason = str(result.get("finish_reason") or "")
        proposal, parse_error = _parse_json_object(text)
        status = "PROPOSED"
        reason_code = "OK"
        if finish_reason == "length":
            status = "TRUNCATED"
            reason_code = "JSON_TRUNCATED"
            proposal = None
        elif proposal is None:
            status = "INVALID_JSON"
            reason_code = "PROVIDER_RESPONSE_INVALID"
        return {"status": status, "reason_code": reason_code,
                "proposal": proposal,
                "parse_error": parse_error,
                "finish_reason": finish_reason,
                "text_sha256": _sha256_text(text),
                "text_length": len(text),
                "prompt_sha256": _sha256_text(prompt_material),
                "system_prompt_sha256": _sha256_text(system),
                "user_payload_sha256": _sha256_text(user),
                "usage": self.usage.to_json(),
                "model_id": result.get("model_id")}


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _mask_path(value: str) -> str:
    text = str(value)
    if len(text) <= 12:
        return text
    return text[:6] + "..." + text[-6:]


def _interpreter_exists(interpreter: str) -> bool:
    import shutil

    if os.path.isabs(interpreter) or os.sep in interpreter:
        return Path(interpreter).is_file()
    return shutil.which(interpreter) is not None


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_json_object(text: str) -> tuple[Optional[Dict[str, Any]],
                                           Optional[str]]:
    text = (text or "").strip()
    if not text:
        return None, "EMPTY_RESPONSE"
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value, None
        return None, "NOT_OBJECT"
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        return None, "NO_JSON_OBJECT"
    try:
        value = json.loads(match.group(0))
        if isinstance(value, dict):
            return value, "EXTRACTED_FROM_TEXT"
        return None, "NOT_OBJECT"
    except json.JSONDecodeError as error:
        return None, "JSON_DECODE_ERROR: {}".format(error)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行：加载配置并打印脱敏生效配置/就绪状态（不发起真实调用）。"""

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--interpreter", default=None)
    parser.add_argument("--env-check", action="store_true")
    args = parser.parse_args(argv)
    provider = NativePyTrioProvider(config_path=Path(args.config),
                                    interpreter=args.interpreter)
    payload = provider.readiness()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ready"] else 3


if __name__ == "__main__":
    sys.exit(main())
