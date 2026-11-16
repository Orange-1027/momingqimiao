"""PyTRiO Provider 适配（模型 ID / endpoint / 凭据全部运行时注入）。

约束与设计：
- 本仓库不包含任何真实凭据或真实模型 ID；只登记注入变量名。
- 默认拒绝真实调用：必须显式设置 ZHIXUN_LLM_ENABLE_LIVE=1，且仅在获授权的联调窗口使用。
- endpoint 与 model_id 必须同时命中批准清单（PYTRIO_APPROVED_ENDPOINTS / PYTRIO_APPROVED_MODELS），
  否则 ProviderConfigError；绝不回退到任何默认 URL 或默认模型。
- 请求使用 OpenAI 兼容 chat/completions；超时、有界重试（显式计数、由 Harness 计量）、
  失败映射为 ProviderTimeout/ProviderUnavailable/ProviderRateLimited/ProviderAuthError，
  最终由 decision_policy 回落规则 KEEP。
- 响应解析为 LLMResponse；结构化字段严格校验在 decision_policy 完成（本模块不信任输出）。
- 凭据不进入日志、审计、SQLite 或实验记录；仅保存脱敏端点、模型身份、request_id、
  Prompt/输入摘要哈希、响应摘要哈希与 usage。

证据类别：真实调用产生 PLATFORM_LLM（联调证据），但本轮 authorization 仅本地模拟，
因此本模块不执行任何真实请求；未注入时 fail-closed。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

from zhixun_engine.adapters.llm.mock_provider import (
    LLMResponse,
    ProviderAuthError,
    ProviderConfigError,
    ProviderError,
    ProviderRateLimited,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
    approx_tokens,
    sha256_text,
)

LIVE_ENABLE_ENV = "ZHIXUN_LLM_ENABLE_LIVE"
DEFAULT_CHAT_PATH = "/chat/completions"
PYTRIO_PUBLIC_API = "https://pytrio.com/api/openai/v1"
DEFAULT_TIMEOUT_SECONDS = 20.0
DEFAULT_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_MAX_RETRIES = 1
DEFAULT_RETRY_BACKOFF_SECONDS = 0.5
DEFAULT_MAX_OUTPUT_TOKENS = 150
DEFAULT_RETRY_STATUS = (429, 500, 502, 503, 504)

ENV_KEYS = {
    "base_url": "PYTRIO_BASE_URL",
    "api_key": "PYTRIO_API_KEY",
    "secret_file": "PYTRIO_SECRET_FILE",
    "model_id": "PYTRIO_MODEL_ID",
    "approved_endpoints": "PYTRIO_APPROVED_ENDPOINTS",
    "approved_models": "PYTRIO_APPROVED_MODELS",
    "timeout_seconds": "PYTRIO_TIMEOUT_S",
    "max_retries": "PYTRIO_MAX_RETRIES",
    "max_output_tokens": "PYTRIO_MAX_OUTPUT_TOKENS",
    "allow_insecure_localhost": "PYTRIO_ALLOW_INSECURE_LOCALHOST",
}


def _as_bool(value: Optional[str]) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _split_list(value: Optional[str]) -> Tuple[str, ...]:
    if not value:
        return ()
    return tuple(item.strip() for item in str(value).split(",") if item.strip())


def normalize_endpoint(url: str) -> str:
    parsed = urlsplit(str(url).strip())
    path = parsed.path.rstrip("/")
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, "", ""))


def mask_endpoint(url: str) -> str:
    """脱敏端点：去掉 query/fragment（可能含临时凭据），其余保留。"""
    try:
        return normalize_endpoint(url)
    except ValueError:
        return "<invalid-url>"


def _safe_float(value: Optional[str], default: float, minimum: float, maximum: float,
                name: str) -> float:
    if value is None or str(value).strip() == "":
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ProviderConfigError("{} 不是合法数字".format(name))
    if not (minimum <= number <= maximum):
        raise ProviderConfigError(
            "{} 超出允许范围 [{}, {}]: {}".format(name, minimum, maximum, number))
    return number


def _safe_int(value: Optional[str], default: int, minimum: int, maximum: int,
              name: str) -> int:
    if value is None or str(value).strip() == "":
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ProviderConfigError("{} 不是合法整数".format(name))
    if not (minimum <= number <= maximum):
        raise ProviderConfigError(
            "{} 超出允许范围 [{}, {}]: {}".format(name, minimum, maximum, number))
    return number


@dataclass(frozen=True)
class PytrioRuntimeConfig:
    base_url: str
    model_id: str
    approved_endpoints: Tuple[str, ...]
    approved_models: Tuple[str, ...]
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS
    retry_on_http_status: Tuple[int, ...] = DEFAULT_RETRY_STATUS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    temperature: float = 0.0
    chat_completions_path: str = DEFAULT_CHAT_PATH
    live_enabled: bool = False
    api_key_source: str = "env"
    _api_key: str = field(default="", repr=False, compare=False)

    # -- 安全摘要（可写审计/日志，不含凭据） -----------------------------
    def safe_summary(self) -> Dict[str, Any]:
        key_digest = hashlib.sha256(self._api_key.encode("utf-8")).hexdigest() if self._api_key else ""
        return {
            "provider": "pytrio",
            "route": "PYTRIO",
            "endpoint": mask_endpoint(self.base_url),
            "endpoint_sha256": hashlib.sha256(
                normalize_endpoint(self.base_url).encode("utf-8")).hexdigest(),
            "model_id": self.model_id,
            "approved_endpoints_count": len(self.approved_endpoints),
            "approved_models_count": len(self.approved_models),
            "api_key_present": bool(self._api_key),
            "api_key_source": self.api_key_source,
            "api_key_fingerprint": ("sha256:" + key_digest[:12]) if key_digest else None,
            "live_enabled": self.live_enabled,
            "timeout_seconds": self.timeout_seconds,
            "connect_timeout_seconds": self.connect_timeout_seconds,
            "max_retries": self.max_retries,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
        }

    @property
    def api_key(self) -> str:
        return self._api_key

    def __repr__(self) -> str:  # 防止意外打印凭据
        return "PytrioRuntimeConfig(model_id={!r}, endpoint={!r}, live_enabled={!r})".format(
            self.model_id, mask_endpoint(self.base_url), self.live_enabled)


def resolve_api_key(env: Mapping[str, str], *,
                    global_login_path: Optional[Path] = None) -> Tuple[str, str]:
    """返回 (key, source)；key 只在本函数返回值中存在，不打印。"""
    key = str(env.get(ENV_KEYS["api_key"]) or "").strip()
    if key:
        return key, "env"
    secret_file = str(env.get(ENV_KEYS["secret_file"]) or "").strip()
    if secret_file:
        path = Path(secret_file)
        if not path.is_file():
            raise ProviderConfigError("PYTRIO_SECRET_FILE 指向的文件不存在")
        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ProviderConfigError("读取 PYTRIO_SECRET_FILE 失败: {}".format(type(exc).__name__))
        if not content:
            raise ProviderConfigError("PYTRIO_SECRET_FILE 内容为空")
        return content, "secret_file"
    if global_login_path is not None and global_login_path.is_file():
        try:
            import tomllib
        except ImportError:
            raise ProviderConfigError("全局登录读取需要 Python 3.11+；可使用 PYTRIO_API_KEY 注入") from None
        try:
            with global_login_path.open("rb") as handle:
                saved = tomllib.load(handle).get("api_key")
        except (OSError, ValueError):
            raise ProviderConfigError("无法读取 PyTRiO 全局登录") from None
        if not isinstance(saved, str) or not saved.strip():
            raise ProviderConfigError("PyTRiO 全局登录缺少可用凭据")
        return saved.strip(), "global_login"
    raise ProviderConfigError(
        "缺少凭据注入：请设置 {} 或 {}".format(ENV_KEYS["api_key"], ENV_KEYS["secret_file"]))


def build_runtime_config(env: Optional[Mapping[str, str]] = None,
                         defaults: Optional[Mapping[str, Any]] = None) -> PytrioRuntimeConfig:
    """从运行时环境构造配置；任何缺失/越权都 fail-closed。"""
    use_global_login = env is None
    env = dict(os.environ if env is None else env)
    defaults = dict(defaults or {})

    if not _as_bool(env.get(LIVE_ENABLE_ENV)):
        raise ProviderConfigError(
            "live_calls_disabled: 未设置 {}={}。本轮授权仅本地模拟；真实调用需获授权后显式开启。"
            .format(LIVE_ENABLE_ENV, "1"))

    base_url = str(env.get(ENV_KEYS["base_url"]) or "").strip()
    model_id = str(env.get(ENV_KEYS["model_id"]) or "").strip()
    if not base_url:
        raise ProviderConfigError("缺少 {}（运行时注入，不得写死）".format(ENV_KEYS["base_url"]))
    if not model_id:
        raise ProviderConfigError("缺少 {}（运行时注入，不得写死）".format(ENV_KEYS["model_id"]))

    approved_endpoints = tuple(normalize_endpoint(item) for item in
                               _split_list(env.get(ENV_KEYS["approved_endpoints"])))
    approved_models = _split_list(env.get(ENV_KEYS["approved_models"]))
    if not approved_endpoints:
        raise ProviderConfigError("缺少批准 endpoint 清单 {}（不提供默认值）".format(
            ENV_KEYS["approved_endpoints"]))
    if not approved_models:
        raise ProviderConfigError("缺少批准模型清单 {}（不提供默认值）".format(
            ENV_KEYS["approved_models"]))

    normalized = normalize_endpoint(base_url)
    if normalized not in approved_endpoints:
        raise ProviderConfigError(
            "endpoint_not_approved: 运行时 endpoint 不在批准清单内（批准数量 {}）".format(
                len(approved_endpoints)))
    parsed = urlsplit(normalized)
    allow_insecure = _as_bool(env.get(ENV_KEYS["allow_insecure_localhost"]))
    local_host = (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}
    if parsed.scheme != "https" and not (allow_insecure and local_host):
        raise ProviderConfigError(
            "endpoint_insecure: 只允许 https；仅本地联调可在设置 {} 后使用 localhost。".format(
                ENV_KEYS["allow_insecure_localhost"]))
    if model_id not in approved_models:
        raise ProviderConfigError(
            "model_not_approved: 运行时模型 ID 不在批准清单内（批准数量 {}）".format(
                len(approved_models)))

    login_path = (Path.home() / ".pytrio" / "config.toml"
                  if use_global_login and normalized == PYTRIO_PUBLIC_API else None)
    api_key, key_source = resolve_api_key(env, global_login_path=login_path)
    timeout = _safe_float(env.get(ENV_KEYS["timeout_seconds"]),
                          float(defaults.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
                          1.0, 120.0, ENV_KEYS["timeout_seconds"])
    connect_timeout = _safe_float(None,
                                  float(defaults.get("connect_timeout_seconds",
                                                     DEFAULT_CONNECT_TIMEOUT_SECONDS)),
                                  0.5, 30.0, "connect_timeout_seconds")
    retries = _safe_int(env.get(ENV_KEYS["max_retries"]),
                        int(defaults.get("max_retries", DEFAULT_MAX_RETRIES)),
                        0, 2, ENV_KEYS["max_retries"])
    backoff = _safe_float(None, float(defaults.get("retry_backoff_seconds",
                                                   DEFAULT_RETRY_BACKOFF_SECONDS)),
                          0.0, 10.0, "retry_backoff_seconds")
    output_tokens = _safe_int(env.get(ENV_KEYS["max_output_tokens"]),
                              int(defaults.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS)),
                              16, 2048, ENV_KEYS["max_output_tokens"])
    retry_status = tuple(int(item) for item in defaults.get("retry_on_http_status",
                                                            DEFAULT_RETRY_STATUS))
    return PytrioRuntimeConfig(
        base_url=normalized,
        model_id=model_id,
        approved_endpoints=approved_endpoints,
        approved_models=approved_models,
        timeout_seconds=timeout,
        connect_timeout_seconds=connect_timeout,
        max_retries=retries,
        retry_backoff_seconds=backoff,
        retry_on_http_status=retry_status,
        max_output_tokens=output_tokens,
        temperature=float(defaults.get("temperature", 0.0)),
        chat_completions_path=str(defaults.get("chat_completions_path", DEFAULT_CHAT_PATH)),
        live_enabled=True,
        api_key_source=key_source,
        _api_key=api_key,
    )


@dataclass(frozen=True)
class TransportResult:
    status: int
    body: str
    latency_ms: float


Transport = Callable[[str, Mapping[str, str], Mapping[str, Any],
                      Tuple[float, float]], TransportResult]


def requests_transport(url: str, headers: Mapping[str, str],
                       payload: Mapping[str, Any],
                       timeout: Tuple[float, float]) -> TransportResult:
    """默认 transport：requests（真实网络，仅在 live 开启且获授权时使用）。"""
    try:
        import requests
    except ImportError as exc:  # pragma: no cover - 主环境有 requests
        raise ProviderConfigError("requests 未安装，无法执行真实请求: {}".format(exc))
    started = time.monotonic()
    try:
        response = requests.post(url, json=dict(payload), headers=dict(headers),
                                 timeout=timeout, allow_redirects=False)
    except requests.Timeout as exc:
        raise ProviderTimeout("请求超时: {}".format(type(exc).__name__))
    except requests.RequestException as exc:
        raise ProviderUnavailable("请求失败: {}".format(type(exc).__name__))
    latency_ms = (time.monotonic() - started) * 1000.0
    return TransportResult(status=int(response.status_code), body=response.text,
                           latency_ms=latency_ms)


class PytrioProvider:
    """PyTRiO（OpenAI 兼容）Provider；所有真实调用必须走注入配置。"""

    route = "PYTRIO"

    def __init__(self, config: PytrioRuntimeConfig,
                 transport: Optional[Transport] = None,
                 sleep: Optional[Callable[[float], None]] = None,
                 clock: Optional[Callable[[], float]] = None) -> None:
        if not isinstance(config, PytrioRuntimeConfig):
            raise ProviderConfigError("PytrioProvider 需要 PytrioRuntimeConfig")
        if not config.live_enabled:
            raise ProviderConfigError("live_calls_disabled: 配置未开启真实调用")
        self.config = config
        self._transport = transport or requests_transport
        self._sleep = sleep or time.sleep
        self._clock = clock or time.monotonic
        self.calls: list = []
        self.call_count = 0
        self.http_attempt_count = 0

    # -- 内部 ------------------------------------------------------------
    @property
    def endpoint(self) -> str:
        path = self.config.chat_completions_path
        if not path.startswith("/"):
            path = "/" + path
        return self.config.base_url.rstrip("/") + path

    def _headers(self) -> Dict[str, str]:
        return {"Content-Type": "application/json",
                "Authorization": "Bearer {}".format(self.config.api_key)}

    def _payload(self, system_prompt: str, summary_json: str, output_limit: int) -> Dict[str, Any]:
        return {
            "model": self.config.model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": summary_json},
            ],
            "max_tokens": output_limit,
            "temperature": self.config.temperature,
        }

    @staticmethod
    def _parse_envelope(body: str) -> Tuple[str, Dict[str, Any], Optional[str]]:
        try:
            envelope = json.loads(body)
        except (TypeError, ValueError):
            raise ProviderResponseError("响应不是合法 JSON 信封")
        if not isinstance(envelope, Mapping):
            raise ProviderResponseError("响应信封不是 JSON 对象")
        choices = envelope.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("响应缺少 choices")
        choice = choices[0] if isinstance(choices[0], Mapping) else {}
        message = choice.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, str) or not content.strip():
            reason = choice.get("finish_reason")
            note = "（finish_reason=length）" if reason == "length" else ""
            raise ProviderResponseError("响应缺少 message.content 文本" + note, http_status=200)
        usage_raw = envelope.get("usage") or {}
        usage: Dict[str, Any] = {"source": "PROVIDER_USAGE"}
        if isinstance(usage_raw, Mapping):
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                if key in usage_raw:
                    usage[key] = usage_raw[key]
            if not any(key in usage for key in ("prompt_tokens", "completion_tokens",
                                                "total_tokens")):
                usage["source"] = "USAGE_UNKNOWN"
        else:
            usage["source"] = "USAGE_UNKNOWN"
        response_id = envelope.get("id")
        return content, usage, (str(response_id) if response_id is not None else None)

    def _map_http_error(self, status: int) -> ProviderError:
        if status in (401, 403):
            return ProviderAuthError("鉴权失败 HTTP {}".format(status), http_status=status)
        if status == 429:
            return ProviderRateLimited("限流 HTTP 429", http_status=status)
        if 500 <= status <= 599:
            return ProviderUnavailable("Provider 服务端错误 HTTP {}".format(status),
                                       http_status=status)
        return ProviderResponseError("非预期 HTTP {}".format(status), http_status=status)

    # -- 调用 ------------------------------------------------------------
    def propose(self, system_prompt: str, summary_json: str,
                output_limit: Optional[int] = None) -> LLMResponse:
        self.call_count += 1
        limit = min(int(output_limit or self.config.max_output_tokens),
                    self.config.max_output_tokens)
        payload = self._payload(system_prompt, summary_json, limit)
        headers = self._headers()
        timeout = (self.config.connect_timeout_seconds, self.config.timeout_seconds)
        endpoint = self.endpoint
        started_outer = self._clock()
        last_error: Optional[ProviderError] = None
        attempts = 0
        for attempt in range(self.config.max_retries + 1):
            attempts = attempt + 1
            try:
                self.http_attempt_count += 1
                result = self._transport(endpoint, headers, payload, timeout)
            except ProviderError as exc:
                last_error = exc
                if attempt < self.config.max_retries and exc.retryable:
                    self._sleep(self.config.retry_backoff_seconds)
                    continue
                break
            if result.status == 200:
                content, usage, upstream_id = self._parse_envelope(result.body)
                latency_ms = (self._clock() - started_outer) * 1000.0
                self.calls.append({
                    "attempt": attempts,
                    "status": result.status,
                    "latency_ms": round(latency_ms, 3),
                    "response_sha256": sha256_text(content),
                    "usage": dict(usage),
                    "endpoint": mask_endpoint(endpoint),
                    "model_id": self.config.model_id,
                })
                return LLMResponse(
                    provider="pytrio", route=self.route,
                    model_id=self.config.model_id, text=content, usage=usage,
                    request_id=upstream_id or "pytrio-req-{}".format(len(self.calls)),
                    latency_ms=latency_ms, retries=attempts - 1,
                    response_sha256=sha256_text(content),
                )
            error = self._map_http_error(int(result.status))
            last_error = error
            self.calls.append({
                "attempt": attempts, "status": result.status,
                "latency_ms": round(result.latency_ms, 3),
                "error_code": error.code,
                "endpoint": mask_endpoint(endpoint),
                "model_id": self.config.model_id,
            })
            if error.retryable and attempt < self.config.max_retries:
                self._sleep(self.config.retry_backoff_seconds)
                continue
            break
        if last_error is None:  # pragma: no cover - 防御
            last_error = ProviderUnavailable("未知 Provider 失败")
        raise last_error

    # -- 环境自检 / 连通性探测 ------------------------------------------
    def probe(self) -> Dict[str, Any]:
        """最小连通性探测：一次请求、无重试、小输出；仅获授权后执行。

        返回脱敏结果（不含凭据、不含完整响应正文），供 11-13 联调清单判定。
        """
        payload = {
            "model": self.config.model_id,
            "messages": [
                {"role": "system", "content": "只回复 OK，不要输出其他内容。"},
                {"role": "user", "content": "ping"},
            ],
            "max_tokens": 8,
            "temperature": 0.0,
        }
        started = self._clock()
        try:
            result = self._transport(self.endpoint, self._headers(), payload,
                                     (self.config.connect_timeout_seconds,
                                      self.config.timeout_seconds))
            latency_ms = (self._clock() - started) * 1000.0
            text_sha = sha256_text(result.body)
            return {
                "ok": result.status == 200,
                "http_status": int(result.status),
                "latency_ms": round(latency_ms, 3),
                "endpoint": mask_endpoint(self.endpoint),
                "model_id": self.config.model_id,
                "response_body_sha256": text_sha,
                "response_body_bytes": len(result.body.encode("utf-8")),
                "note": "只记录响应摘要，不打印完整正文；不代表正式平台验收。",
            }
        except ProviderError as exc:
            return {
                "ok": False,
                "error": exc.audit(),
                "endpoint": mask_endpoint(self.endpoint),
                "model_id": self.config.model_id,
            }


def provider_from_env(contract: Optional[Mapping[str, Any]] = None,
                      env: Optional[Mapping[str, str]] = None, *,
                      no_retries: bool = False) -> PytrioProvider:
    routes = ((contract or {}).get("routes") or {}).get("PYTRIO") or {}
    defaults = {
        "timeout_seconds": routes.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS),
        "connect_timeout_seconds": routes.get("connect_timeout_seconds",
                                              DEFAULT_CONNECT_TIMEOUT_SECONDS),
        "max_retries": routes.get("max_retries", DEFAULT_MAX_RETRIES),
        "retry_backoff_seconds": routes.get("retry_backoff_seconds",
                                            DEFAULT_RETRY_BACKOFF_SECONDS),
        "retry_on_http_status": tuple(routes.get("retry_on_http_status",
                                                 DEFAULT_RETRY_STATUS)),
        "max_output_tokens": routes.get("max_output_tokens", DEFAULT_MAX_OUTPUT_TOKENS),
        "temperature": routes.get("temperature", 0.0),
        "chat_completions_path": routes.get("chat_completions_path", DEFAULT_CHAT_PATH),
    }
    config = build_runtime_config(env=env, defaults=defaults)
    if no_retries and config.max_retries:
        config = replace(config, max_retries=0)
    return PytrioProvider(config)
