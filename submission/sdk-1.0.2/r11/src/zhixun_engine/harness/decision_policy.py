"""决策层：有限菜单、结构化建议、许可/数据/预算/门控校验与平台回执契约。

设计要点（对应交接书 §三.4、§三.5 平台契约部分与 data_protocol F10）：
1. 模型只看到获准聚合证据（白名单字段）：任务、轮次、聚合指标与支持数、输入漂移摘要、
   冻结触发结果、预算、冷却、独立验证可用性、最多两条可比历史；原始标签、门控块标签、
   逐样本明细、锁定终测与旧域审计数据一律不得进入上下文（进入即被移除并留痕）。
2. 模型输出必须是严格 JSON；schema 校验（额外字段/类型/长度/枚举/大小）→ 语义校验
   （KEEP 不得夹带目标、UPDATE 只能选已登记预设、ROLLBACK 只能引用已验稳定制品）→
   权限/数据/预算/门控校验；任何失败不执行，记录原因码并回落规则 KEEP。
3. 训练建议与发布决定分开：策略只申请候选训练；实际训练与上线由 executor（门控）决定。
4. Provider 失败/超时/非法输出/预算耗尽 → 规则策略 KEEP（降级）；重置请求复用已有有效提案，
   不因进程重启重复调用（由上层持久化 decision 记录实现）。
5. 平台回执契约：MOCK_PLATFORM 只能用于本地模拟，PLATFORM 在 SDK 契约未确认前一律阻塞；
   二者均不得互相冒充。

证据类别：本模块自身不产生平台证据；调用方需显式传入 evidence_class。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.adapters.llm.mock_provider import (
    ProviderError,
    approx_tokens,
    sha256_text,
)
from zhixun_engine.harness.authority import canonical_json, utc_now

DECISION_RECORD_SCHEMA = "zxe-decision-record/2026-11-12-r1"
PLATFORM_RECEIPT_SCHEMA = "zxe-platform-receipt/2026-11-12-r1"
EVIDENCE_PACK_SCHEMA = "zxe-llm-evidence-pack/2026-11-12-r1"

# 团队内部原因码（不是官方 SDK 返回码）
CODE_OK = "OK"
CODE_BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
CODE_UNKNOWN_PRESET = "UNKNOWN_PRESET"
CODE_PRESET_DISABLED = "PRESET_DISABLED"
CODE_PRESET_TASK_MISMATCH = "PRESET_TASK_MISMATCH"
CODE_KEEP_WITH_TARGET = "KEEP_WITH_TARGET"
CODE_UPDATE_WITH_TARGET = "UPDATE_WITH_TARGET"
CODE_ROLLBACK_UNVERIFIED = "ROLLBACK_TARGET_UNVERIFIED"
CODE_ROLLBACK_WITH_PRESET = "ROLLBACK_WITH_PRESET"
CODE_INVALID_EVIDENCE = "INVALID_EVIDENCE"
CODE_NO_PERMISSION = "NO_PERMISSION"
CODE_NO_INDEPENDENT_VALIDATION = "NO_INDEPENDENT_VALIDATION"
CODE_NO_TRIGGER = "NO_TRIGGER"
CODE_COOLDOWN_ACTIVE = "COOLDOWN_ACTIVE"
CODE_NO_ROLLBACK_EVIDENCE = "NO_ROLLBACK_EVIDENCE"
CODE_PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
CODE_PROVIDER_DEGRADED = "PROVIDER_DEGRADED"
CODE_INVALID_PROVIDER_OUTPUT = "INVALID_PROVIDER_OUTPUT"
CODE_ILLEGAL_ACTION_REJECTED = "ILLEGAL_ACTION_REJECTED"
CODE_EXECUTION_FAILED = "EXECUTION_FAILED"
CODE_PROPOSAL_TOO_LARGE = "PROPOSAL_TOO_LARGE"
CODE_PROPOSAL_NOT_JSON = "PROPOSAL_NOT_JSON"
CODE_PROPOSAL_NOT_OBJECT = "PROPOSAL_NOT_OBJECT"
CODE_EVIDENCE_SCHEMA_INVALID = "EVIDENCE_SCHEMA_INVALID"
CODE_EVIDENCE_TOO_LARGE = "EVIDENCE_TOO_LARGE"
CODE_EVIDENCE_FORBIDDEN_FIELD = "EVIDENCE_FORBIDDEN_FIELD_REMOVED"

ALLOWED_EVIDENCE_CLASSES = ("SYNTHETIC_ONLY", "A_SIMULATED", "MOCK_PLATFORM",
                            "PLATFORM_LLM", "PLATFORM")

MAX_RAW_TEXT_IN_AUDIT = 2048


class DecisionError(RuntimeError):
    def __init__(self, code: str, message: str, detail: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("{}: {}".format(code, message))
        self.code = code
        self.message = message
        self.detail = detail or {}


class DecisionConfigError(DecisionError):
    def __init__(self, message: str, detail: Optional[Dict[str, Any]] = None) -> None:
        super().__init__("DECISION_CONFIG_INVALID", message, detail)


# ---------------------------------------------------------------------------
# JSON Schema（子集）校验器：不依赖 pydantic/jsonschema，目标环境零新增依赖
# ---------------------------------------------------------------------------

_PY_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "null": type(None),
}


def _type_matches(value: Any, type_name: str) -> bool:
    expected = _PY_TYPES.get(type_name)
    if expected is None:
        return False
    if type_name in ("number", "integer") and isinstance(value, bool):
        return False
    return isinstance(value, expected)


class JsonSchemaValidator:
    """受限 JSON Schema 校验（type/enum/const/数值边界/长度/pattern/数组/对象/required）。"""

    def __init__(self, schema: Mapping[str, Any]) -> None:
        if not isinstance(schema, Mapping):
            raise DecisionConfigError("schema 必须是 JSON 对象")
        self.schema = schema

    def validate(self, instance: Any) -> List[Dict[str, str]]:
        errors: List[Dict[str, str]] = []
        self._check(instance, self.schema, "$", errors)
        return errors

    # -- 内部 ------------------------------------------------------------
    def _add(self, errors: List[Dict[str, str]], code: str, path: str, message: str) -> None:
        errors.append({"code": code, "path": path, "message": message})

    def _check(self, node: Any, schema: Mapping[str, Any], path: str,
               errors: List[Dict[str, str]]) -> None:
        if not isinstance(schema, Mapping):
            return
        expected_type = schema.get("type")
        if expected_type is not None:
            type_list = expected_type if isinstance(expected_type, list) else [expected_type]
            if not any(_type_matches(node, name) for name in type_list):
                self._add(errors, "SCHEMA_TYPE", path,
                          "期望类型 {}，实际 {}".format(type_list, type(node).__name__))
                return
        if "const" in schema and node != schema["const"]:
            self._add(errors, "SCHEMA_CONST", path, "值必须等于 const")
        if "enum" in schema and node not in list(schema["enum"]):
            self._add(errors, "SCHEMA_ENUM", path,
                      "值不在枚举内: {}".format(sorted(map(str, schema["enum"]))[:8]))
        if isinstance(node, str):
            self._check_string(node, schema, path, errors)
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            self._check_number(node, schema, path, errors)
        if isinstance(node, list):
            self._check_array(node, schema, path, errors)
        if isinstance(node, dict):
            self._check_object(node, schema, path, errors)

    def _check_string(self, node: str, schema: Mapping[str, Any], path: str,
                      errors: List[Dict[str, str]]) -> None:
        max_length = schema.get("maxLength")
        if max_length is not None and len(node) > int(max_length):
            self._add(errors, "SCHEMA_MAX_LENGTH", path,
                      "长度 {} > {}".format(len(node), max_length))
        min_length = schema.get("minLength")
        if min_length is not None and len(node) < int(min_length):
            self._add(errors, "SCHEMA_MIN_LENGTH", path,
                      "长度 {} < {}".format(len(node), min_length))
        pattern = schema.get("pattern")
        if pattern:
            try:
                matched = re.search(str(pattern), node) is not None
            except re.error:
                matched = True
            if not matched:
                self._add(errors, "SCHEMA_PATTERN", path, "不匹配 pattern")

    def _check_number(self, node: Any, schema: Mapping[str, Any], path: str,
                      errors: List[Dict[str, str]]) -> None:
        if "minimum" in schema and float(node) < float(schema["minimum"]):
            self._add(errors, "SCHEMA_MINIMUM", path, "低于 minimum")
        if "maximum" in schema and float(node) > float(schema["maximum"]):
            self._add(errors, "SCHEMA_MAXIMUM", path, "高于 maximum")

    def _check_array(self, node: list, schema: Mapping[str, Any], path: str,
                     errors: List[Dict[str, str]]) -> None:
        max_items = schema.get("maxItems")
        if max_items is not None and len(node) > int(max_items):
            self._add(errors, "SCHEMA_MAX_ITEMS", path,
                      "元素数 {} > {}".format(len(node), max_items))
        min_items = schema.get("minItems")
        if min_items is not None and len(node) < int(min_items):
            self._add(errors, "SCHEMA_MIN_ITEMS", path,
                      "元素数 {} < {}".format(len(node), min_items))
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(node):
                self._check(item, items, "{}[{}]".format(path, index), errors)

    def _check_object(self, node: dict, schema: Mapping[str, Any], path: str,
                      errors: List[Dict[str, str]]) -> None:
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in node:
                self._add(errors, "SCHEMA_REQUIRED", "{}.{}".format(path, key),
                          "缺少必填字段 {}".format(key))
        additional = schema.get("additionalProperties", True)
        for key, value in node.items():
            child_path = "{}.{}".format(path, key)
            if key in properties:
                self._check(value, properties[key], child_path, errors)
            elif additional is False:
                self._add(errors, "SCHEMA_UNKNOWN_FIELD", child_path,
                          "不允许的额外字段 {}".format(key))
            elif isinstance(additional, Mapping):
                self._check(value, additional, child_path, errors)


# ---------------------------------------------------------------------------
# 配置加载与跨文件一致性校验
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DecisionBundle:
    repo_root: Path
    menu: Mapping[str, Any]
    schema: Mapping[str, Any]
    whitelist: Mapping[str, Any]
    budget: Mapping[str, Any]
    provider_contract: Mapping[str, Any]
    platform_contract: Mapping[str, Any]
    mock_profile: Mapping[str, Any]
    formal_profile: Mapping[str, Any]
    system_prompt: str
    raw_texts: Mapping[str, str] = field(default_factory=dict)


def _read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        raise DecisionConfigError("缺少配置文件: {}".format(path))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DecisionConfigError("读取配置失败 {}: {}".format(path, type(exc).__name__))
    if not isinstance(data, Mapping):
        raise DecisionConfigError("配置必须是 JSON 对象: {}".format(path))
    return data


def load_decision_bundle(repo_root: Optional[Path] = None) -> DecisionBundle:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    configs = root / "configs"
    llm = configs / "llm"
    platform = configs / "platform"
    files = {
        "menu": llm / "menu.json",
        "schema": llm / "output_schema.json",
        "whitelist": llm / "evidence_whitelist.json",
        "budget": llm / "budget.json",
        "provider_contract": llm / "provider.json",
        "platform_contract": platform / "sdk_contract.json",
        "mock_profile": platform / "local_mock.json",
        "formal_profile": platform / "formal_profile.json",
        "system_prompt": llm / "system_prompt.txt",
    }
    raw_texts: Dict[str, str] = {}
    payloads: Dict[str, Mapping[str, Any]] = {}
    for key in ("menu", "schema", "whitelist", "budget", "provider_contract",
                "platform_contract", "mock_profile", "formal_profile"):
        payloads[key] = _read_json(files[key])
        raw_texts[key] = files[key].read_text(encoding="utf-8")
    if not files["system_prompt"].is_file():
        raise DecisionConfigError("缺少系统 Prompt: {}".format(files["system_prompt"]))
    system_prompt = files["system_prompt"].read_text(encoding="utf-8").strip()
    if not system_prompt:
        raise DecisionConfigError("系统 Prompt 为空")
    raw_texts["system_prompt"] = system_prompt
    return DecisionBundle(repo_root=root, menu=payloads["menu"], schema=payloads["schema"],
                          whitelist=payloads["whitelist"], budget=payloads["budget"],
                          provider_contract=payloads["provider_contract"],
                          platform_contract=payloads["platform_contract"],
                          mock_profile=payloads["mock_profile"],
                          formal_profile=payloads["formal_profile"],
                          system_prompt=system_prompt, raw_texts=raw_texts)


_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9]{16,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{20,}"),
)


def scan_configs_for_credentials(bundle: DecisionBundle) -> List[Dict[str, Any]]:
    """扫描配置文本是否含疑似真实凭据：env 变量名不算凭据。"""
    findings: List[Dict[str, Any]] = []
    for key, text in bundle.raw_texts.items():
        for pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(text):
                findings.append({"config": key, "kind": "credential_pattern",
                                 "match_prefix": match.group(0)[:6] + "...",
                                 "note": "疑似真实凭据；必须改为运行时注入变量名"})
    return findings


def _collect_property_names(schema: Mapping[str, Any], path: str = "$") -> List[Tuple[str, str]]:
    names: List[Tuple[str, str]] = []
    if not isinstance(schema, Mapping):
        return names
    properties = schema.get("properties")
    if isinstance(properties, Mapping):
        for key, value in properties.items():
            names.append((str(key), "{}.{}".format(path, key)))
            names.extend(_collect_property_names(value, "{}.{}".format(path, key)))
    items = schema.get("items")
    if isinstance(items, Mapping):
        names.extend(_collect_property_names(items, path + "[]"))
    additional = schema.get("additionalProperties")
    if isinstance(additional, Mapping):
        names.extend(_collect_property_names(additional, path + ".*"))
    return names


def validate_decision_bundle(bundle: DecisionBundle) -> List[Dict[str, Any]]:
    """离线一致性校验：配置能被加载、互相引用一致、无凭据泄漏、平台契约阻塞。"""
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str,
            evidence: Optional[Mapping[str, Any]] = None) -> None:
        checks.append({"check_id": check_id, "ok": bool(ok), "detail": detail,
                       "evidence": dict(evidence or {})})

    menu = bundle.menu
    schema = bundle.schema
    whitelist = bundle.whitelist
    budget = bundle.budget
    provider = bundle.provider_contract
    platform_contract = bundle.platform_contract

    actions = list(menu.get("actions") or [])
    add("menu_actions", actions == ["KEEP", "UPDATE", "ROLLBACK"],
        "菜单动作必须恰为 KEEP/UPDATE/ROLLBACK", {"actions": actions})
    schema_action_enum = ((schema.get("properties") or {}).get("action") or {}).get("enum")
    add("schema_menu_action_consistency", schema_action_enum == actions,
        "输出 schema 的 action 枚举必须与菜单动作一致",
        {"schema_enum": schema_action_enum, "menu_actions": actions})

    presets = list(menu.get("presets") or [])
    preset_ids = [str(item.get("preset_id")) for item in presets if isinstance(item, Mapping)]
    preset_pattern = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
    preset_ok = bool(presets) and all(preset_pattern.match(pid) for pid in preset_ids) \
        and len(set(preset_ids)) == len(preset_ids)
    add("menu_preset_registry", preset_ok,
        "预设 ID 合法且唯一（白名单注册）",
        {"preset_ids": preset_ids})
    order = list(menu.get("preset_order") or [])
    add("menu_preset_order", set(order).issubset(set(preset_ids)) and len(order) == len(preset_ids),
        "预设顺序必须覆盖且只覆盖已登记预设", {"preset_order": order})
    tasks = {str(item.get("task")) for item in presets if isinstance(item, Mapping)}
    add("menu_preset_tasks", tasks.issubset({"gas", "bearing", "engine"}),
        "预设任务类型合法", {"tasks": sorted(tasks)})

    enabled_presets = [item for item in presets if isinstance(item, Mapping)
                       and bool(item.get("enabled"))]
    enabled_registrations = sorted({str(item.get("registration_status"))
                                    for item in enabled_presets})
    binding = menu.get("task_binding") or {}
    binding_requirements = binding.get("formal_run_requirements") or {}
    if enabled_registrations and set(enabled_registrations) <= {"task_registered"}:
        binding_ok = bool(binding_requirements.get("require_task_registered_preset")) and \
            binding_requirements.get("current_enabled_presets_are_formal_ready") is True
        binding_detail = "正式运行前已绑定任务预注册预设"
    else:
        binding_ok = (str(binding.get("status")) == "pending_cross_check"
                      and binding_requirements.get("current_enabled_presets_are_formal_ready")
                      is False
                      and bool(binding_requirements.get("require_task_registered_preset"))
                      and set(enabled_registrations) <= {"development_demo"})
        binding_detail = ("演示预设显式标记为 development_demo；正式运行前必须绑定任务预注册 "
                          "preset_id 并升版菜单（阻塞项已记录）")
    add("formal_preset_binding", binding_ok, binding_detail,
        {"enabled_presets": [item.get("preset_id") for item in enabled_presets],
         "registration_status": enabled_registrations,
         "task_binding_status": binding.get("status"),
         "expected_preset_id": binding.get("expected_preset_id")})

    # 任务预注册预设绑定：每次复算源配置文件哈希与 policy_id，防止“只写字符串不核对”。
    binding_problems: List[str] = []
    bound_records: List[Dict[str, Any]] = []
    for preset in enabled_presets:
        if str(preset.get("registration_status")) != "task_registered":
            continue
        task_binding = preset.get("task_binding") or {}
        source = str(task_binding.get("source_config", ""))
        expected_sha = str(task_binding.get("source_config_sha256", ""))
        expected_policy = str(task_binding.get("source_policy_id", ""))
        record = {"preset_id": preset.get("preset_id"), "source_config": source,
                  "expected_sha256": expected_sha,
                  "expected_policy_id": expected_policy}
        if not source or not expected_sha or not expected_policy:
            binding_problems.append(
                "{}: 缺少 source_config/sha256/policy_id 绑定字段".format(
                    preset.get("preset_id")))
            bound_records.append(record)
            continue
        path = bundle.repo_root / source
        if not path.is_file():
            binding_problems.append("{}: 源配置不存在 {}".format(
                preset.get("preset_id"), source))
            bound_records.append(record)
            continue
        actual_sha = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        record["actual_sha256"] = actual_sha
        if actual_sha != expected_sha:
            binding_problems.append("{}: 源配置 sha256 不匹配（期望 {} 实际 {}）".format(
                preset.get("preset_id"), expected_sha, actual_sha))
        try:
            source_config = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            binding_problems.append("{}: 源配置不是合法 JSON".format(preset.get("preset_id")))
            bound_records.append(record)
            continue
        policy_section = source_config.get("candidate_policy") or {}
        actual_policy = str(policy_section.get("policy_id", ""))
        record["actual_policy_id"] = actual_policy
        if actual_policy != expected_policy:
            binding_problems.append("{}: policy_id 不匹配（期望 {} 实际 {}）".format(
                preset.get("preset_id"), expected_policy, actual_policy))
        bound_records.append(record)
    add("task_preset_binding_hash", not binding_problems,
        "task_registered 预设在每次校验时复算源配置 sha256 与 policy_id",
        {"bindings": bound_records, "problems": binding_problems})

    limits = menu.get("limits") or {}
    schema_props = schema.get("properties") or {}
    schema_ok = (
        schema.get("additionalProperties") is False
        and set(schema.get("required") or []) == set(schema_props)
        and int(schema.get("x-max-bytes", -1)) == int(limits.get("max_proposal_bytes", -2))
        and int((schema_props.get("evidence_ids") or {}).get("maxItems", -1))
        == int(limits.get("max_evidence_ids_per_proposal", -2))
        and int((schema_props.get("reason") or {}).get("maxLength", -1))
        == int(limits.get("max_reason_chars", -2))
    )
    add("schema_limits_consistency", schema_ok,
        "schema 严格模式（无额外字段/全必填）且大小/长度限制与菜单一致",
        {"limits": limits})

    summary_schema = whitelist.get("summary_schema") or {}
    forbidden = set(whitelist.get("forbidden_field_names") or [])
    allowed_property_names = {name for name, _ in _collect_property_names(summary_schema)}
    forbidden_in_schema = sorted(
        name for name in allowed_property_names if name in forbidden)
    server_fields = set(whitelist.get("server_controlled_fields") or [])
    raw_fields = set(whitelist.get("raw_evidence_allowed_fields") or [])
    whitelist_ok = (
        summary_schema.get("additionalProperties") is False
        and bool(forbidden)
        and not forbidden_in_schema
        and not (server_fields & raw_fields)
        and int(whitelist.get("max_history_items", 99)) <= int(limits.get("max_history_items", 0))
    )
    add("evidence_whitelist_strict", whitelist_ok,
        "证据白名单严格、禁用字段不在 schema 中、服务端字段与原始字段不重叠",
        {"forbidden_in_schema": forbidden_in_schema,
         "server_controlled": sorted(server_fields),
         "raw_allowed": sorted(raw_fields)})

    routes = provider.get("routes") or {}
    pytrio = routes.get("PYTRIO") or {}
    env_names = list((pytrio.get("env") or {}).values())
    env_ok = (bool(env_names) and all(re.fullmatch(r"[A-Z][A-Z0-9_]+", str(name))
                                      for name in env_names))
    no_embedded_url = not any(
        re.search(r"https?://[^\s\"']+", text)
        for key, text in bundle.raw_texts.items()
        if key in ("provider_contract", "mock_profile", "formal_profile"))
    add("provider_runtime_injection", provider.get("default_route") == "MOCK_PROVIDER"
        and pytrio.get("mode") == "runtime_injection_only" and env_ok and no_embedded_url,
        "默认模拟 Provider；PyTRiO 仅运行时注入；配置中无 URL/凭据",
        {"default_route": provider.get("default_route"), "env_names": env_names,
         "no_embedded_url": no_embedded_url})

    credentials = scan_configs_for_credentials(bundle)
    add("config_no_credentials", not credentials,
        "配置中不存在疑似真实凭据", {"findings": credentials})

    budget_limits = budget.get("limits") or {}
    reserve = budget.get("reserve") or {}
    budget_ok = all(int(budget_limits.get(key, 0)) > 0 for key in (
        "max_provider_calls", "max_repair_calls", "max_candidates",
        "max_promotions", "max_rollbacks", "max_total_tokens"))
    budget_ok = budget_ok and int(reserve.get("provider_calls", 0)) < int(
        budget_limits.get("max_provider_calls", 0))
    add("budget_consistency", budget_ok, "预算上限为正且预留小于上限",
        {"limits": budget_limits, "reserve": reserve})

    formal_gate = platform_contract.get("formal_gate") or {}
    unconfirmed = list(platform_contract.get("unconfirmed_critical") or [])
    normalized = platform_contract.get("normalized_receipt") or {}
    platform_ok = (
        formal_gate.get("blocked") is True
        and bool(unconfirmed)
        and bool(normalized.get("required_fields"))
        and bool(normalized.get("platform_only_fields"))
        and (platform_contract.get("evidence_classes") or {}).get("PLATFORM", {}).get(
            "produced_this_round") is False
    )
    add("platform_formal_blocked", platform_ok,
        "正式平台绑定保持阻塞；未确认字段已登记；本轮不产生 PLATFORM 证据",
        {"blocked": formal_gate.get("blocked"),
         "unconfirmed_ids": [item.get("id") for item in unconfirmed]})

    return checks


# ---------------------------------------------------------------------------
# 证据白名单
# ---------------------------------------------------------------------------

class EvidenceWhitelist:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        self.schema = config.get("summary_schema") or {}
        self.validator = JsonSchemaValidator(self.schema)
        self.raw_fields = set(config.get("raw_evidence_allowed_fields") or [])
        self.server_fields = set(config.get("server_controlled_fields") or [])
        self.forbidden_names = set(config.get("forbidden_field_names") or [])
        self.forbidden_contains = [str(item).lower()
                                   for item in (config.get("forbidden_field_name_contains") or [])]
        self.max_bytes = int(config.get("max_summary_bytes", 16384))
        self.max_history = int(config.get("max_history_items", 2))
        self.round_floats = int(config.get("round_floats", 6))

    # -- 判定 ------------------------------------------------------------
    def is_forbidden(self, name: str) -> bool:
        lowered = str(name).lower()
        if lowered in self.forbidden_names:
            return True
        return any(part in lowered for part in self.forbidden_contains)

    def _scan_removals(self, node: Any, path: str,
                       report: Dict[str, List[str]]) -> Any:
        """移除任何层级的禁用字段/服务端字段/未知字段（只记录路径，不记录值）。"""
        if isinstance(node, Mapping):
            out: Dict[str, Any] = {}
            for key, value in node.items():
                child = "{}.{}".format(path, key) if path else str(key)
                if self.is_forbidden(str(key)):
                    report["removed_forbidden"].append(child)
                    continue
                if str(key) in self.server_fields and path:
                    report["ignored_server_field_in_raw"].append(child)
                    continue
                out[str(key)] = self._scan_removals(value, child, report)
            return out
        if isinstance(node, list):
            return [self._scan_removals(item, "{}[{}]".format(path, index), report)
                    for index, item in enumerate(node)]
        return node

    def _filter(self, node: Any, schema: Mapping[str, Any], path: str,
                report: Dict[str, List[str]]) -> Any:
        if not isinstance(schema, Mapping):
            return node
        expected = schema.get("type")
        if expected is not None:
            type_list = expected if isinstance(expected, list) else [expected]
            if not any(_type_matches(node, name) for name in type_list):
                report["type_dropped"].append(path)
                return None
        if isinstance(node, Mapping):
            properties = schema.get("properties") or {}
            additional = schema.get("additionalProperties", True)
            out: Dict[str, Any] = {}
            for key, value in node.items():
                child_path = "{}.{}".format(path, key)
                if self.is_forbidden(str(key)):
                    report["removed_forbidden"].append(child_path)
                    continue
                if key in properties:
                    filtered = self._filter(value, properties[key], child_path, report)
                elif additional is False:
                    report["removed_unknown"].append(child_path)
                    continue
                elif isinstance(additional, Mapping):
                    filtered = self._filter(value, additional, child_path, report)
                else:
                    filtered = value
                if filtered is not None or value is None:
                    out[str(key)] = filtered
            return out
        if isinstance(node, list):
            items = schema.get("items")
            if isinstance(items, Mapping):
                filtered_list = [self._filter(item, items, "{}[{}]".format(path, index), report)
                                 for index, item in enumerate(node)]
                return [item for item in filtered_list if item is not None]
            return list(node)
        return node

    def _round_floats(self, node: Any, digits: int) -> Any:
        if isinstance(node, bool):
            return node
        if isinstance(node, float):
            if math.isnan(node) or math.isinf(node):
                return None
            return round(node, digits)
        if isinstance(node, Mapping):
            return {key: self._round_floats(value, digits) for key, value in node.items()}
        if isinstance(node, list):
            return [self._round_floats(value, digits) for value in node]
        return node

    # -- 主入口 ----------------------------------------------------------
    def build(self, raw_evidence: Mapping[str, Any], *,
              server_fields: Mapping[str, Any],
              visible_evidence_ids: Sequence[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        report: Dict[str, Any] = {
            "removed_forbidden": [], "removed_unknown": [], "ignored_server_field_in_raw": [],
            "type_dropped": [], "server_field_override_attempts": [],
            "trimmed_history": 0, "trimmed_per_class": False,
        }
        raw = raw_evidence if isinstance(raw_evidence, Mapping) else {}
        report["raw_bytes"] = len(canonical_json(dict(raw)).encode("utf-8"))
        scan_report = {"removed_forbidden": [], "ignored_server_field_in_raw": []}
        scanned = self._scan_removals(raw, "", scan_report)
        report["removed_forbidden"].extend(scan_report["removed_forbidden"])
        # 只允许 raw_evidence_allowed_fields，其余视为未知字段
        filtered_raw: Dict[str, Any] = {}
        if isinstance(scanned, Mapping):
            for key, value in scanned.items():
                if key in self.server_fields:
                    report["server_field_override_attempts"].append(key)
                    continue
                if key not in self.raw_fields:
                    report["removed_unknown"].append(key)
                    continue
                schema = (self.schema.get("properties") or {}).get(key)
                filtered = self._filter(value, schema or {}, key, report)
                if filtered is not None or value is None:
                    filtered_raw[key] = filtered
        pack: Dict[str, Any] = {}
        pack.update(filtered_raw)
        for key, value in server_fields.items():
            pack[key] = value
        # 证据 ID 由服务端控制：模型只能引用本次可见集合
        limit = int(server_fields.get("_max_evidence_ids", 6))
        pack["evidence_ids"] = [str(item) for item in list(visible_evidence_ids)[:limit]]
        history = pack.get("history")
        if isinstance(history, list):
            if len(history) > self.max_history:
                report["trimmed_history"] = len(history) - self.max_history
                pack["history"] = history[-self.max_history:]
        # 删除内部传参键
        pack.pop("_max_evidence_ids", None)
        pack = self._round_floats(pack, self.round_floats)
        errors = self.validator.validate(pack)
        if errors:
            raise DecisionError(CODE_EVIDENCE_SCHEMA_INVALID,
                                "证据包不满足白名单 schema", {"errors": errors[:10],
                                                               "report": report})
        text = canonical_json(pack)
        if len(text.encode("utf-8")) > self.max_bytes:
            if pack.get("history"):
                report["trimmed_history"] = len(pack["history"])
                pack["history"] = []
                text = canonical_json(pack)
            metrics = pack.get("metrics")
            if len(text.encode("utf-8")) > self.max_bytes and isinstance(metrics, Mapping):
                report["trimmed_per_class"] = True
                metrics = dict(metrics)
                metrics.pop("per_class", None)
                pack["metrics"] = metrics
                text = canonical_json(pack)
            if len(text.encode("utf-8")) > self.max_bytes:
                raise DecisionError(CODE_EVIDENCE_TOO_LARGE, "证据包超出大小上限",
                                    {"bytes": len(text.encode("utf-8")),
                                     "max_bytes": self.max_bytes})
        report["pack_bytes"] = len(text.encode("utf-8"))
        report["pack_sha256"] = sha256_text(text)
        report["forbidden_fields_removed"] = len(report["removed_forbidden"]) > 0
        return pack, report


# ---------------------------------------------------------------------------
# 有限菜单
# ---------------------------------------------------------------------------

class MenuRegistry:
    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = config
        self.actions = list(config.get("actions") or [])
        self.limits = dict(config.get("limits") or {})
        self.cooldown = dict(config.get("cooldown") or {})
        self.rollback_policy = dict(config.get("rollback_policy") or {})
        self.presets: Dict[str, Dict[str, Any]] = {}
        for item in config.get("presets") or []:
            if not isinstance(item, Mapping):
                continue
            preset_id = str(item.get("preset_id"))
            self.presets[preset_id] = dict(item)
        self.preset_order = [str(item) for item in (config.get("preset_order") or [])]
        self.static_stable_artifacts = list(config.get("verified_stable_artifacts") or [])
        if not self.actions:
            raise DecisionConfigError("菜单动作不能为空")

    def preset(self, preset_id: Optional[str]) -> Optional[Dict[str, Any]]:
        if preset_id is None:
            return None
        return self.presets.get(str(preset_id))

    def enabled_presets(self, task: str) -> List[Dict[str, Any]]:
        ordered = [self.presets[pid] for pid in self.preset_order if pid in self.presets]
        ordered += [item for pid, item in self.presets.items() if pid not in self.preset_order]
        return [item for item in ordered
                if bool(item.get("enabled")) and str(item.get("task")) == str(task)]

    def preset_view(self, preset: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "preset_id": str(preset.get("preset_id")),
            "change_scope": str(preset.get("change_scope")),
            "max_steps": int(preset.get("max_steps", 0)),
            "requires_independent_validation": bool(
                preset.get("requires_independent_validation", True)),
        }

    def stable_ids(self, runtime_stable: Sequence[Mapping[str, Any]]) -> List[str]:
        ids = [str(item.get("artifact_id")) for item in self.static_stable_artifacts
               if isinstance(item, Mapping)]
        ids += [str(item.get("artifact_id")) for item in runtime_stable
                if isinstance(item, Mapping)]
        return [item for item in ids if item]


# ---------------------------------------------------------------------------
# 预算
# ---------------------------------------------------------------------------

class DecisionBudget:
    def __init__(self, config: Mapping[str, Any],
                 overrides: Optional[Mapping[str, Any]] = None) -> None:
        base = dict(config.get("limits") or {})
        base.update(dict(overrides or {}))
        self.limits = base
        self.provider_calls = 0
        self.repair_calls = 0
        self.candidates = 0
        self.promotions = 0
        self.rollbacks = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.unknown_usage_calls = 0
        self._reserved_tokens = 0

    # -- 查询 ------------------------------------------------------------
    def _remaining(self, key: str, used: int) -> int:
        return max(0, int(self.limits.get(key, 0)) - used)

    def provider_call_allowed(self) -> Tuple[bool, str]:
        if self.provider_calls >= int(self.limits.get("max_provider_calls", 0)):
            return False, "provider_call_budget_exhausted"
        return True, CODE_OK

    def repair_allowed(self) -> Tuple[bool, str]:
        if self.repair_calls >= int(self.limits.get("max_repair_calls", 0)):
            return False, "repair_budget_exhausted"
        return True, CODE_OK

    def token_budget_allows(self, estimated_tokens: int) -> Tuple[bool, str]:
        used = self.input_tokens + self.output_tokens + self._reserved_tokens
        if used + int(estimated_tokens) > int(self.limits.get("max_total_tokens", 0)):
            return False, "token_budget_exhausted"
        return True, CODE_OK

    def candidate_allowed(self) -> Tuple[bool, str]:
        if self.candidates >= int(self.limits.get("max_candidates", 0)):
            return False, "candidate_budget_exhausted"
        return True, CODE_OK

    def rollback_allowed(self) -> Tuple[bool, str]:
        if self.rollbacks >= int(self.limits.get("max_rollbacks", 0)):
            return False, "rollback_budget_exhausted"
        return True, CODE_OK

    def promotion_allowed(self) -> Tuple[bool, str]:
        if self.promotions >= int(self.limits.get("max_promotions", 0)):
            return False, "promotion_budget_exhausted"
        return True, CODE_OK

    def reserve_tokens(self, estimated: int) -> None:
        self._reserved_tokens += max(0, int(estimated))

    def record_provider_call(self, usage: Optional[Mapping[str, Any]],
                             estimated_input: int = 0,
                             estimated_output: int = 0) -> None:
        self.provider_calls += 1
        self._reserved_tokens = 0
        if isinstance(usage, Mapping) and usage.get("total_tokens") is not None:
            prompt = int(usage.get("prompt_tokens", estimated_input) or 0)
            completion = int(usage.get("completion_tokens", estimated_output) or 0)
            if usage.get("total_tokens") is not None and not prompt and not completion:
                total = int(usage.get("total_tokens") or 0)
                prompt, completion = total, 0
            self.input_tokens += prompt
            self.output_tokens += completion
            if not prompt and not completion:
                self.unknown_usage_calls += 1
                self.input_tokens += estimated_input
                self.output_tokens += estimated_output
        else:
            self.unknown_usage_calls += 1
            self.input_tokens += max(0, int(estimated_input))
            self.output_tokens += max(0, int(estimated_output))

    def record_repair_call(self) -> None:
        self.repair_calls += 1

    def consume_candidate(self) -> None:
        self.candidates += 1

    def consume_promotion(self) -> None:
        self.promotions += 1

    def consume_rollback(self) -> None:
        self.rollbacks += 1

    def snapshot(self) -> Dict[str, Any]:
        tokens_used = self.input_tokens + self.output_tokens
        return {
            "limits": dict(self.limits),
            "provider_calls_used": self.provider_calls,
            "provider_calls_remaining": self._remaining("max_provider_calls", self.provider_calls),
            "repair_calls_used": self.repair_calls,
            "repair_calls_remaining": self._remaining("max_repair_calls", self.repair_calls),
            "candidates_used": self.candidates,
            "candidates_remaining": self._remaining("max_candidates", self.candidates),
            "promotions_used": self.promotions,
            "promotions_remaining": self._remaining("max_promotions", self.promotions),
            "rollbacks_used": self.rollbacks,
            "rollbacks_remaining": self._remaining("max_rollbacks", self.rollbacks),
            "input_tokens_used": self.input_tokens,
            "output_tokens_used": self.output_tokens,
            "tokens_used": tokens_used,
            "tokens_remaining": max(0, int(self.limits.get("max_total_tokens", 0)) - tokens_used),
            "unknown_usage_calls": self.unknown_usage_calls,
            "cost_estimate": "UNKNOWN",
            "cost_note": "费率未确认（Q11）：只记录调用与 Token 用量，不猜费用。",
        }


# ---------------------------------------------------------------------------
# 建议结构/语义校验
# ---------------------------------------------------------------------------

def _reject_constant(value: str) -> None:
    raise ValueError("非法 JSON 常量: {}".format(value))


def parse_proposal(raw_text: str, schema_validator: JsonSchemaValidator,
                   max_bytes: int) -> Tuple[Optional[Dict[str, Any]],
                                            List[Dict[str, Any]]]:
    """返回 (proposal, errors)。错误均为团队内部原因码。"""
    errors: List[Dict[str, Any]] = []
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, [{"code": "SCHEMA_EMPTY", "path": "$", "message": "模型输出为空"}]
    size = len(raw_text.encode("utf-8"))
    if size > max_bytes:
        return None, [{"code": CODE_PROPOSAL_TOO_LARGE, "path": "$",
                       "message": "输出 {} 字节 > 上限 {}".format(size, max_bytes)}]
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_constant)
    except (TypeError, ValueError) as exc:
        return None, [{"code": CODE_PROPOSAL_NOT_JSON, "path": "$",
                       "message": "不是合法 JSON: {}".format(type(exc).__name__)}]
    if not isinstance(parsed, dict):
        return None, [{"code": CODE_PROPOSAL_NOT_OBJECT, "path": "$",
                       "message": "输出必须是 JSON 对象"}]
    schema_errors = schema_validator.validate(parsed)
    if schema_errors:
        return None, schema_errors
    return parsed, []


def validate_proposal_semantics(proposal: Mapping[str, Any],
                                menu: MenuRegistry) -> List[Dict[str, Any]]:
    errors: List[Dict[str, Any]] = []
    action = str(proposal.get("action"))
    preset_id = proposal.get("preset_id")
    target = proposal.get("target_artifact")
    reason = str(proposal.get("reason") or "").strip()
    if not reason:
        errors.append({"code": "EMPTY_REASON", "path": "$.reason",
                       "message": "reason 不能为空"})
    if action == "KEEP":
        if preset_id is not None or target is not None:
            errors.append({"code": CODE_KEEP_WITH_TARGET, "path": "$",
                           "message": "KEEP 不得夹带 preset_id 或 target_artifact"})
    elif action == "UPDATE":
        if preset_id is None:
            errors.append({"code": "MISSING_PRESET", "path": "$.preset_id",
                           "message": "UPDATE 必须提供 preset_id"})
        elif menu.preset(str(preset_id)) is None:
            errors.append({"code": CODE_UNKNOWN_PRESET, "path": "$.preset_id",
                           "message": "预设未在菜单登记"})
        elif not bool(menu.preset(str(preset_id)).get("enabled")):
            errors.append({"code": CODE_PRESET_DISABLED, "path": "$.preset_id",
                           "message": "预设未启用"})
        if target is not None:
            errors.append({"code": CODE_UPDATE_WITH_TARGET, "path": "$.target_artifact",
                           "message": "UPDATE 不得指定任意制品路径/哈希"})
    elif action == "ROLLBACK":
        if target is None:
            errors.append({"code": "MISSING_ROLLBACK_TARGET", "path": "$.target_artifact",
                           "message": "ROLLBACK 必须提供 target_artifact"})
        if preset_id is not None:
            errors.append({"code": CODE_ROLLBACK_WITH_PRESET, "path": "$.preset_id",
                           "message": "ROLLBACK 不得携带训练预设"})
    else:  # pragma: no cover - schema 已挡住
        errors.append({"code": CODE_ILLEGAL_ACTION_REJECTED, "path": "$.action",
                       "message": "动作不在允许集合"})
    return errors


# ---------------------------------------------------------------------------
# 权限 / 数据 / 预算 / 门控校验
# ---------------------------------------------------------------------------

class PermissionGuard:
    def __init__(self, menu: MenuRegistry,
                 rollback_policy: Optional[Mapping[str, Any]] = None) -> None:
        self.menu = menu
        self.rollback_policy = dict(rollback_policy or menu.rollback_policy)

    def check(self, proposal: Mapping[str, Any], pack: Mapping[str, Any],
              budget: DecisionBudget) -> Dict[str, Any]:
        checks: List[Dict[str, Any]] = []
        reasons: List[str] = []

        def add(check_id: str, ok: bool, code: str, detail: str) -> None:
            checks.append({"check_id": check_id, "ok": bool(ok), "code": CODE_OK if ok else code,
                           "detail": detail})
            if not ok:
                reasons.append(code)

        visible_ids = set(str(item) for item in (pack.get("evidence_ids") or []))
        claimed_ids = [str(item) for item in (proposal.get("evidence_ids") or [])]
        bad_ids = [item for item in claimed_ids if item not in visible_ids]
        add("evidence_ids_visible", not bad_ids, CODE_INVALID_EVIDENCE,
            "证据 ID 必须来自本次可见集合（越权/伪造 {} 个）".format(len(bad_ids)))

        action = str(proposal.get("action"))
        if action == "KEEP":
            return {"allowed": not reasons, "code": reasons[0] if reasons else CODE_OK,
                    "reasons": reasons, "checks": checks}
        if action == "UPDATE":
            preset = self.menu.preset(str(proposal.get("preset_id"))) or {}
            task = str(pack.get("task"))
            add("preset_task_match", str(preset.get("task")) == task,
                CODE_PRESET_TASK_MISMATCH,
                "预设任务必须与当前任务一致（preset={} task={}）".format(
                    preset.get("task"), task))
            trigger = pack.get("trigger") or {}
            add("trigger_raised", bool(trigger.get("triggered")), CODE_NO_TRIGGER,
                "冻结触发规则未命中，不得申请训练")
            gate = pack.get("gate") or {}
            add("independent_validation", bool(gate.get("independent_validation_available")),
                CODE_NO_INDEPENDENT_VALIDATION,
                "缺少独立验证可用性，不得申请训练")
            cooldown = pack.get("cooldown") or {}
            add("cooldown_clear", int(cooldown.get("remaining_events", 0)) <= 0,
                CODE_COOLDOWN_ACTIVE, "冷却期内不得重复申请训练")
            data_scope = pack.get("data_scope") or {}
            forbidden_accesses = [str(item) for item in
                                  (data_scope.get("forbidden_accesses") or [])]
            add("data_scope_clean", not forbidden_accesses, CODE_NO_PERMISSION,
                "数据范围存在越权访问记录，禁止训练")
            fit_events = list(data_scope.get("fit_eligible_events") or [])
            add("fit_data_available", bool(fit_events), CODE_NO_PERMISSION,
                "没有获准 FIT 事件，不得训练")
            allowed_presets = {str(item.get("preset_id")) for item in
                               (pack.get("allowed_presets") or []) if isinstance(item, Mapping)}
            add("preset_in_visible_menu", str(proposal.get("preset_id")) in allowed_presets,
                CODE_NO_PERMISSION, "预设不在本次可见白名单")
            budget_ok, _ = budget.candidate_allowed()
            add("candidate_budget", budget_ok, CODE_BUDGET_EXCEEDED,
                "候选训练预算不足")
        elif action == "ROLLBACK":
            policy = self.rollback_policy
            target = str(proposal.get("target_artifact"))
            stable_ids = {str(item.get("artifact_id")) for item in
                          (pack.get("verified_stable_artifacts") or [])
                          if isinstance(item, Mapping)}
            add("rollback_enabled", bool(policy.get("enabled", True)), CODE_NO_PERMISSION,
                "当前策略未启用回滚")
            add("rollback_target_verified", target in stable_ids,
                CODE_ROLLBACK_UNVERIFIED, "回滚目标必须属于已验证稳定制品")
            if bool(policy.get("requires_regression_evidence", True)):
                regression = pack.get("regression") or {}
                add("rollback_evidence", bool(regression.get("detected")),
                    CODE_NO_ROLLBACK_EVIDENCE, "缺少退化证据，不得回滚")
            budget_ok, _ = budget.rollback_allowed()
            add("rollback_budget", budget_ok, CODE_BUDGET_EXCEEDED, "回滚预算不足")
        return {"allowed": not reasons, "code": reasons[0] if reasons else CODE_OK,
                "reasons": reasons, "checks": checks}


# ---------------------------------------------------------------------------
# 规则策略（降级与规则基线）
# ---------------------------------------------------------------------------

class RulePolicy:
    """确定性规则策略：提供降级 KEEP 与规则版决策（E2 对照基线）。"""

    def __init__(self, menu: MenuRegistry) -> None:
        self.menu = menu

    def fallback(self, pack: Mapping[str, Any], reason_code: str,
                 detail: str = "") -> Dict[str, Any]:
        visible_ids = [str(item) for item in (pack.get("evidence_ids") or [])][:2]
        reason = "规则回退KEEP({})".format(reason_code)
        if detail:
            reason += "：" + str(detail)
        return {
            "action": "KEEP", "preset_id": None, "target_artifact": None,
            "evidence_ids": visible_ids, "reason": reason[:240],
            "source": "RULE_FALLBACK", "fallback_code": reason_code,
        }

    def rule_decision(self, pack: Mapping[str, Any], budget: DecisionBudget) -> Dict[str, Any]:
        """规则版策略（与 Qwen 共用同一菜单与预算）：触发命中且许可满足则选保守预设。"""
        trigger = pack.get("trigger") or {}
        gate = pack.get("gate") or {}
        cooldown = pack.get("cooldown") or {}
        data_scope = pack.get("data_scope") or {}
        presets = list(pack.get("allowed_presets") or [])
        can_update = (
            bool(trigger.get("triggered"))
            and bool(gate.get("independent_validation_available"))
            and int(cooldown.get("remaining_events", 0)) <= 0
            and not (data_scope.get("forbidden_accesses") or [])
            and bool(data_scope.get("fit_eligible_events") or [])
            and bool(presets)
        )
        if can_update and budget.candidate_allowed()[0]:
            visible_ids = [str(item) for item in (pack.get("evidence_ids") or [])][:2]
            return {
                "action": "UPDATE", "preset_id": str(presets[0].get("preset_id")),
                "target_artifact": None, "evidence_ids": visible_ids,
                "reason": "规则策略：触发命中且许可满足，选择保守预设",
                "source": "RULE_POLICY", "fallback_code": None,
            }
        return self.fallback(pack, "NO_TRIGGER",
                             "规则策略未满足更新条件，保持现役")


# ---------------------------------------------------------------------------
# 决策审计
# ---------------------------------------------------------------------------

class DecisionAuditLog:
    def __init__(self, path: Optional[Path], run_id: str,
                 evidence_class: str = "SYNTHETIC_ONLY") -> None:
        self.path = Path(path) if path is not None else None
        self.run_id = run_id
        self.evidence_class = evidence_class
        self.records: List[Dict[str, Any]] = []
        self._seq = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        self._seq += 1
        payload = dict(record)
        payload["audit_seq"] = self._seq
        payload["recorded_at"] = utc_now()
        payload["evidence_class"] = self.evidence_class
        payload["record_sha256"] = sha256_text(canonical_json(payload))
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        self.records.append(payload)
        return payload


# ---------------------------------------------------------------------------
# 决策策略
# ---------------------------------------------------------------------------

@dataclass
class ExecutionOutcome:
    executed: bool
    gate_decision: str = "NOT_REQUIRED"
    final_action: str = "KEEP"
    effective_at_round: Optional[int] = None
    candidate_artifact_id: Optional[str] = None
    delta_macro_f1: Optional[float] = None
    rollback_target: Optional[str] = None
    error: Optional[str] = None
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "executed": self.executed, "gate_decision": self.gate_decision,
            "final_action": self.final_action,
            "effective_at_round": self.effective_at_round,
            "candidate_artifact_id": self.candidate_artifact_id,
            "delta_macro_f1": self.delta_macro_f1,
            "rollback_target": self.rollback_target,
            "error": self.error, "note": self.note,
        }


class DecisionExecutor:
    """执行端口协议（由 Harness 实现；本模块不直接训练/发布）。

    train_and_gate(proposal, preset, round_index) -> Mapping：
      {"executed": bool, "gate_decision": "PASS"/"REJECT"/"DEFER",
       "candidate_artifact_id": "sha256:...", "delta_macro_f1": float,
       "effective_at_round": int, "note": ...}
    rollback(proposal, round_index) -> Mapping：
      {"executed": bool, "restored_artifact_id": "sha256:...", "note": ...}
    """

    def train_and_gate(self, proposal: Mapping[str, Any], preset: Mapping[str, Any],
                       round_index: int) -> Mapping[str, Any]:  # pragma: no cover - 接口
        raise NotImplementedError

    def rollback(self, proposal: Mapping[str, Any],
                 round_index: int) -> Mapping[str, Any]:  # pragma: no cover - 接口
        raise NotImplementedError


class DecisionPolicy:
    def __init__(self, bundle: DecisionBundle, provider: Any, *,
                 rule_policy: Optional[RulePolicy] = None,
                 audit_log: Optional[DecisionAuditLog] = None,
                 evidence_class: str = "SYNTHETIC_ONLY",
                 budget_overrides: Optional[Mapping[str, Any]] = None,
                 schema_validator: Optional[JsonSchemaValidator] = None,
                 permission_guard: Optional[PermissionGuard] = None) -> None:
        if evidence_class not in ALLOWED_EVIDENCE_CLASSES:
            raise DecisionConfigError("未知证据类别: {}".format(evidence_class))
        self.bundle = bundle
        self.provider = provider
        self.menu = MenuRegistry(bundle.menu)
        self.schema_validator = schema_validator or JsonSchemaValidator(bundle.schema)
        self.whitelist = EvidenceWhitelist(bundle.whitelist)
        self.budget = DecisionBudget(bundle.budget, budget_overrides)
        self.rule_policy = rule_policy or RulePolicy(self.menu)
        self.permission_guard = permission_guard or PermissionGuard(self.menu)
        self.audit = audit_log or DecisionAuditLog(None, run_id="adhoc",
                                                   evidence_class=evidence_class)
        self.evidence_class = evidence_class
        self.system_prompt = bundle.system_prompt
        self.records: List[Dict[str, Any]] = []
        self._seq = 0
        self.max_proposal_bytes = int(self.menu.limits.get("max_proposal_bytes", 8192))
        self.output_limit = min(int(self.menu.limits.get("max_output_tokens", 150)),
                                int(self.budget.limits.get("max_output_tokens_per_call", 150)))
        self.repair_attempts = int(
            ((bundle.provider_contract.get("routes") or {}).get("PYTRIO") or {}).get(
                "repair_attempts", 1))
        self._history: List[Dict[str, Any]] = []

    # -- 历史 ------------------------------------------------------------
    def history_entries(self) -> List[Dict[str, Any]]:
        return self._history[-int(self.whitelist.max_history):]

    def _remember(self, record: Mapping[str, Any]) -> None:
        execution = record.get("execution") or {}
        applied = record.get("applied_proposal") or {}
        history_entry = {
            "round_index": int(record.get("round_index", 0)),
            "action": applied.get("action") or record.get("final_action") or "KEEP",
            "preset_id": applied.get("preset_id"),
            "final_action": execution.get("final_action", "KEEP"),
            "gate_decision": execution.get("gate_decision", "NOT_REQUIRED"),
            "delta_macro_f1": execution.get("delta_macro_f1"),
            "reason_code": record.get("reason_code", CODE_OK),
        }
        self._history.append(history_entry)

    # -- 证据 ------------------------------------------------------------
    def build_evidence(self, raw_evidence: Mapping[str, Any], *,
                       task: str, round_index: int, event_id: str,
                       allowed_actions: Sequence[str],
                       allowed_presets: Sequence[Mapping[str, Any]],
                       visible_evidence_ids: Sequence[str],
                       gate: Mapping[str, Any],
                       data_scope: Mapping[str, Any],
                       champion: Optional[Mapping[str, Any]] = None,
                       verified_stable_artifacts: Optional[Sequence[Mapping[str, Any]]] = None,
                       history: Optional[Sequence[Mapping[str, Any]]] = None,
                       unit_kind: str = "batch",
                       policy_note: str = "") -> Tuple[Dict[str, Any], Dict[str, Any]]:
        stable: List[Dict[str, Any]] = []
        for item in self.menu.static_stable_artifacts:
            if isinstance(item, Mapping):
                stable.append(dict(item))
        for item in (verified_stable_artifacts or []):
            if isinstance(item, Mapping) and item not in stable:
                stable.append(dict(item))
        history_source = list(history) if history is not None else self.history_entries()
        server_fields: Dict[str, Any] = {
            "task": str(task),
            "unit_kind": str(unit_kind),
            "round_index": int(round_index),
            "event_id": str(event_id),
            "allowed_actions": [str(item) for item in allowed_actions],
            "allowed_presets": [self.menu.preset_view(item) for item in allowed_presets],
            "verified_stable_artifacts": [
                {"artifact_id": str(item.get("artifact_id")),
                 "reason": str(item.get("reason", ""))[:120]} for item in stable],
            "gate": dict(gate),
            "data_scope": dict(data_scope),
            "history": list(history_source)[-int(self.whitelist.max_history):],
            "evidence_class": self.evidence_class,
            "policy_note": str(policy_note)[:200],
            "_max_evidence_ids": int(self.menu.limits.get("max_evidence_ids_per_proposal", 6)),
        }
        if champion is not None:
            server_fields["champion"] = {
                "artifact_id": str(champion.get("artifact_id", "")),
                "macro_f1": champion.get("macro_f1"),
                "frozen_at": str(champion.get("frozen_at", ""))[:32],
            }
        budget_snapshot = self.budget.snapshot()
        server_fields["budget"] = {
            key: budget_snapshot[key] for key in (
                "provider_calls_remaining", "repair_calls_remaining",
                "candidates_remaining", "promotions_remaining",
                "rollbacks_remaining", "tokens_remaining")
            if key in budget_snapshot
        }
        return self.whitelist.build(raw_evidence, server_fields=server_fields,
                                    visible_evidence_ids=visible_evidence_ids)

    # -- 主决策 ----------------------------------------------------------
    def decide(self, raw_evidence: Mapping[str, Any], *,
               task: str, round_index: int, event_id: str,
               allowed_actions: Sequence[str], allowed_presets: Sequence[Mapping[str, Any]],
               visible_evidence_ids: Sequence[str], gate: Mapping[str, Any],
               data_scope: Mapping[str, Any], champion: Optional[Mapping[str, Any]] = None,
               verified_stable_artifacts: Optional[Sequence[Mapping[str, Any]]] = None,
               history: Optional[Sequence[Mapping[str, Any]]] = None,
               unit_kind: str = "batch", executor: Optional[DecisionExecutor] = None,
               policy_note: str = "") -> Dict[str, Any]:
        self._seq += 1
        decision_id = "dec-{}-{:04d}".format(self.audit.run_id, self._seq)
        pack, report = self.build_evidence(
            raw_evidence, task=task, round_index=round_index, event_id=event_id,
            allowed_actions=allowed_actions, allowed_presets=allowed_presets,
            visible_evidence_ids=visible_evidence_ids, gate=gate,
            data_scope=data_scope, champion=champion,
            verified_stable_artifacts=verified_stable_artifacts, history=history,
            unit_kind=unit_kind, policy_note=policy_note)
        user_json = canonical_json(pack)
        record: Dict[str, Any] = {
            "schema": DECISION_RECORD_SCHEMA,
            "decision_id": decision_id,
            "run_id": self.audit.run_id,
            "task": task, "round_index": int(round_index), "event_id": event_id,
            "evidence_class": self.evidence_class,
            "evidence": {"sha256": report.get("pack_sha256"), "bytes": report.get("pack_bytes"),
                         "ids": list(pack.get("evidence_ids") or []),
                         "sanitize_report": report},
            "provider_error": None,
            "model_proposal": None,
            "applied_proposal": None,
            "model_outputs": [],
            "validation": {}, "fallback": None, "execution": ExecutionOutcome(False).to_dict(),
            "reason_code": CODE_OK, "source": "MODEL", "at": utc_now(),
        }
        # 1) 调用预算
        allowed, detail = self.budget.provider_call_allowed()
        if not allowed:
            return self._fallback(record, pack, CODE_BUDGET_EXCEEDED, "PROVIDER_BUDGET",
                                  detail, executor)
        estimated = approx_tokens(self.system_prompt) + approx_tokens(user_json) + self.output_limit
        token_ok, token_detail = self.budget.token_budget_allows(estimated)
        if not token_ok:
            return self._fallback(record, pack, CODE_BUDGET_EXCEEDED, "TOKEN_BUDGET",
                                  token_detail, executor)
        self.budget.reserve_tokens(estimated)
        # 2) 第一次调用
        response = None
        provider_error: Optional[Dict[str, Any]] = None
        try:
            response = self.provider.propose(self.system_prompt, user_json,
                                             output_limit=self.output_limit)
        except ProviderError as exc:
            provider_error = exc.audit()
            record["provider_error"] = provider_error
            self.budget.record_provider_call(None, approx_tokens(self.system_prompt)
                                             + approx_tokens(user_json), self.output_limit)
        if response is not None:
            self.budget.record_provider_call(response.usage, estimated_input=approx_tokens(
                self.system_prompt) + approx_tokens(user_json),
                estimated_output=approx_tokens(response.text))
            record["model_outputs"].append({"attempt": 0,
                                            **self._raw_summary(response.text)})
            record["provider"] = response.audit()
        # 3) 结构校验 + 至多一次短修复
        proposal, errors = (None, [{"code": "PROVIDER_UNAVAILABLE", "path": "$",
                                    "message": "Provider 未返回可解析输出"}])
        if response is not None:
            proposal, errors = parse_proposal(response.text, self.schema_validator,
                                              self.max_proposal_bytes)
        if proposal is None and provider_error is None:
            repair_allowed, repair_detail = self.budget.repair_allowed()
            repair_attempt = 0
            while (proposal is None and provider_error is None
                   and repair_allowed and repair_attempt < max(0, self.repair_attempts)):
                repair_attempt += 1
                self.budget.record_repair_call()
                last_output = record["model_outputs"][-1]["text_clipped"] \
                    if record["model_outputs"] else ""
                repair_user = canonical_json({
                    "invalid_output": last_output,
                    "validation_errors": errors[:8],
                    "instruction": "只返回修正后的 JSON 对象，字段与约束不变；不要解释。",
                })
                try:
                    response = self.provider.propose(self.system_prompt, repair_user,
                                                     output_limit=self.output_limit)
                except ProviderError as exc:
                    provider_error = exc.audit()
                    record["provider_error"] = provider_error
                    self.budget.record_provider_call(None, approx_tokens(repair_user),
                                                     self.output_limit)
                    break
                self.budget.record_provider_call(response.usage,
                                                 estimated_input=approx_tokens(repair_user),
                                                 estimated_output=approx_tokens(response.text))
                record["repair"] = {"attempt": repair_attempt,
                                    "provider": response.audit()}
                record["model_outputs"].append({"attempt": repair_attempt,
                                                **self._raw_summary(response.text)})
                proposal, errors = parse_proposal(response.text, self.schema_validator,
                                                  self.max_proposal_bytes)
        record["validation"]["structure"] = {
            "ok": proposal is not None, "errors": errors[:10],
        }
        if proposal is None:
            if provider_error is not None:
                code = (CODE_PROVIDER_TIMEOUT if provider_error.get("code") == "PROVIDER_TIMEOUT"
                        else CODE_PROVIDER_DEGRADED)
                return self._fallback(record, pack, code, "PROVIDER_DEGRADED",
                                      provider_error.get("code", ""), executor)
            return self._fallback(record, pack, CODE_INVALID_PROVIDER_OUTPUT,
                                  "INVALID_OUTPUT", "结构校验失败", executor)
        record["model_proposal"] = proposal
        # 4) 语义校验
        semantic_errors = validate_proposal_semantics(proposal, self.menu)
        record["validation"]["semantics"] = {"ok": not semantic_errors,
                                             "errors": semantic_errors[:10]}
        if semantic_errors:
            return self._fallback(record, pack, CODE_ILLEGAL_ACTION_REJECTED,
                                  "SEMANTIC_REJECTED", semantic_errors[0]["code"], executor)
        # 5) 权限/数据/预算/门控
        permission = self.permission_guard.check(proposal, pack, self.budget)
        record["validation"]["permission"] = permission
        if not permission["allowed"]:
            return self._fallback(record, pack, permission["code"], "PERMISSION_REJECTED",
                                  permission["reasons"][0], executor)
        # 6) 执行（训练由 executor/门控决定，本模块不直接发布）
        execution = self._execute(proposal, round_index, executor)
        record["execution"] = execution.to_dict()
        record["applied_proposal"] = {
            key: proposal.get(key) for key in
            ("action", "preset_id", "target_artifact", "evidence_ids", "reason")}
        record["reason_code"] = CODE_OK
        record["final_action"] = execution.final_action
        if execution.gate_decision == "REJECT":
            record["reason_code"] = "CANDIDATE_GATE_REJECT"
        elif execution.gate_decision == "DEFER":
            record["reason_code"] = "CANDIDATE_GATE_DEFER"
        elif execution.error:
            record["reason_code"] = CODE_EXECUTION_FAILED
        self._remember(record)
        return self._finalize(record, pack)

    # -- 内部 ------------------------------------------------------------
    @staticmethod
    def _raw_summary(text: str) -> Dict[str, Any]:
        return {"sha256": sha256_text(text), "bytes": len(text.encode("utf-8")),
                "text_clipped": text[:MAX_RAW_TEXT_IN_AUDIT]}

    def _execute(self, proposal: Mapping[str, Any], round_index: int,
                 executor: Optional[DecisionExecutor]) -> ExecutionOutcome:
        action = str(proposal.get("action"))
        if action == "KEEP":
            return ExecutionOutcome(executed=False, final_action="KEEP",
                                    note="保持现役，无需执行")
        if executor is None:
            return ExecutionOutcome(
                executed=False, final_action="VALIDATED_NOT_EXECUTED",
                note="仅校验链路：没有 executor，未训练/未发布")
        if action == "UPDATE":
            preset = self.menu.preset(str(proposal.get("preset_id"))) or {}
            budget_ok, _ = self.budget.candidate_allowed()
            if not budget_ok:  # 理论上前置检查已拦截，这里是第二重防护
                return ExecutionOutcome(executed=False, final_action="KEEP",
                                        error=CODE_BUDGET_EXCEEDED)
            self.budget.consume_candidate()
            try:
                outcome = dict(executor.train_and_gate(proposal, preset, round_index))
            except Exception as exc:  # 执行失败不得影响现役
                return ExecutionOutcome(executed=False, final_action="KEEP",
                                        error="{}: {}".format(type(exc).__name__, exc))
            gate_decision = str(outcome.get("gate_decision", "DEFER"))
            final_action = "KEEP"
            if gate_decision == "PASS":
                promotion_ok, _ = self.budget.promotion_allowed()
                if promotion_ok:
                    self.budget.consume_promotion()
                    final_action = "UPDATE_STAGED"
                else:
                    gate_decision = "DEFER"
            return ExecutionOutcome(
                executed=True, gate_decision=gate_decision, final_action=final_action,
                effective_at_round=outcome.get("effective_at_round"),
                candidate_artifact_id=outcome.get("candidate_artifact_id"),
                delta_macro_f1=outcome.get("delta_macro_f1"),
                note=str(outcome.get("note", ""))[:200])
        if action == "ROLLBACK":
            target = str(proposal.get("target_artifact"))
            self.budget.consume_rollback()
            try:
                outcome = dict(executor.rollback(proposal, round_index))
            except Exception as exc:
                return ExecutionOutcome(executed=False, final_action="KEEP",
                                        error="{}: {}".format(type(exc).__name__, exc))
            executed = bool(outcome.get("executed"))
            return ExecutionOutcome(
                executed=executed, gate_decision="NOT_REQUIRED",
                final_action="ROLLBACK" if executed else "KEEP",
                effective_at_round=outcome.get("effective_at_round"),
                rollback_target=target, note=str(outcome.get("note", ""))[:200],
                error=None if executed else outcome.get("error"))
        return ExecutionOutcome(executed=False, final_action="KEEP",
                                error=CODE_ILLEGAL_ACTION_REJECTED)

    def _fallback(self, record: Dict[str, Any], pack: Mapping[str, Any],
                  code: str, fallback_kind: str, detail: str,
                  executor: Optional[DecisionExecutor]) -> Dict[str, Any]:
        decision = self.rule_policy.fallback(pack, code, detail)
        record["source"] = "RULE_BUDGET" if fallback_kind in ("PROVIDER_BUDGET",
                                                             "TOKEN_BUDGET") else "RULE_FALLBACK"
        record["fallback"] = {"kind": fallback_kind, "code": code, "detail": str(detail)[:240],
                              "decision": dict(decision)}
        record["applied_proposal"] = {key: decision[key] for key in
                                      ("action", "preset_id", "target_artifact",
                                       "evidence_ids", "reason")}
        record["execution"] = ExecutionOutcome(False, final_action="KEEP",
                                               note="规则回退 KEEP").to_dict()
        record["reason_code"] = code
        record["final_action"] = "KEEP"
        self._remember(record)
        return self._finalize(record, pack)

    def _finalize(self, record: Dict[str, Any], pack: Mapping[str, Any]) -> Dict[str, Any]:
        record["evidence_context"] = dict(pack)
        audit_record = {key: value for key, value in record.items()
                        if key != "evidence_context"}
        audit_record["evidence_context_sha256"] = sha256_text(canonical_json(pack))
        self.audit.append(audit_record)
        self.records.append(record)
        return record


# ---------------------------------------------------------------------------
# 平台回执契约（MOCK_PLATFORM / PLATFORM）
# ---------------------------------------------------------------------------

class PlatformReceiptValidator:
    """按内部规范化回执契约校验平台回执；模拟与正式严格分离。"""

    def __init__(self, contract: Mapping[str, Any], *,
                 mock_profile: Optional[Mapping[str, Any]] = None,
                 formal_profile: Optional[Mapping[str, Any]] = None) -> None:
        self.contract = contract
        self.mock_profile = dict(mock_profile or {})
        self.formal_profile = dict(formal_profile or {})
        self.normalized = dict(contract.get("normalized_receipt") or {})
        gate = contract.get("formal_gate") or {}
        self.formal_blocked = bool(gate.get("blocked", True))
        self.blocked_reason = str(gate.get("blocked_reason", ""))

    # -- 生成模拟回执 ----------------------------------------------------
    def make_mock_receipt(self, *, phase: str, batch_id: str, round_index: int,
                          payload: Mapping[str, Any], status: str = "ACCEPTED",
                          attempt: int = 1, idempotency_key: Optional[str] = None,
                          note: str = "") -> Dict[str, Any]:
        mock_profile_version = str(self.normalized.get(
            "mock_profile_version", "zxe-mock-platform/2026-11-12-r1"))
        phases = list(self.normalized.get("phase_enum") or [])
        statuses = list(self.normalized.get("status_enum") or [])
        if phase not in phases:
            raise DecisionError("MOCK_RECEIPT_PHASE_INVALID",
                                "模拟回执 phase 不在契约枚举内: {}".format(phase))
        if status not in statuses:
            raise DecisionError("MOCK_RECEIPT_STATUS_INVALID",
                                "模拟回执 status 不在契约枚举内: {}".format(status))
        payload_sha = sha256_text(canonical_json(dict(payload)))
        return {
            "receipt_id": "mock-receipt-{}-{}-{}-{}".format(
                phase.lower(), batch_id, int(round_index), int(attempt)),
            "evidence_class": "MOCK_PLATFORM",
            "source": "mock_platform",
            "phase": phase,
            "status": status,
            "batch_id": str(batch_id),
            "round_index": int(round_index),
            "payload_sha256": payload_sha,
            "idempotency_key": idempotency_key or "{}:{}:{}".format(
                batch_id, phase, int(attempt)),
            "issued_at": utc_now(),
            "attempt": int(attempt),
            "note": note[:240] or "本地模拟平台回执，不是正式 ACK",
            "mock_profile_version": mock_profile_version,
            "contract_version": str(self.contract.get("contract_version", "")),
        }

    # -- 校验 ------------------------------------------------------------
    def validate(self, receipt: Mapping[str, Any]) -> Dict[str, Any]:
        problems: List[Dict[str, str]] = []

        def add(code: str, message: str, path: str = "$") -> None:
            problems.append({"code": code, "message": message, "path": path})

        if not isinstance(receipt, Mapping):
            add("RECEIPT_NOT_OBJECT", "回执必须是 JSON 对象")
            return self._result(receipt, problems)
        evidence_class = str(receipt.get("evidence_class", ""))
        if evidence_class not in ("PLATFORM", "MOCK_PLATFORM"):
            add("EVIDENCE_CLASS_NOT_PLATFORM",
                "回执证据类别必须是 PLATFORM 或 MOCK_PLATFORM")
            return self._result(receipt, problems)
        required = list(self.normalized.get("required_fields") or [])
        missing = [field_name for field_name in required if field_name not in receipt]
        if missing:
            add("RECEIPT_MISSING_FIELDS", "缺少必填字段: {}".format(missing))
        phase_enum = list(self.normalized.get("phase_enum") or [])
        status_enum = list(self.normalized.get("status_enum") or [])
        if receipt.get("phase") not in phase_enum:
            add("RECEIPT_PHASE_INVALID", "phase 不在契约枚举内")
        if receipt.get("status") not in status_enum:
            add("RECEIPT_STATUS_INVALID", "status 不在契约枚举内")
        payload_sha = str(receipt.get("payload_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", payload_sha):
            add("RECEIPT_PAYLOAD_HASH_INVALID", "payload_sha256 必须是 64 位十六进制")
        if not str(receipt.get("idempotency_key", "")).strip():
            add("RECEIPT_IDEMPOTENCY_KEY_MISSING", "缺少幂等键")
        if evidence_class == "MOCK_PLATFORM":
            if str(receipt.get("source")) != "mock_platform":
                add("MOCK_SOURCE_INVALID", "模拟回执 source 必须为 mock_platform")
            if not receipt.get("mock_profile_version"):
                add("MOCK_PROFILE_VERSION_MISSING", "模拟回执必须登记 mock_profile_version")
            platform_only = list(self.normalized.get("platform_only_fields") or [])
            claimed = [field_name for field_name in platform_only if field_name in receipt]
            if claimed:
                add("MOCK_CLAIMS_PLATFORM_FIELDS",
                    "模拟回执不得包含正式平台字段: {}".format(claimed))
            expected_mock_version = self.mock_profile.get("profile_id")
            if expected_mock_version and receipt.get("mock_profile_version") != expected_mock_version:
                add("MOCK_PROFILE_VERSION_MISMATCH",
                    "模拟回执版本与 local_mock.json 不一致")
        else:  # PLATFORM
            if str(receipt.get("source")) != "official_platform":
                add("PLATFORM_SOURCE_INVALID", "正式回执 source 必须为 official_platform")
            if self.formal_blocked:
                add("PLATFORM_BINDING_BLOCKED_PENDING_SDK",
                    "正式 SDK 契约未确认，PLATFORM 证据一律阻塞: {}".format(
                        self.blocked_reason[:160]))
            platform_only = list(self.normalized.get("platform_only_fields") or [])
            platform_missing = [field_name for field_name in platform_only
                                if field_name not in receipt]
            if platform_missing:
                add("PLATFORM_RAW_FIELDS_MISSING",
                    "正式回执缺少 SDK 原始字段: {}".format(platform_missing))
            raw_sha = str(receipt.get("platform_raw_receipt_sha256", ""))
            if raw_sha and not re.fullmatch(r"[0-9a-f]{64}", raw_sha):
                add("PLATFORM_RAW_HASH_INVALID", "原始回执哈希格式不合法")
        return self._result(receipt, problems)

    def _result(self, receipt: Mapping[str, Any],
                problems: List[Dict[str, str]]) -> Dict[str, Any]:
        evidence_class = str(receipt.get("evidence_class", "")) if isinstance(receipt, Mapping) else ""
        ok = not problems
        return {
            "schema": PLATFORM_RECEIPT_SCHEMA,
            "ok": ok,
            "code": CODE_OK if ok else problems[0]["code"],
            "problems": problems,
            "evidence_class": evidence_class,
            "formal_evidence": bool(ok and evidence_class == "PLATFORM"),
            "mock_evidence": bool(ok and evidence_class == "MOCK_PLATFORM"),
            "contract_version": str(self.contract.get("contract_version", "")),
            "formal_binding_blocked": self.formal_blocked,
            "validated_at": utc_now(),
            "receipt_id": str(receipt.get("receipt_id", "")) if isinstance(receipt, Mapping) else "",
        }


def platform_contract_summary(contract: Mapping[str, Any]) -> Dict[str, Any]:
    confirmed = list(contract.get("confirmed_requirements") or [])
    unconfirmed = list(contract.get("unconfirmed_critical") or [])
    levels: Dict[str, int] = {}
    for item in confirmed:
        level = str(item.get("evidence_level"))
        levels[level] = levels.get(level, 0) + 1
    return {
        "contract_version": contract.get("contract_version"),
        "status": contract.get("status"),
        "confirmed_count": len(confirmed),
        "confirmed_by_level": levels,
        "unconfirmed_critical_count": len(unconfirmed),
        "unconfirmed_ids": [str(item.get("id")) for item in unconfirmed],
        "formal_evidence_produced_this_round": False,
        "evidence_classes": sorted((contract.get("evidence_classes") or {}).keys()),
    }
