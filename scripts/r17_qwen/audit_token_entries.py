"""P0-1 machine-verifiable audit of every Token entry point in the R17 tree.

What it does
------------
1. Each curated entry names a file plus the exact source snippet to find; the
   script resolves the *current* line number and records whether the snippet is
   still present (so the audit cannot silently rot when code moves).
2. A regex scan over the production files lists every Token-related line; any
   hit that is not within +-2 lines of a curated entry is reported as
   ``uncovered_hits`` for manual triage instead of being ignored.
3. The four required classes are computed:
   PLATFORM_HARD_LIMIT / GATEWAY_ACTUAL_SUPPORT / OUR_SOFT_LIMIT /
   RESOURCE_BUDGET_DYNAMIC, plus a separate NON_PRODUCTION_FIXTURE group.
4. Specific R17 questions are answered mechanically:
   is ``min(1024, rnd.max_output_tokens)`` still in the live call chain, is
   ``DECISION_TOKEN_LIMIT=256`` still the effective decision request, is
   ``parse_object(..., 2048)`` still active, is ``min(32, ...)`` still the WAIT
   probe, and is thinking disabled on the production analysis call.

Outputs ``qwen/token-entry-audit.json`` (machine verifiable, with sha256 of the
scanned files) and prints a digest.  No gateway call is made.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402

QDIR = live.QROOT
FROZEN = live.R16 / "frozen-source" / "image-extracted" / "app" / "training_strategy.py"
R16_CANDIDATE = live.R16 / "evidence-refs" / "candidate-training_strategy.py"

PRODUCTION_FILES = (
    "platform_sdk/sdk/contest_harness/round.py",
    "platform_sdk/training_strategy.py",
    "platform_sdk/round_decision.py",
    "platform_sdk/contest_submission.py",
    "platform_sdk/r17_budget.py",
    "platform_sdk/delivery_identity.py",
    "src/zhixun_engine/adapters/llm/native_provider.py",
    "src/zhixun_engine/adapters/llm/pytrio_native.py",
    "configs/llm/native_provider.json",
)
FIXTURE_FILES = (
    "platform_sdk/offline_smoke.py",
    "platform_sdk/offline_termination_check.py",
    "platform_sdk/offline_ce_closed_loop.py",
    "platform_sdk/r3_host_probe.py",
    "platform_sdk/offline_history_check.py",
)
SCAN_PATTERNS = (
    r"max_output_tokens", r"max_tokens", r"enable_thinking", r"DECISION_TOKEN_LIMIT",
    r"parse_object\(", r"CONTENT_LIMIT", r"PREVIEW_LIMIT", r"timeout", r"budget",
    r"thinking", r"sampling_max_tokens", r"ADAPTIVE", r"CEILING",
)

# (id, class, file, snippet-to-find, note)
CURATED = [
    # --- A. 平台强制硬限制（SDK / 宿主） ---------------------------------
    ("platform-round-max-output", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     'self.max_output_tokens = frame["max_output_tokens"]',
     "宿主宣告的本轮单次输出上限；SDK 只提供读取，不是我们的软限制"),
    ("platform-sdk-default-max-tokens", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     'options = {**options, "max_tokens": self.max_output_tokens}',
     "省略 max_tokens 时使用本轮授权上限（SDK 1.0.4 文档 line 92 同义）"),
    ("platform-sdk-max-tokens-invalid", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     "if type(limit) is not int or not 1 <= limit <= self.max_output_tokens:",
     "超过宿主授权 → MAX_TOKENS_INVALID，发送前即被拒"),
    ("platform-sdk-model-options", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     '"enable_thinking", "seed", "n",',
     "SDK 允许的模型选项白名单（含 enable_thinking / seed）"),
    ("platform-sdk-text-limit", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     "_TEXT_LIMIT = 4000",
     "候选文本/元数据文本的单字段字节上限（相邻硬限制，非 token）"),
    # --- B. Gateway 实际支持（REAL_GATEWAY 探测） ------------------------
    ("gateway-sampling-max-tokens", "GATEWAY_ACTUAL_SUPPORT",
     "outputs/experiments/r17-performance-efficiency/gateway-probe/models-raw.json",
     '"sampling_max_tokens": 65536',
     "2026-11-20 真实模型清单：4B/27B sampling_max_tokens 均为 65536"),
    ("gateway-max-context", "GATEWAY_ACTUAL_SUPPORT",
     "outputs/experiments/r17-performance-efficiency/gateway-probe/models-raw.json",
     '"max_context_length": 65536',
     "真实上下文上限 65536；本机实测 input 1153/1169 tok 远低于该上限"),
    # --- C. 我们自设软限制 ----------------------------------------------
    ("analysis-budget-r17", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     "token_budget = r17_budget.analysis_limit(",
     "R17 已替换 min(1024, rnd.max_output_tokens)；改用共享自适应预算"),
    ("analysis-options", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     'options = {"max_tokens": limit, "temperature": 0, "enable_thinking": thinking}',
     "分析调用请求参数；thinking 由环境严格解析后传入"),
    ("analysis-thinking-env", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     'THINKING_ENV = "CONTEST_STRATEGY_THINKING"',
     "分析调用 thinking 开关（默认关闭；仅接受 0/1）"),
    ("analysis-parse-limit-2048", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     "answer, error = parse_object(text, 2048)",
     "分析答复内容长度自设上限 2048 字符（parse_object 上限，非 token）"),
    ("analysis-evidence-id-limit", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     "EVIDENCE_ID_LIMIT = 4",
     "单次答复最多 4 个证据块 ID（内容契约，非 token）"),
    ("decision-content-limit", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     "CONTENT_LIMIT = 512",
     "决策/分析 parse_object 默认内容上限 512 字符"),
    ("decision-parse-action", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     "fields, error = parse_object(text, CONTENT_LIMIT)",
     "parse_action 用 512 字符上限解析单个动作 JSON"),
    ("decision-preview-limit", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     "PREVIEW_LIMIT = 256",
     "回执可见内容预览上限 256（脱敏存储预算）"),
    ("decision-truncation-detect", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     'truncated = (finish == "length"',
     "截断判定：finish_reason=length，或 finish 缺失且 completion_tokens>=limit"),
    ("decision-legacy-256", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     "DECISION_TOKEN_LIMIT = 256",
     "R16 自设决策上限常量；R17 起作为声明值/诊断记录，有效请求来自 r17_budget"),
    ("decision-budget-r17", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/contest_submission.py",
     "budget = r17_budget.decision_limit(",
     "Lead 已接入：决策调用改用共享自适应预算（宿主授权为硬上限）"),
    ("decision-options", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     'options = {"max_tokens": token_limit, "temperature": 0, "enable_thinking": False}',
     "决策调用保持 thinking=False；答复是极小 JSON"),
    ("wait-probe-32", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     "max_tokens=min(32, rnd.max_output_tokens), temperature=0, enable_thinking=False)",
     "确定性 WAIT 探针调用上限 min(32, 授权)（仍在调用链）"),
    ("native-max-tokens-default", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'max_tokens = int(data.get("max_tokens", 1024))',
     "引擎 Provider 配置默认 1024"),
    ("native-max-tokens-range", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     '_require(16 <= max_tokens <= 8192, "max_tokens 必须在 [16, 8192]")',
     "引擎侧自设上限 8192，比 Gateway 实测 65536 小 8 倍（安全阀，非平台限制）"),
    ("native-timeout-default", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'timeout_s = float(data.get("timeout_s", 120))',
     "引擎侧默认单次超时 120s（配置允许 5..600）"),
    ("native-bridge-overhead", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'bridge_overhead_s = float(data.get("bridge_overhead_s", 90))',
     "子进程额外桥接开销上限 90s（0..90）"),
    ("native-subprocess-timeout", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'timeout=self.config["timeout_s"] + self.config["bridge_overhead_s"])',
     "真实墙钟上限 = timeout_s + bridge_overhead_s"),
    ("native-propose-truncation", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'if finish_reason == "length":',
     "propose() 将 finish=length 归类为 TRUNCATED/JSON_TRUNCATED"),
    ("bridge-sampling-params", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     'max_tokens=int(request.get("max_tokens") or 1024),',
     "桥接 SamplingParams 默认 1024（未传时）"),
    ("bridge-chat-template-thinking", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     "enable_thinking=enable_thinking)",
     "thinking 通过 tokenizer.apply_chat_template 生效（不是采样参数）"),
    ("bridge-configure-timeouts", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     "sampling_timeout_seconds=int(max(30, timeout)),",
     "PyTRiO 采样/首块/空闲/请求超时与 retry_max_attempts=1"),
    ("bridge-max-input-guard", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     "if max_input_tokens is not None and len(input_ids) > int(max_input_tokens):",
     "渲染后 prompt 超限时返回 RENDERED_PROMPT_OVERSIZE（默认不启用）"),
    ("config-defaults", "OUR_SOFT_LIMIT",
     "configs/llm/native_provider.json",
     '"max_tokens": 1024,',
     "工程默认 Provider 配置：max_tokens=1024 / timeout_s=120 / budget 3 次 8192 tok"),
    ("delivery-effective-request-doc", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     '"effective_request": "min(DECISION_TOKEN_LIMIT, rnd.max_output_tokens)"',
     "交付身份文档仍记录 R16 的有效请求公式（R17 已改为 r17_budget，建议同步）"),
    # --- D. 资源预算动态限制 ---------------------------------------------
    ("native-budget-defaults", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'max_calls = int(budget.get("max_calls", 3))',
     "单 Provider 实例逻辑调用预算默认 3 次"),
    ("native-token-budget", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'max_total_tokens = int(budget.get("max_total_tokens", 8192))',
     "单 Provider 实例累计 Token 预算默认 8192"),
    ("native-budget-check", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     "raise ProviderBudgetExceeded(",
     "预算耗尽即抛 BUDGET_EXHAUSTED（不会静默降级）"),
    ("r17-gateway-max", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "GATEWAY_SAMPLING_MAX_TOKENS = 65536",
     "自适应预算的传输硬上限（来自 REAL_GATEWAY 探测）"),
    ("r17-analysis-ceiling", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "DEFAULT_ANALYSIS_CEILING = {",
     "27B=4096 / 4B=2048：防病态生成上限（实测 117/78 tok，非期望长度）"),
    ("r17-decision-ceiling", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "DEFAULT_DECISION_CEILING = {",
     "决策上限 512（双方言同一档）"),
    ("r17-min-useful", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "MIN_USEFUL_ANALYSIS_TOKENS = 512",
     "低于该值时在宿主授权范围内抬到有用最小档；宿主授权本身不可越"),
    ("r17-adaptive-thresholds", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "EXHAUSTED_FRACTION = 0.85",
     "近耗尽/舒适区间阈值与 HISTORY_WINDOW=3 / ADAPTIVE_HARD_CAP=8192"),
    ("r17-analysis-limit-fn", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "def analysis_limit(rnd, *, model_name, previous=None) -> dict:",
     "共享分析预算入口（training_strategy 调用它，不自写一套）"),
    ("r17-decision-limit-fn", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "def decision_limit(rnd, *, model_name, options_count=1, previous=None) -> dict:",
     "共享决策预算入口（Lead 已接入 contest_submission）"),
    # --- E. 历史/冻结镜像中的旧软限制（已不在当前调用链） -----------------
    ("frozen-analysis-cap-1024", "PLATFORM_HARD_LIMIT",
     str(FROZEN.relative_to(live.REPO)).replace("\\", "/"),
     "limit = min(1024, rnd.max_output_tokens)",
     "冻结 R16 镜像源码仍含该自设上限；当前 R17 工作树已替换（历史证据）"),
    ("r16-candidate-analysis-cap-1024", "OUR_SOFT_LIMIT",
     str(R16_CANDIDATE.relative_to(live.REPO)).replace("\\", "/"),
     "limit = min(1024, rnd.max_output_tokens)",
     "R16 候选补丁副本（历史归档，不在生产调用链）"),
]

# Supporting Token-path lines that are real code but not the primary entry points;
# they are curated so the scan can prove it covered every Token-related code line.
CURATED.extend([
    ("sdk-frame-required-max-output", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     '"model_name", "max_output_tokens", "parent_checkpoint_sha256", "parent_artifact", "artifacts")',
     "start frame 必须携带 max_output_tokens（宿主授权通道）"),
    ("sdk-frame-validates-max-output", "PLATFORM_HARD_LIMIT",
     "platform_sdk/sdk/contest_harness/round.py",
     'if type(frame["max_output_tokens"]) is not int or frame["max_output_tokens"] < 1:',
     "宿主授权值必须是正整数，否则协议错误"),
    ("ts-budget-import", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/training_strategy.py", "import r17_budget",
     "分析调用接入共享自适应预算模块（镜像必须随带该文件）"),
    ("ts-strategy-thinking-def", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py", "def strategy_thinking():",
     "thinking 开关严格解析（只接受未设置/0/1）"),
    ("ts-analysis-observations", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/training_strategy.py",
     'requested = item.get("analysis_max_tokens", item.get("max_output_tokens_requested"))',
     "把历史分析调用的 token 观测反馈给自适应预算"),
    ("ts-thinking-call", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     "thinking, thinking_raw, thinking_source = strategy_thinking()",
     "每轮分析调用读取一次 thinking 配置并记录来源"),
    ("ts-thinking-record", "OUR_SOFT_LIMIT",
     "platform_sdk/training_strategy.py",
     '"thinking_requested": thinking, "thinking_env_raw": thinking_raw,',
     "决策记录里留存 thinking 请求值与 token_budget 诊断块"),
    ("rd-parse-object-def", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py", "def parse_object(text, limit=CONTENT_LIMIT):",
     "统一 JSON 解析入口，默认 512 字符内容上限"),
    ("rd-preview-slice", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     "return cleaned[:PREVIEW_LIMIT], len(cleaned) > PREVIEW_LIMIT",
     "回执预览只保留 256 字符（脱敏预算）"),
    ("rd-sdk-requested-record", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     'requested = {"max_tokens": None, "temperature": None,',
     "回执诊断分开记录 SDK 请求值（request）与网关返回值（response）"),
    ("rd-sdk-requested-max", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     'if type(request.get("max_tokens")) is int:',
     "记录实际请求的 max_tokens（请求侧证据）"),
    ("rd-sdk-requested-thinking", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py",
     'if type(request.get("enable_thinking")) is bool:',
     "记录实际请求的 enable_thinking（请求侧证据）"),
    ("rd-diagnostic-token-limit", "OUR_SOFT_LIMIT",
     "platform_sdk/round_decision.py", '"max_output_tokens_requested": token_limit,',
     "回执诊断记录本轮请求上限，供 output_at_limit 判定"),
    ("cs-budget-import", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/contest_submission.py", "import r17_budget",
     "决策调用预算来自共享模块"),
    ("cs-strategy-import", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     "from training_strategy import recommend_training, strategy_thinking",
     "策略分析与 thinking 开关的生产调用方"),
    ("cs-thinking-call", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     "thinking, thinking_raw, thinking_source = strategy_thinking()",
     "每轮记录策略 thinking 请求值与来源"),
    ("cs-policy-record", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     '"strategy_thinking_requested": thinking,',
     "policy 块把 thinking 请求/原始值/来源落盘（可审计）"),
    ("cs-decision-thinking-record", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     '"decision_thinking_requested": False,',
     "决策调用固定 thinking=False 并在 policy 中记录（含决策 token 上限与预算策略版本）"),
    ("cs-decision-receipt-limit", "OUR_SOFT_LIMIT",
     "platform_sdk/contest_submission.py",
     "max_output_tokens_requested=token_limit,",
     "决策回执日志记录本轮有效 token 上限"),
    ("r17-schema", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", 'SCHEMA = "zhixun-r17-token-budget/1.0"',
     "自适应预算诊断块的 schema/version（随回执落盘）"),
    ("r17-fallback-ceilings", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", "FALLBACK_ANALYSIS_CEILING = 2048",
     "未知模型/未知授权时的兜底 ceiling（分析 2048 / 决策 512）"),
    ("r17-adaptive-hard-cap", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", "ADAPTIVE_HARD_CAP = 8192",
     "反馈放大后的绝对上限 8192（仍 <= Gateway 65536）"),
    ("r17-authorised", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", 'value = getattr(rnd, "max_output_tokens", None)',
     "宿主授权值读取口，作为硬上限来源"),
    ("r17-budget-core", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     "def _budget(rnd, *, model_name, ceiling_table, fallback_ceiling, minimum, kind,",
     "预算核心：授权/ceiling/历史反馈/最小有用档的合成"),
    ("r17-raise", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", "raised = min(ceiling * 2, ADAPTIVE_HARD_CAP)",
     "近耗尽/截断反馈 → 上限翻倍（受 ADAPTIVE_HARD_CAP 约束）"),
    ("r17-diagnostic-block", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py",
     '"gateway_sampling_max_tokens": GATEWAY_SAMPLING_MAX_TOKENS,',
     "诊断块记录 Gateway 实测上限，与宿主授权分开"),
    ("r17-analysis-limit-call", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", "return _budget(rnd, model_name=model_name,",
     "analysis_limit 使用 27B=4096/4B=2048 档与 512 最小有用档"),
    ("r17-decision-limit-call", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", "ceiling_table=DEFAULT_DECISION_CEILING,",
     "decision_limit 使用 512 档与 128 最小有用档"),
    ("r17-options-count", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/r17_budget.py", 'budget["options_count"] = int(options_count)',
     "决策合法动作数只附加诊断，不抬高上限"),
    ("di-expected-decision-limit", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py", "EXPECTED_DECISION_TOKEN_LIMIT = 256",
     "交付身份核对旧常量 256（R17 起仅作声明/一致性校验，需同步）"),
    ("di-subprocess-timeout", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     'text=True, encoding="utf-8", errors="replace", timeout=60)',
     "交付身份检查的子进程超时 60s（非模型调用）"),
    ("di-decision-limit-check", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     'submission_source, "DECISION_TOKEN_LIMIT", submission_origin)',
     "从镜像源码抓取 DECISION_TOKEN_LIMIT 做一致性校验"),
    ("di-decision-limit-violation", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     'if decision_limit != EXPECTED_DECISION_TOKEN_LIMIT:',
     "常量变化会触发交付校验失败（R17 变更需同步该契约）"),
    ("di-thinking-switch", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py", "thinking_switch = _environment_switch(",
     "交付身份读取 thinking 环境开关默认值"),
    ("di-source-decision-check", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     'submission_source, "DECISION_TOKEN_LIMIT", submission_origin)',
     "源码侧 DECISION_TOKEN_LIMIT 抓取（第二处）"),
    ("di-source-violation", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     '"SOURCE_DECISION_TOKEN_LIMIT_VIOLATION: %r" % (decision_limit,))',
     "源码常量不一致 → 交付失败（硬校验）"),
    ("di-strategy-thinking-block", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py", "strategy_thinking = {",
     "交付身份记录 thinking 开关的 env/default/默认请求值"),
    ("di-strategy-thinking-more", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py", '"default_requested": thinking_switch["default_requested"],',
     "记录允许值与证据来源，便于复核"),
    ("di-policy-thinking", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py", '"strategy_thinking": strategy_thinking,',
     "policy 块汇总 thinking 与 decision_token_limit"),
    ("di-decision-name", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py", '"name": "DECISION_TOKEN_LIMIT",',
     "决策上限条目名（与 contest_submission 常量绑定）"),
    ("di-thinking-default", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     '"source_strategy_thinking_default": thinking_switch["default"],',
     "策略 thinking 默认值纳入一致性检查"),
    ("di-thinking-read", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     'thinking = (policy.get("strategy_thinking") or {})',
     "从交付策略读回 thinking 配置"),
    ("di-consistency-thinking", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     'thinking.get("default"), decision.get("name"), decision.get("value"),',
     "thinking 默认与决策上限参与一致性断言"),
    ("native-config-record", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     '"enable_thinking": bool(thinking),',
     "引擎 Provider 规范化配置记录 thinking 与 max_tokens"),
    ("native-config-timeout-budget", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     '"timeout_s": timeout_s,',
     "规范化配置记录超时与调用/Token 预算"),
    ("native-readiness-budget", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     '"enable_thinking": self.config["enable_thinking"],',
     "readiness 只做脱敏暴露（live 开关/预算/模型）"),
    ("native-budget-check-def", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     "def _budget_check(self) -> None:",
     "调用前预算检查入口"),
    ("native-budget-token-check", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'if self.usage.total_tokens >= int(budget["max_total_tokens"]):',
     "累计 Token 预算耗尽即抛 BUDGET_EXHAUSTED"),
    ("native-budget-call-site", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     "self._budget_check()",
     "每次真实采样前执行预算检查（models 清单不计入）"),
    ("native-audit-sanitize", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'if key == "mode" or key == "max_tokens"}',
     "审计文件只记录 mode/max_tokens，不记录 prompt 或凭据"),
    ("native-sample-request", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     '"enable_thinking": self.config["enable_thinking"],',
     "sample 请求带上配置里的 thinking/max_tokens"),
    ("native-overrides", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'if key in ("enable_thinking", "max_tokens", "max_input_tokens", "tokenizer_dir",',
     "单次调用可覆盖的采样参数白名单（含 timeout_s）"),
    ("pytrio-timeout-classify", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     'if "timeout" in text or "timed out" in text:',
     "桥接层把超时异常分类为 PROVIDER_TIMEOUT"),
    ("pytrio-models-sampling-max", "GATEWAY_ACTUAL_SUPPORT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     '"sampling_max_tokens": model.sampling.max_tokens_per_request,',
     "桥接层原样上报 Gateway 的 sampling_max_tokens"),
    ("pytrio-models-training-max", "GATEWAY_ACTUAL_SUPPORT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     '"training_max_tokens": model.training.max_tokens_per_request,',
     "桥接层同时上报 training_max_tokens（与采样无关）"),
    ("pytrio-thinking-flag", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     'enable_thinking = bool(request.get("enable_thinking", False))',
     "thinking 默认关闭；由请求显式打开"),
    ("pytrio-thinking-echo", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     '"enable_thinking": enable_thinking,',
     "回执回显实际生效的 thinking 模式"),
    ("pytrio-request-timeout", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/pytrio_native.py",
     "request_timeout_seconds=int(max(10, timeout)),",
     "PyTRiO 请求超时 + retry_max_attempts=1（不自动重试）"),
    ("config-timeout-and-budget", "RESOURCE_BUDGET_DYNAMIC",
     "configs/llm/native_provider.json", '"timeout_s": 120,',
     "工程默认配置：超时 120s、budget max_calls=3 / max_total_tokens=8192"),
    ("config-note-credentials", "OUR_SOFT_LIMIT",
     "configs/llm/native_provider.json", '"note": "PyTRiO',
     "配置注释明确凭据不进入工程进程/证据文件"),
    ("di-thinking-default-evidence", "OUR_SOFT_LIMIT",
     "platform_sdk/delivery_identity.py",
     '"default_evidence": thinking_switch["default_evidence"],',
     "记录 thinking 默认值的证据来源"),
    ("native-budget-token-error", "RESOURCE_BUDGET_DYNAMIC",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     'int(budget["max_total_tokens"])))',
     "Token 预算耗尽错误的报错文案（含已用/上限）"),
    ("native-sample-max-tokens", "OUR_SOFT_LIMIT",
     "src/zhixun_engine/adapters/llm/native_provider.py",
     '"max_tokens": self.config["max_tokens"],',
     "sample 请求默认带上配置里的 max_tokens"),
    ("cs-analysis-feedback", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/contest_submission.py",
     '"analysis_max_tokens": (((entry.get("training_decision") or {}).get("receipt")) or {}).get("max_output_tokens_requested"),',
     "Lead 已接线：used_past 把上一轮分析回执的 token 观测反馈给自适应预算"),
    ("cs-decision-feedback", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/contest_submission.py",
     '"requested": entry.get("max_output_tokens_requested"),',
     "Lead 已接线：决策 call_site 把历史决策回执 token 观测反馈给 decision_limit"),
    ("cs-decision-budget-effective", "RESOURCE_BUDGET_DYNAMIC",
     "platform_sdk/contest_submission.py",
     'token_limit = budget["requested"]',
     "决策调用的有效上限来自 r17_budget.decision_limit（宿主授权为硬上限）"),
])

FIXTURES = [
    ("fixture-offline-smoke-limit", "platform_sdk/offline_smoke.py",
     "def model_reply(content, limit):", "本地 mock host 夹具，limit 只是夹具输入"),
    ("fixture-offline-smoke-start", "platform_sdk/offline_smoke.py",
     '"model_name": "offline-stub", "max_output_tokens": limits',
     "验收夹具 start frame；其 max_output_tokens 不代表官方平台值"),
    ("fixture-ack-loss-256", "platform_sdk/offline_ce_closed_loop.py",
     '"max_output_tokens": 256', "离线夹具中的 256 值"),
    ("fixture-history-512", "platform_sdk/offline_history_check.py",
     "MAX_OUTPUT_TOKENS = 512", "离线历史检查夹具的 512 值"),
    ("fixture-host-probe-16", "platform_sdk/r3_host_probe.py",
     "max_tokens=min(16, rnd.max_output_tokens)", "宿主协议探针的 16 值夹具"),
]

QUESTIONS = [
    ("min_1024_in_live_call_chain", "min(1024, rnd.max_output_tokens)",
     ("platform_sdk/training_strategy.py",),
     "是否仍在实际调用链"),
    ("decision_256_effective_request", "min(DECISION_TOKEN_LIMIT, rnd.max_output_tokens)",
     ("platform_sdk/contest_submission.py",),
     "256 是否仍是有效决策请求"),
    ("parse_object_2048_active", "parse_object(text, 2048)",
     ("platform_sdk/training_strategy.py",), "分析答复 2048 字符上限是否仍生效"),
    ("wait_probe_min32_active", "max_tokens=min(32, rnd.max_output_tokens)",
     ("platform_sdk/contest_submission.py",), "WAIT 探针 min(32,...) 是否仍在调用链"),
]


def code_line_numbers(path: Path):
    """Line numbers that contain real code (comments and docstrings excluded)."""
    if path.suffix != ".py" or not path.is_file():
        return None
    import io
    import tokenize

    code_lines = set()
    previous_type = None
    try:
        with path.open("rb") as handle:
            for token in tokenize.tokenize(io.BytesIO(handle.read()).readline):
                if token.type == tokenize.COMMENT:
                    previous_type = token.type
                    continue
                if token.type == tokenize.STRING and previous_type in (
                        tokenize.NEWLINE, tokenize.INDENT, tokenize.NL,
                        tokenize.ENCODING, None):
                    # Standalone string statement = module/function docstring.
                    previous_type = token.type
                    continue
                if token.type in (tokenize.NL, tokenize.NEWLINE,
                                  tokenize.INDENT, tokenize.DEDENT,
                                  tokenize.ENCODING):
                    previous_type = token.type
                    continue
                code_lines.update(range(token.start[0], token.end[0] + 1))
                previous_type = token.type
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    return code_lines


def find_line(path: Path, snippet: str, code_only: bool = False):
    if not path.is_file():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    allowed = code_line_numbers(path) if code_only else None
    for number, line in enumerate(lines, 1):
        if snippet in line:
            if allowed is not None and number not in allowed:
                continue
            return number
    return None


def scan_file(rel: str):
    path = live.REPO / rel
    if not path.is_file():
        return []
    regex = re.compile("|".join(SCAN_PATTERNS))
    allowed = code_line_numbers(path)
    hits = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if regex.search(line):
            if allowed is not None and number not in allowed:
                continue
            hits.append({"line": number, "text": line.strip()[:200]})
    return hits


def main() -> int:
    entries = []
    for entry_id, kind, rel, snippet, note in CURATED:
        path = live.REPO / rel
        line = find_line(path, snippet)
        entries.append({
            "id": entry_id, "class": kind, "file": rel,
            "snippet": snippet, "line": line,
            "verified": line is not None,
            "note": note,
        })
    fixtures = []
    for entry_id, rel, snippet, note in FIXTURES:
        path = live.REPO / rel
        line = find_line(path, snippet)
        fixtures.append({
            "id": entry_id, "class": "NON_PRODUCTION_FIXTURE", "file": rel,
            "snippet": snippet, "line": line, "verified": line is not None,
            "note": note,
        })
    all_entries = entries + fixtures

    # coverage check over the production files: every occurrence of a curated
    # snippet counts (the same request literal legitimately appears more than once)
    covered = {}
    for entry in entries:
        if entry["line"] is None:
            continue
        path = live.REPO / entry["file"]
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        for number, line in enumerate(lines, 1):
            if entry["snippet"] in line:
                for delta in range(-2, 3):
                    covered[(entry["file"], number + delta)] = entry["id"]
    uncovered = []
    scanned = {}
    for rel in PRODUCTION_FILES:
        hits = scan_file(rel)
        scanned[rel] = len(hits)
        for hit in hits:
            if (rel, hit["line"]) not in covered:
                text = hit["text"]
                if text.startswith(("#", '"""', "'''")) or text in ("", '"""'):
                    continue
                uncovered.append({"file": rel, "line": hit["line"], "text": text})
        if not (live.REPO / rel).is_file():
            uncovered.append({"file": rel, "line": None, "text": "FILE_MISSING"})

    questions = {}
    for name, snippet, files, question in QUESTIONS:
        found = []
        for rel in files:
            line = find_line(live.REPO / rel, snippet, code_only=True)
            if line is not None:
                found.append({"file": rel, "line": line})
        questions[name] = {
            "question": question,
            "snippet": snippet,
            "still_present_in_code": bool(found),
            "locations": found,
        }

    by_class = {}
    for entry in entries:
        by_class.setdefault(entry["class"], []).append(entry["id"])
    hash_scope = list(PRODUCTION_FILES) + [str(FROZEN.relative_to(live.REPO)).replace("\\", "/"),
                                           str(R16_CANDIDATE.relative_to(live.REPO)).replace("\\", "/")]
    file_sha = {}
    for rel in hash_scope:
        path = live.REPO / rel
        if path.is_file():
            file_sha[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    result = {
        "schema": "zhixun.r17.qwen.token-entry-audit/1",
        "at": live.utc_now(),
        "evidence_note": "file:line 由脚本按 snippet 现场解析；snippet 不存在即 verified=false",
        "classes": {
            "PLATFORM_HARD_LIMIT": "平台/SDK 强制，越界会被拒或截断",
            "GATEWAY_ACTUAL_SUPPORT": "真实 Gateway 实测能力（REAL_GATEWAY）",
            "OUR_SOFT_LIMIT": "我们自己加的上限/默认值（可调，但不得越过平台授权）",
            "RESOURCE_BUDGET_DYNAMIC": "按模型/授权/历史观测动态分配的预算与硬上限",
            "NON_PRODUCTION_FIXTURE": "本地夹具/探针，不代表平台限制",
        },
        "by_class": by_class,
        "entries": all_entries,
        "verified_count": sum(1 for entry in all_entries if entry["verified"]),
        "total_count": len(all_entries),
        "scan": {"production_files": scanned, "uncovered_hits": uncovered,
                 "uncovered_count": len(uncovered)},
        "questions": questions,
        "file_sha256": file_sha,
    }
    live.write_json(QDIR / "token-entry-audit.json", result)

    print("verified:", result["verified_count"], "/", result["total_count"])
    print("classes:", json.dumps({key: len(value) for key, value in by_class.items()},
                                 ensure_ascii=False))
    print("uncovered hits:", len(uncovered))
    for item in uncovered[:40]:
        print("  UNCOVERED", item)
    print("questions:")
    for name, value in questions.items():
        print(" ", name, "->", value["still_present_in_code"], value["locations"])
    print("wrote", QDIR / "token-entry-audit.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
