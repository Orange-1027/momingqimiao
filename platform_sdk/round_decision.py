"""Read a single model action and enforce the public-validation guards.

The Gateway receipt diagnostic separates what the SDK requested from what the
Gateway observed. Visible output is summarised by type, length, SHA-256 and at
most a 256 character preview; reasoning text is never stored, only its presence
and token count.
"""
import hashlib
import json
import math
import re
import sys

FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL)
ACTIONS = ("KEEP", "PROMOTE", "ROLLBACK")
METRICS = {"A": ("macro_f1", "accuracy"), "B": ("rmse", "mae"),
           "C": ("rmse", "mae", "nasa_score")}
# A carries two Macro-F1 definitions: the SDK observed-class mean and the
# fixed-six-class mean. Both are whitelisted and reported separately.
A_METRIC_FIELDS = ("macro_f1", "macro_f1_fixed6", "accuracy")
LOCAL_METRIC_FIELDS = {"A": A_METRIC_FIELDS, "B": ("rmse", "mae"),
                       "C": ("rmse", "mae", "nasa_score")}
FINISH_REASONS = ("stop", "length", "content_filter", "tool_calls", "function_call", "error")
METRIC_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,31}")
EPSILON = 1e-9
CONTENT_LIMIT = 512
PREVIEW_LIMIT = 256
FINISH_RAW_LIMIT = 64
IDENTITY_LIMIT = 80
FIELD_LIST_LIMIT = 16
FIELD_NAME_LIMIT = 40
# Reasoning is never written to a diagnostic: not its text and not its key name.
SENSITIVE_FIELDS = frozenset(("reasoning", "reasoning_content"))
RECEIPT_STATUSES = ("VALID_ACTION", "EMPTY_OUTPUT", "INVALID_CONTENT", "TRUNCATED",
                    "UNEXPECTED_FINISH", "TOOL_CALL", "STRUCTURE_INVALID")


def parse_object(text, limit=CONTENT_LIMIT):
    """Read one object and reject duplicate keys at any nesting level."""
    if text is None:
        return None, "missing_content"
    if not isinstance(text, str):
        return None, "content_not_text"
    text = text.strip()
    if not text:
        return None, "empty_content"
    if len(text) > limit:
        return None, "content_too_long"
    fence = FENCE.fullmatch(text)
    if fence:
        text = fence[1]
    try:
        fields = json.loads(text, object_pairs_hook=unique_object)
    except DuplicateKey:
        return None, "action_schema_mismatch"
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not isinstance(fields, dict):
        return None, "action_object_required"
    return fields, None


def parse_action(text):
    """Accept exactly one permitted action field."""
    fields, error = parse_object(text, CONTENT_LIMIT)
    if error:
        return None, error
    if not fields:
        return None, "action_missing"
    if set(fields) != {"action"}:
        return None, "action_schema_mismatch"
    if fields["action"] not in ACTIONS:
        return None, "action_not_allowed"
    return fields["action"], None


class DuplicateKey(ValueError):
    pass


def unique_object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise DuplicateKey()
    return fields


def _finite_number(value):
    """True for a finite real number; booleans and huge ints are rejected."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _bounded_text(value, limit):
    """Keep a bounded string field verbatim, or None when it is not text."""
    return value[:limit] if isinstance(value, str) else None


def _printable(text):
    return "".join(char if char.isprintable() else "\ufffd" for char in text)


def _visible_sha256(content):
    if not isinstance(content, str):
        return None
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _visible_preview(content):
    """Return a sanitised bounded preview of the visible content only."""
    if not isinstance(content, str):
        return None, False
    cleaned = _printable(content)
    return cleaned[:PREVIEW_LIMIT], len(cleaned) > PREVIEW_LIMIT


def _field_names(mapping):
    """Record sorted key names only, never their values or reasoning fields."""
    if not isinstance(mapping, dict):
        return []
    names = (key[:FIELD_NAME_LIMIT] for key in mapping
             if isinstance(key, str) and key not in SENSITIVE_FIELDS)
    return sorted(names)[:FIELD_LIST_LIMIT]


def _sdk_requested(request):
    """Return the values the SDK asked for, kept separate from the receipt."""
    requested = {"max_tokens": None, "temperature": None,
                 "enable_thinking": None, "response_format": None}
    if not isinstance(request, dict):
        return requested
    if type(request.get("max_tokens")) is int:
        requested["max_tokens"] = request["max_tokens"]
    if _finite_number(request.get("temperature")):
        requested["temperature"] = request["temperature"]
    if type(request.get("enable_thinking")) is bool:
        requested["enable_thinking"] = request["enable_thinking"]
    response_format = request.get("response_format")
    if isinstance(response_format, dict) and isinstance(response_format.get("type"), str):
        requested["response_format"] = {"type": response_format["type"][:32]}
    elif isinstance(response_format, str):
        requested["response_format"] = {"type": response_format[:32]}
    return requested


def _response_fields(response):
    identifier = response.get("id")
    return {"has_id": (type(identifier) in (str, int) and identifier != ""),
            "model": _bounded_text(response.get("model"), IDENTITY_LIMIT),
            "object": _bounded_text(response.get("object"), IDENTITY_LIMIT),
            "has_created": response.get("created") is not None}


def _receipt_parts(receipt):
    """Read the call id and raw response without trusting their shape."""
    if isinstance(receipt, dict):
        call_id, response = receipt.get("call_id"), receipt.get("response")
    else:
        call_id, response = getattr(receipt, "call_id", None), getattr(receipt, "response", None)
    return call_id, response if isinstance(response, dict) else {}


def receipt_diagnostic(receipt, token_limit, parser=parse_action, request=None):
    """Describe one Gateway receipt without inventing fields it did not return.

    Priority for ``parse_error`` is: structure (single choice dict) -> tool call
    -> truncation (length, or missing finish at the token limit) -> other
    unexpected finish -> content parsing. ``structure_error`` and
    ``content_parse_error`` expose those two channels separately. Empty visible
    content is EMPTY_OUTPUT, never a valid action.
    """
    call_id, response = _receipt_parts(receipt)
    choices = response.get("choices")
    single_choice = (isinstance(choices, list) and len(choices) == 1
                     and isinstance(choices[0], dict))
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    message = choice.get("message") if single_choice else None
    message = message if isinstance(message, dict) else {}
    content = message.get("content")
    raw_finish = choice.get("finish_reason")
    finish = raw_finish if raw_finish is None or raw_finish in FINISH_REASONS else "unknown"
    usage = response.get("usage")
    tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    tokens = tokens if type(tokens) is int and tokens >= 0 else None
    token_details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
    reasoning_tokens = token_details.get("reasoning_tokens") if isinstance(token_details, dict) else None
    reasoning_tokens = reasoning_tokens if type(reasoning_tokens) is int and reasoning_tokens >= 0 else None
    reasoning = message.get("reasoning_content")
    limit = token_limit if type(token_limit) is int and token_limit >= 0 else None
    tool_call = (single_choice
                 and (message.get("tool_calls") or message.get("function_call")))
    truncated = (finish == "length"
                 or (finish is None and tokens is not None and limit is not None
                     and tokens >= limit))

    structure_error = None
    if not single_choice:
        structure_error = "single_choice_required"
    elif tool_call:
        structure_error = "unexpected_tool_call"
    elif truncated:
        structure_error = "output_truncated"
    elif finish not in (None, "stop"):
        structure_error = "unexpected_finish_reason"

    if structure_error is None:
        action, content_error = parser(content)
    else:
        # No single visible choice was isolated, so the content channel is empty.
        action, content_error = None, None
    status_by_error = {"single_choice_required": "STRUCTURE_INVALID",
                       "unexpected_tool_call": "TOOL_CALL",
                       "output_truncated": "TRUNCATED",
                       "unexpected_finish_reason": "UNEXPECTED_FINISH"}
    if structure_error is not None:
        receipt_status = status_by_error[structure_error]
    elif isinstance(content, str) and content.strip():
        receipt_status = "VALID_ACTION" if content_error is None else "INVALID_CONTENT"
    elif content is None or (isinstance(content, str) and not content.strip()):
        receipt_status = "EMPTY_OUTPUT"
    else:
        # Non-text visible content is present but not parseable as an action.
        receipt_status = "INVALID_CONTENT"
    preview, preview_truncated = _visible_preview(content)
    return {
        "model_call_id": call_id,
        "max_output_tokens_requested": token_limit,
        "output_tokens": tokens,
        "finish_reason": finish,
        "finish_reason_raw": _bounded_text(raw_finish, FINISH_RAW_LIMIT),
        "output_at_limit": tokens >= limit if tokens is not None and limit is not None else None,
        "reasoning_present": bool(reasoning),
        "reasoning_tokens": reasoning_tokens,
        "inline_think": isinstance(content, str) and content.lstrip().startswith("<think>"),
        "visible_output_type": type(content).__name__,
        "visible_output_length": len(content) if isinstance(content, (str, list)) else None,
        "visible_output_sha256": _visible_sha256(content),
        "visible_output_preview": preview,
        "visible_output_preview_truncated": preview_truncated,
        "receipt_status": receipt_status,
        "parsed_action": None if structure_error is not None else action,
        "parse_error": structure_error if structure_error is not None else content_error,
        "content_parse_error": content_error,
        "structure_error": structure_error,
        "sdk_requested": _sdk_requested(request),
        "response_fields": _response_fields(response),
        "choice_fields": _field_names(choice),
        "message_fields": _field_names(message),
    }


def metric_definitions(dataset, metrics=None):
    """Name the metric definitions the official scorer may be using."""
    metrics = metrics if isinstance(metrics, dict) else {}
    if dataset == "A":
        fixed6 = "macro_f1_fixed6" in metrics
        return {"observed_class_macro_f1": "macro_f1",
                "fixed6_macro_f1": "macro_f1_fixed6",
                "primary": "macro_f1_fixed6" if fixed6 else "macro_f1",
                "observed_class_available_in_host": "macro_f1" in metrics,
                "fixed6_available_in_host": fixed6,
                "accuracy": "accuracy"}
    keys = METRICS[dataset]
    return {"primary": keys[0], "auxiliary": list(keys[1:]),
            "primary_available_in_host": keys[0] in metrics,
            "fixed6_available_in_host": False}


def metric_diagnostic(dataset, raw_metrics, valid_metrics, local_metrics=None, projection=None):
    """Describe host scoring fields without treating an unknown contract as known."""
    valid = valid_metrics if isinstance(valid_metrics, dict) else {}
    local = local_metrics if isinstance(local_metrics, dict) else {}
    fields = {}
    if isinstance(raw_metrics, dict):
        fields = {key: type(value).__name__ for key, value in raw_metrics.items()
                  if isinstance(key, str) and METRIC_KEY.fullmatch(key)}
    return {"host_metrics_type": type(raw_metrics).__name__,
            "host_metric_fields": dict(sorted(fields.items())[:24]),
            "missing_or_invalid_host_metrics": [key for key in METRICS[dataset] if key not in valid],
            "official_metric_keys": list(METRICS[dataset]),
            "local_metric_keys_present": [key for key in LOCAL_METRIC_FIELDS[dataset] if key in local],
            "metric_definitions": metric_definitions(dataset, valid),
            "projection": projection,
            # The host has not published a projection identity, so parity is unprovable.
            "host_projection_verifiable": False}


def summary_metrics(value):
    """Keep only well-formed A/B/C metrics; never coerce or invent a score."""
    if not isinstance(value, dict):
        return {}
    result = {}
    for key in ("macro_f1", "macro_f1_fixed6", "accuracy", "rmse", "mae", "nasa_score"):
        number = value.get(key)
        if not _finite_number(number) or number < 0:
            continue
        if key in ("macro_f1", "macro_f1_fixed6", "accuracy"):
            if number <= 1:
                result[key] = number
        else:
            result[key] = number
    return result


def _a_definition(before, after):
    """Return the Macro-F1 definition both sides can be compared on."""
    if (_finite_number(before.get("macro_f1_fixed6"))
            and _finite_number(after.get("macro_f1_fixed6"))):
        return "macro_f1_fixed6"
    return "macro_f1"


def a_metric_definition(host, local):
    """Name the local Macro-F1 definition that matches the host value, if any."""
    if not isinstance(host, dict) or not isinstance(local, dict):
        return None
    value = host.get("macro_f1")
    if not _finite_number(value):
        return None
    for definition in ("macro_f1", "macro_f1_fixed6"):
        candidate = local.get(definition)
        if _finite_number(candidate) and math.isclose(
                value, candidate, rel_tol=1e-6, abs_tol=5.1e-7):
            return definition
    return None


def _a_public_gate(before, after):
    definition = _a_definition(before, after)
    if not after[definition] > before[definition] + EPSILON:
        return False
    if (definition == "macro_f1_fixed6"
            and _finite_number(before.get("macro_f1"))
            and _finite_number(after.get("macro_f1"))
            and after["macro_f1"] < before["macro_f1"] - EPSILON):
        # The observed-class number is reported too: it may not drop either.
        return False
    return after["accuracy"] >= before["accuracy"] - EPSILON


def regression_mae_allowed(dataset, before, after, tradeoff=None):
    """Use the bounded C exception only when both other point metrics improve."""
    if after["mae"] <= before["mae"] + EPSILON:
        return True
    if dataset != "C" or not tradeoff:
        return False
    cap = tradeoff["max_mae_increase_cycles"]
    return (_finite_number(cap) and cap > 0
            and after["mae"] <= before["mae"] + cap + EPSILON
            and after["rmse"] < before["rmse"] - EPSILON
            and _finite_number(before.get("nasa_score"))
            and _finite_number(after.get("nasa_score"))
            and after["nasa_score"] < before["nasa_score"] - EPSILON)


def public_gate(dataset, before, after, *, mae_tradeoff=None):
    keys = METRICS[dataset]
    if not isinstance(before, dict) or not isinstance(after, dict):
        return False
    if not all(key in before and key in after for key in keys):
        return False
    if not all(_finite_number(before[key]) and _finite_number(after[key]) for key in keys):
        return False
    if dataset == "A":
        return _a_public_gate(before, after)
    return (after["rmse"] < before["rmse"] - EPSILON
            and regression_mae_allowed(dataset, before, after, mae_tradeoff)
            and (dataset != "C" or after["nasa_score"] <= before["nasa_score"] + EPSILON))


def candidate_guard(dataset, parent, local, host, *, mae_tradeoff=None):
    keys = METRICS[dataset]
    if not isinstance(host, dict) or not all(
            key in host and _finite_number(host[key]) for key in keys):
        return False, "host_metrics_missing"
    if (not isinstance(parent, dict) or not isinstance(local, dict)
            or any(key not in parent or key not in local for key in keys)):
        return False, "local_metrics_missing"
    if dataset == "A":
        if a_metric_definition(host, local) is None:
            return False, "host_local_metrics_disagree"
        if not (_finite_number(local.get("accuracy")) and math.isclose(
                host["accuracy"], local["accuracy"], rel_tol=1e-6, abs_tol=5.1e-7)):
            return False, "host_local_metrics_disagree"
    elif any(not _finite_number(local[key]) or not math.isclose(
            host[key], local[key], rel_tol=1e-6, abs_tol=5.1e-7) for key in keys):
        return False, "host_local_metrics_disagree"
    # Apply the same policy to both local and host results.
    if (not public_gate(dataset, parent, local, mae_tradeoff=mae_tradeoff)
            or not public_gate(dataset, parent, host, mae_tradeoff=mae_tradeoff)):
        return False, "public_guard_rejected"
    return True, None
