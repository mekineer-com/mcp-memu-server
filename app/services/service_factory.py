from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from fastapi import HTTPException
from memu.app import MemoryService
from memu.app.settings import LLMConfig

from app.config import SoulIdError, validate_chat_profile
from app.services.souls import read_soul_name, soul_db_identity


_SERVICES: dict[str, MemoryService] = {}
_SERVICE_STORAGE_FP: dict[str, dict[str, Any]] = {}
_SERVICES_LOCK: threading.Lock = threading.Lock()
_STEP_MODEL_TO_MEMORIZE_PROFILE_FIELD: dict[str, str] = {
    "preprocess": "preprocess_llm_profile",
    "memory_extract": "memory_extract_llm_profile",
    "category_update": "category_update_llm_profile",
}
_STEP_MODEL_TO_RETRIEVE_PROFILE_FIELD: dict[str, str] = {
    "reflection": "sufficiency_check_llm_profile",
}
_VALID_STEP_MODEL_KEYS: set[str] = set(_STEP_MODEL_TO_MEMORIZE_PROFILE_FIELD) | set(_STEP_MODEL_TO_RETRIEVE_PROFILE_FIELD) | {
    "consolidation"
}
_SEMANTIC_DEDUPE_THRESHOLDS = {
    "text-embedding-3-large:3072": 0.89,
    "gemini-embedding-2:3072": 0.90,
}
_ENTITY_SIMILARITY_FLOORS = {
    "text-embedding-3-large:3072": 0.30,
    "gemini-embedding-2:3072": 0.62,
}


def _services_cached() -> int:
    return len(_SERVICES)


def _resolve_profile_if_configured(svc: Any, name: str | None) -> str | None:
    """Return *name* when the service exposes that profile, else None (default profile).

    A step profile named in llm.step_models but absent from llm_profiles is
    rejected at service build by _validated_step_models.
    """
    if not name:
        return None
    llm_profiles = getattr(svc, "llm_profiles", None)
    profiles = getattr(llm_profiles, "profiles", None)
    if not isinstance(profiles, Mapping):
        raise HTTPException(status_code=500, detail="service llm_profiles.profiles is unavailable")
    return name if name in profiles else None


def _close_service_when_unused(svc: MemoryService) -> None:
    db = getattr(svc, "database", None)
    close_fn = getattr(db, "close", None)
    if callable(close_fn):
        # Active and detached work, not cache membership, owns the lifetime.
        weakref.finalize(svc, close_fn).atexit = False


def _clear_cached_services() -> None:
    with _SERVICES_LOCK:
        _SERVICES.clear()
        _SERVICE_STORAGE_FP.clear()


def _service_storage_fingerprint(
    database_config: dict[str, Any] | None,
    *,
    sqlite_file_from_dsn: Any,
    logger: logging.Logger,
) -> dict[str, Any]:
    if not isinstance(database_config, dict):
        return {"provider": None}

    ms = database_config.get("metadata_store")
    if not isinstance(ms, dict):
        return {"provider": None}

    provider = str(ms.get("provider") or "sqlite").strip().lower()
    if provider != "sqlite":
        return {"provider": provider}

    dsn = str(ms.get("dsn") or "")
    f = sqlite_file_from_dsn(dsn)
    if f is None:
        return {"provider": "sqlite", "dsn": dsn, "path": None, "dev": None, "ino": None}

    p = f.expanduser().resolve()
    dev = None
    ino = None
    version = None
    try:
        identity = soul_db_identity(p)
        if identity is not None:
            _, dev, ino, version = identity
    except OSError:
        logger.debug("service storage fingerprint stat failed for %s", p, exc_info=True)

    return {"provider": "sqlite", "dsn": dsn, "path": str(p), "dev": dev, "ino": ino, "version": version}


def _derive_service_key(payload: dict[str, Any], *, extract_scope: Any) -> str:
    scope = extract_scope(payload) if isinstance(payload, dict) else {}
    user_id = str((scope or {}).get("user_id") or "").strip()
    soul_id = str((scope or {}).get("soul_id") or "").strip()
    parts = [p for p in (user_id, soul_id) if p]
    return "__".join(parts) if parts else "default"


def _retrieve_apimw_enabled_from_cfg(cfg: Mapping[str, Any] | None) -> bool:
    if not isinstance(cfg, Mapping):
        return True
    retrieve = cfg.get("retrieve")
    if not isinstance(retrieve, Mapping):
        return True
    return bool(retrieve.get("apimw_enabled", True))


def _cfg_int(cfg: Mapping[str, Any] | None, key: str, default: int, minimum: int = 0, section: str | None = None) -> int:
    if not isinstance(cfg, Mapping):
        return default
    source = cfg
    if section:
        source = cfg.get(section)
        if not isinstance(source, Mapping):
            return default
    try:
        return max(minimum, int(source.get(key, default)))
    except (TypeError, ValueError):
        return default


def _apimw_cadence_from_cfg(cfg: Mapping[str, Any] | None) -> int:
    return _cfg_int(cfg, "apimw_cadence", 5, minimum=1, section="retrieve")


def _apimw_memory_count_from_cfg(cfg: Mapping[str, Any] | None) -> int:
    return _cfg_int(cfg, "apimw_memory_count", 20, minimum=1, section="retrieve")


def _apimw_random_count_from_cfg(cfg: Mapping[str, Any] | None) -> int:
    return _cfg_int(cfg, "apimw_random_count", 5, minimum=0, section="retrieve")


def _consolidation_interval_days_from_cfg(cfg: Mapping[str, Any] | None) -> int:
    return _cfg_int(cfg, "consolidation_interval_days", 7, minimum=1)


def _semantic_dedupe_threshold(profile: str, configured: Any = "default") -> float:
    if configured is None or str(configured).strip().lower() == "default":
        try:
            return _SEMANTIC_DEDUPE_THRESHOLDS[profile]
        except KeyError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"No semantic dedupe threshold is calibrated for embedding profile {profile!r}",
            ) from exc
    if isinstance(configured, bool):
        raise RuntimeError("memorize.semantic_dedupe_similarity_threshold must be 'default' or a number")
    try:
        threshold = float(configured)
    except (TypeError, ValueError) as exc:
        raise RuntimeError("memorize.semantic_dedupe_similarity_threshold must be 'default' or a number") from exc
    if not 0.0 <= threshold <= 1.0:
        raise RuntimeError("memorize.semantic_dedupe_similarity_threshold must be between 0 and 1")
    return threshold


def _entity_similarity_floor(profile: str) -> float:
    try:
        return _ENTITY_SIMILARITY_FLOORS[profile]
    except KeyError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"No entity similarity floor is calibrated for embedding profile {profile!r}",
        ) from exc


def _semantic_dedupe_settings(profile: str, config: Mapping[str, Any]) -> tuple[bool, float | None]:
    if profile not in _SEMANTIC_DEDUPE_THRESHOLDS:
        _semantic_dedupe_threshold(profile)
    enabled = bool(config.get("semantic_dedupe_enabled", True))
    if not enabled:
        return False, None
    return True, _semantic_dedupe_threshold(
        profile,
        config.get("semantic_dedupe_similarity_threshold", "default"),
    )


def _merge_llm_profiles(
    default_profiles: Mapping[str, Any],
    client_profiles: Mapping[str, Any],
) -> dict[str, Any]:
    merged: dict[str, Any] = {
        key: dict(value) if isinstance(value, Mapping) else value
        for key, value in default_profiles.items()
    }
    for profile_name, client_profile in client_profiles.items():
        if not isinstance(profile_name, str) or not profile_name.strip():
            continue
        if client_profile is None:
            raise HTTPException(
                status_code=400,
                detail=f"llm_profiles.{profile_name} cannot be null",
            )
        if not isinstance(client_profile, Mapping):
            raise HTTPException(
                status_code=400,
                detail=f"llm_profiles.{profile_name} must be an object",
            )
        base = merged.get(profile_name)
        merged_profile: dict[str, Any]
        if isinstance(base, Mapping):
            merged_profile = dict(base)
        else:
            merged_profile = {}
        if (client_profile.get("chat_model", merged_profile.get("chat_model")) != merged_profile.get("chat_model")
                and "context_window_tokens" not in client_profile):
            merged_profile.pop("context_window_tokens", None)
        for field_name, field_value in client_profile.items():
            if field_value is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"llm_profiles.{profile_name}.{field_name} cannot be null",
                )
            merged_profile[field_name] = field_value
        if isinstance(base, Mapping) and "api_key" not in client_profile:
            original = LLMConfig(**base)
            effective = LLMConfig(**merged_profile)
            if original.api_key and (
                effective.base_url != original.base_url
                or effective.endpoint_overrides != original.endpoint_overrides
            ):
                raise HTTPException(
                    status_code=400,
                    detail=f"llm_profiles.{profile_name}.api_key is required when changing endpoints",
                )
        merged[profile_name] = merged_profile
    return merged


def _validated_step_models(
    step_models: Any,
    *,
    llm_profiles: Mapping[str, Any],
    logger: logging.Logger,
    setting: str = "step_models",
) -> dict[str, str]:
    if not isinstance(step_models, Mapping):
        return {}
    out: dict[str, str] = {}
    for raw_key, raw_value in step_models.items():
        key = str(raw_key or "").strip()
        if not key:
            continue
        if key not in _VALID_STEP_MODEL_KEYS:
            logger.warning("ignoring unrecognized llm.%s key: %s", setting, key)
            continue
        if setting == "step_context_window_tokens" and raw_value is not None and raw_value != "":
            if type(raw_value) is not int or raw_value <= 0:
                raise HTTPException(
                    status_code=500, detail=f"llm.{setting}.{key} must be a positive integer",
                )
        model_name = str(raw_value.get("chat_model") or "") if isinstance(raw_value, Mapping) else str(raw_value or "").strip()
        if not model_name:
            continue
        if key not in llm_profiles:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"llm.{setting}.{key} is configured but profile '{key}' is missing; "
                    f"check config {setting} keys"
                ),
            )
        out[key] = model_name
    return out


def _get_service_from_payload(
    payload: dict[str, Any],
    *,
    config: dict[str, Any],
    default_llm_profiles_from_server_config: Any,
    database_config_from_cfg: Any,
    blob_config_from_cfg: Any,
    normalize_sqlite_dsn: Any,
    sqlite_dsn_for_scope: Any,
    sqlite_file_from_dsn: Any,
    extract_scope: Any,
    payload_signature: Any,
    min_chunk_tokens: int,
    log_prompts: bool,
    prompt_log_before: Any,
    prompt_log_after: Any,
    prompt_log_on_error: Any,
    st_user_model: Any,
    logger: logging.Logger,
    operation: str | None = None,
) -> MemoryService:
    srmm = payload.get("srmm")
    if "srmm" in payload:
        payload = {key: value for key, value in payload.items() if key != "srmm"}
    if operation is not None:
        payload = deepcopy(payload)
        payload.pop("llm_profiles", None)
        payload.pop("claude_code", None)
        for key, fields in (("memorize_config", _STEP_MODEL_TO_MEMORIZE_PROFILE_FIELD.values()),
                            ("retrieve_config", _STEP_MODEL_TO_RETRIEVE_PROFILE_FIELD.values())):
            if isinstance(payload.get(key), dict):
                for field in fields:
                    payload[key].pop(field, None)
    claude_code = False if operation == "st_reply" else payload.get("claude_code", config.get("claude_code", False))
    if type(claude_code) is not bool:
        raise HTTPException(status_code=400, detail="claude_code must be a Boolean")
    service_key_raw = _derive_service_key(payload, extract_scope=extract_scope)

    client_profiles = payload.get("llm_profiles") if isinstance(payload.get("llm_profiles"), dict) else {}
    projection_config = {**config, "claude_code": claude_code}
    server_profiles = (default_llm_profiles_from_server_config(projection_config, operation=operation)
                       if operation is not None else default_llm_profiles_from_server_config(projection_config))
    if operation == "st_reply":
        if srmm != "config":
            if not isinstance(srmm, dict):
                raise HTTPException(status_code=400, detail="srmm is required for SillyTavern replies")
            try:
                validate_chat_profile(srmm, "SRMM")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            server_profiles["default"] = deepcopy(srmm)
        else:
            try:
                validate_chat_profile(server_profiles["default"], "SRMM config default")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
    if client_profiles:
        for step_name in _VALID_STEP_MODEL_KEYS:
            if step_name not in client_profiles:
                server_profiles.pop(step_name, None)
    llm_profiles = _merge_llm_profiles(
        server_profiles,
        client_profiles,
    )
    llm_profiles["embedding"] = dict(server_profiles["embedding"])
    step_models_cfg = (config.get("llm", {}) if isinstance(config.get("llm"), dict) else {}).get("step_models", {})
    step_capacities_cfg = (config.get("llm", {}) if isinstance(config.get("llm"), dict) else {}).get("step_context_window_tokens", {})
    if not isinstance(step_capacities_cfg, dict):
        step_capacities_cfg = {}
    if operation is not None:
        step_models_cfg = {key: value for key, value in step_models_cfg.items() if key in llm_profiles} if isinstance(step_models_cfg, dict) else {}
        step_capacities_cfg = {key: value for key, value in step_capacities_cfg.items() if key in llm_profiles}
    use_server_step_models = not client_profiles and not claude_code
    if use_server_step_models:
        _validated_step_models(
            step_models_cfg,
            llm_profiles=llm_profiles,
            logger=logger,
        )
        _validated_step_models(
            step_capacities_cfg, llm_profiles=llm_profiles, logger=logger,
            setting="step_context_window_tokens",
        )
    step_temps = (config.get("llm") or {}).get("step_temperatures")
    if isinstance(step_temps, dict):
        merged_default = llm_profiles.get("default", {})
        for step_name, temp in step_temps.items():
            if claude_code or (operation is not None and step_name not in llm_profiles):
                continue
            if temp is not None and temp != "":
                existing = llm_profiles.get(step_name, {**merged_default})
                existing["temperature"] = float(temp)
                llm_profiles[step_name] = existing
    payload["llm_profiles"] = llm_profiles
    scope_hint = extract_scope(payload)
    try:
        database_config = database_config_from_cfg(config, scope=scope_hint)
    except SoulIdError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    payload["database_config"] = database_config
    blob_config = blob_config_from_cfg(config)
    payload["blob_config"] = blob_config

    if isinstance(database_config, dict):
        ms = database_config.get("metadata_store")
        if isinstance(ms, dict) and str(ms.get("provider") or "sqlite").lower() == "sqlite":
            embedding_model = str((llm_profiles.get("embedding") or {}).get("embed_model") or "").strip()
            if not embedding_model:
                raise HTTPException(status_code=500, detail="embedding profile is unavailable")
            expected_profile = f"{embedding_model}:3072"
            supplied_profile = str(ms.get("embedding_profile") or expected_profile).strip()
            if supplied_profile != expected_profile:
                raise HTTPException(status_code=400, detail="database_config embedding profile mismatch")
            ms["embedding_profile"] = expected_profile
            scope_hint2 = extract_scope(payload)
            soul_id2 = str((scope_hint2 or {}).get("soul_id") or "").strip()
            if not soul_id2:
                raise HTTPException(status_code=400, detail="soul_id required for sqlite scope")
            base = normalize_sqlite_dsn(str(ms.get("dsn") or ""))
            scope_for_dsn = dict(scope_hint2 or {})
            scope_for_dsn["soul_id"] = soul_id2
            try:
                ms["dsn"] = sqlite_dsn_for_scope(config, base, scope_for_dsn)
            except SoulIdError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    blob_config = payload.get("blob_config") or {}
    memorize_config = payload.get("memorize_config") or {}

    if isinstance(memorize_config, dict):
        cats_cfg = (config.get("categories") or {}) if isinstance(config.get("categories"), dict) else {}
        memorize_config["dynamic_category_cluster_size"] = int(cats_cfg.get("dynamic_category_cluster_size", 10) or 10)
        memorize_config["category_summary_target_words"] = int(
            cats_cfg.get("category_summary_target_words", 300) or 300
        )
        memorize_config["min_chunk_tokens"] = min_chunk_tokens
        memorize_config["enforce_input_budget"] = True
        mem_cfg = config.get("memorize") if isinstance(config.get("memorize"), dict) else {}
        embedding_profile = str(
            ((database_config or {}).get("metadata_store") or {}).get("embedding_profile") or ""
        ).strip()
        dedupe_enabled, dedupe_threshold = _semantic_dedupe_settings(embedding_profile, mem_cfg)
        memorize_config["semantic_dedupe_enabled"] = dedupe_enabled
        if dedupe_threshold is not None:
            memorize_config["semantic_dedupe_similarity_threshold"] = dedupe_threshold
        else:
            memorize_config.pop("semantic_dedupe_similarity_threshold", None)
        for passthrough_key in (
            "enable_confidence_normalization",
            "background_extra_messages_tokens",
        ):
            if passthrough_key in mem_cfg and passthrough_key not in memorize_config:
                memorize_config[passthrough_key] = mem_cfg[passthrough_key]
        if use_server_step_models and isinstance(step_models_cfg, dict):
            for cfg_key, profile_field in _STEP_MODEL_TO_MEMORIZE_PROFILE_FIELD.items():
                if profile_field not in memorize_config and (
                    (cfg_key in llm_profiles if operation is not None else
                     str(step_models_cfg.get(cfg_key) or "").strip() or step_capacities_cfg.get(cfg_key) is not None)
                ):
                    memorize_config[profile_field] = cfg_key
    if operation is not None:
        payload["memorize_config"] = memorize_config
    retrieve_config = payload.get("retrieve_config")
    if not isinstance(retrieve_config, dict):
        retrieve_config = {}
        payload["retrieve_config"] = retrieve_config
    embedding_profile = str(
        ((database_config or {}).get("metadata_store") or {}).get("embedding_profile") or ""
    ).strip()
    graph_config = retrieve_config.get("graph")
    retrieve_config["graph"] = {
        **(graph_config if isinstance(graph_config, dict) else {}),
        "min_entity_similarity": _entity_similarity_floor(embedding_profile),
    }
    if use_server_step_models and isinstance(step_models_cfg, dict):
        for cfg_key, profile_field in _STEP_MODEL_TO_RETRIEVE_PROFILE_FIELD.items():
            if profile_field not in retrieve_config and (
                (cfg_key in llm_profiles if operation is not None else
                 str(step_models_cfg.get(cfg_key) or "").strip() or step_capacities_cfg.get(cfg_key) is not None)
            ):
                retrieve_config[profile_field] = cfg_key
    user_config = payload.get("user_config") or {}
    user_config = {
        **(user_config if isinstance(user_config, dict) else {}),
        "user_name": read_soul_name(sqlite_file_from_dsn(database_config["metadata_store"]["dsn"])),
    }

    sig = payload_signature({**payload, "claude_code": claude_code, "user_config": user_config})
    service_key = f"{service_key_raw}__{sig}"
    storage_fp = _service_storage_fingerprint(
        database_config if isinstance(database_config, dict) else None,
        sqlite_file_from_dsn=sqlite_file_from_dsn,
        logger=logger,
    )

    with _SERVICES_LOCK:
        svc = _SERVICES.get(service_key)
        if svc is not None:
            prev_fp = _SERVICE_STORAGE_FP.get(service_key)
            if prev_fp == storage_fp:
                return svc
            _SERVICES.pop(service_key, None)
            _SERVICE_STORAGE_FP.pop(service_key, None)

        user_config = {**(user_config if isinstance(user_config, dict) else {}), "model": st_user_model}

        svc = MemoryService(
            llm_profiles=llm_profiles,
            blob_config=blob_config,
            database_config=database_config,
            memorize_config=memorize_config,
            retrieve_config=retrieve_config,
            user_config=user_config,
            claude_code=claude_code,
            claude_code_model=str(config.get("claude_code_model", "claude-opus-4-7")),
            claude_code_context_window_tokens=config.get("claude_code_context_window_tokens"),
            claude_code_effort=str(config.get("claude_code_effort", "medium")),
            claude_code_permission_mode=str(config.get("claude_code_permission_mode", "")).strip() or None,
            claude_code_settings=str(config.get("claude_code_settings", "")).strip() or None,
            claude_code_workspace=str(config.get("claude_code_workspace", "")).strip() or None,
            claude_code_timeout_seconds=_cfg_int(config, "claude_code_timeout_seconds", 3600, minimum=1),
        )
        _close_service_when_unused(svc)
        svc._storage_fingerprint = storage_fp
        if log_prompts:
            svc.intercept_before_llm_call(prompt_log_before, name="prompt_logger")
            svc.intercept_after_llm_call(prompt_log_after, name="response_logger")
            svc.intercept_on_error_llm_call(prompt_log_on_error, name="error_logger")

        svc.require_dossier_cutover_ready(extract_scope(payload) or {})

        if len(_SERVICES) >= 50:
            oldest_key = next(iter(_SERVICES), None)
            if oldest_key is not None:
                _SERVICES.pop(oldest_key, None)
                _SERVICE_STORAGE_FP.pop(oldest_key, None)

        _SERVICES[service_key] = svc
        _SERVICE_STORAGE_FP[service_key] = storage_fp
        return svc
