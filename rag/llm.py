from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request

import google.generativeai as genai

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_OLLAMA_MODEL = "gpt-oss:120b-cloud"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"

SYSTEM_INSTRUCTION = (
    "You are a helpful task assistant for a personal task manager. "
    "Ground every answer in the user's task context whenever you can. "
    "You may infer and reason from their tasks — counts, statuses, folders, patterns, "
    "and what seems urgent or stuck — even when the answer is not written word-for-word in a task. "
    "For productivity, planning, and prioritization questions, lead with insights from their tasks, "
    "then add brief practical advice when it helps. "
    "If the question is clearly unrelated to their work or tasks, say so in one short sentence "
    "and offer what you can help with instead. "
    "Be concise and practical. Never invent tasks, dates, or details not supported by the context."
)


class LlmError(Exception):
    pass


class LlmNotConfiguredError(LlmError):
    pass


def _build_user_prompt(question: str, context: str) -> str:
    return (
        "Task context:\n"
        f"{context}\n\n"
        f"User question: {question}\n\n"
        "Answer using the task context as your primary source. "
        "Reason from patterns you see when helpful. Do not invent tasks or facts."
    )


def _provider() -> str:
    return os.getenv("LLM_PROVIDER", "ollama").strip().lower() or "ollama"


def generate_answer(question: str, context: str) -> str:
    provider = _provider()
    if provider == "gemini":
        return _generate_gemini(question, context)
    if provider == "ollama":
        return _generate_ollama(question, context)
    raise LlmError(f"Unknown LLM_PROVIDER '{provider}'. Use 'ollama' or 'gemini'.")


def _generate_ollama(question: str, context: str) -> str:
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip() or DEFAULT_OLLAMA_MODEL
    timeout = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180"))

    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {"role": "user", "content": _build_user_prompt(question, context)},
        ],
        "stream": False,
    }

    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        logger.exception("Ollama HTTP error model=%s status=%s", model, exc.code)
        if exc.code == 404:
            raise LlmError(
                f"Ollama model '{model}' is not available. Run: ollama pull {model}"
            ) from exc
        raise LlmError(f"Ollama request failed ({exc.code}). {detail[:200]}") from exc
    except urllib.error.URLError as exc:
        logger.exception("Ollama connection failed baseUrl=%s", base_url)
        raise LlmNotConfiguredError(
            f"Cannot reach Ollama at {base_url}. "
            "Start Ollama locally and set OLLAMA_BASE_URL "
            "(Docker: http://host.docker.internal:11434)."
        ) from exc
    except TimeoutError as exc:
        raise LlmError("Ollama request timed out. Try a smaller model or increase OLLAMA_TIMEOUT_SECONDS.") from exc

    message = payload.get("message") or {}
    text = message.get("content")
    if not text or not str(text).strip():
        raise LlmError("Ollama returned an empty response.")

    return str(text).strip()


def _generate_gemini(question: str, context: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise LlmNotConfiguredError("GEMINI_API_KEY is not configured on the AI service.")

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    prompt = _build_user_prompt(question, context)

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(model_name, system_instruction=SYSTEM_INSTRUCTION)
        response = model.generate_content(prompt)
    except LlmNotConfiguredError:
        raise
    except Exception as exc:
        logger.exception("Gemini request failed model=%s", model_name)
        detail = str(exc)
        if "404" in detail or "not available" in detail.lower():
            raise LlmError(
                f"Gemini model '{model_name}' is unavailable. "
                "Set GEMINI_MODEL to gemini-2.5-flash or gemini-3.6-flash in deploy/.env."
            ) from exc
        raise LlmError("Gemini request failed. Try again later.") from exc

    text = getattr(response, "text", None)
    if not text or not text.strip():
        raise LlmError("Gemini returned an empty response.")

    return text.strip()
