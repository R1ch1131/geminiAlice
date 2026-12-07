import logging
import os
import re
from collections import OrderedDict
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from google import genai

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alice-gemini")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TIMEOUT_SEC = float(os.getenv("GEMINI_TIMEOUT_SEC", "3.8"))
MAX_SESSIONS = 500
YANDEX_TEXT_LIMIT = 1024

SYSTEM_INSTRUCTION = os.getenv(
    "SYSTEM_INSTRUCTION",
    (
        "Ты — умный голосовой ассистент на умной колонке. "
        "Отвечай на русском языке естественно, дружелюбно и максимально кратко (2–4 предложения), "
        "чтобы ответ было удобно слушать вслух. "
        "Никогда не используй markdown, звёздочки, решётки, списки со значками, ссылки и блоки кода — "
        "пиши только чистый разговорный текст."
    ),
)

EXIT_COMMANDS = {
    "выход",
    "выйти",
    "хватит",
    "стоп",
    "пока",
    "до свидания",
    "заверши",
    "закрой",
    "закройся",
    "отбой",
}

app = FastAPI(title="Alice Gemini Skill")

# Lazy-initialized Gemini client so /health works even before env var is set
_client: Optional[genai.Client] = None

# In-memory mapping: yandex session_id -> last Gemini interaction_id
_sessions: "OrderedDict[str, str]" = OrderedDict()


def get_gemini_client() -> genai.Client:
    """Return a cached Gemini client using GEMINI_API_KEY."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def clean_for_tts(text: str, limit: int = YANDEX_TEXT_LIMIT) -> str:
    """Strip markdown formatting and truncate text cleanly to Yandex's 1024-char limit."""
    cleaned = re.sub(r"[*_`#>]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) <= limit:
        return cleaned

    cut = cleaned[: limit - 3]
    last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if last_dot > limit // 2:
        return cut[: last_dot + 1].strip()
    last_space = cut.rfind(" ")
    if last_space > 0:
        return cut[:last_space].strip() + "..."
    return cut + "..."


def yandex_response(
    text: str,
    version: str = "1.0",
    end_session: bool = False,
    interaction_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a valid Yandex Dialogs webhook response payload."""
    body: Dict[str, Any] = {
        "response": {
            "text": clean_for_tts(text),
            "end_session": end_session,
        },
        "version": version,
    }
    if interaction_id and not end_session:
        body["session_state"] = {"interaction_id": interaction_id}
    return body


def remember_interaction(session_id: str, interaction_id: str) -> None:
    """Store the latest interaction_id for a session with bounded memory."""
    if session_id in _sessions:
        _sessions.move_to_end(session_id)
    _sessions[session_id] = interaction_id
    while len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)


def ask_gemini(
    session_id: str,
    user_text: str,
    prev_interaction_id: Optional[str] = None,
) -> tuple[str, Optional[str]]:
    """Send user utterance to Gemini Interactions API, preserving session context."""
    client = get_gemini_client()
    prev_id = prev_interaction_id or _sessions.get(session_id)

    kwargs: Dict[str, Any] = {
        "model": GEMINI_MODEL,
        "input": user_text,
        "system_instruction": SYSTEM_INSTRUCTION,
        "generation_config": {
            "max_output_tokens": 300,
            "temperature": 0.7,
        },
        "timeout": GEMINI_TIMEOUT_SEC,
    }
    if prev_id:
        kwargs["previous_interaction_id"] = prev_id

    interaction = client.interactions.create(**kwargs)
    new_id = getattr(interaction, "id", None)
    if new_id:
        remember_interaction(session_id, new_id)

    reply = interaction.output_text
    if not reply:
        return "Не получилось сформулировать ответ. Попробуй перефразировать вопрос.", new_id
    return reply, new_id


@app.get("/")
@app.get("/health")
def health_check() -> Dict[str, str]:
    """Lightweight endpoint for Render health checks and external keep-alive pings."""
    return {"status": "ok"}


@app.post("/alice")
def alice_webhook(payload: Dict[str, Any], request: Request) -> Dict[str, Any]:
    """Handle incoming webhook requests from Yandex Dialogs (Alice)."""
    version = payload.get("version", "1.0")
    req = payload.get("request", {})
    session = payload.get("session", {})

    session_id = session.get("session_id", "default")
    is_new_session = bool(session.get("new", False))
    session_state = payload.get("state", {}).get("session", {})
    prev_interaction_id = session_state.get("interaction_id")

    utterance = (req.get("original_utterance") or "").strip()
    command = (req.get("command") or "").strip()
    user_text = command or utterance
    normalized = user_text.lower().strip(".,!? ")

    # Yandex Dialogs internal health check sends "ping"
    if normalized == "ping":
        return yandex_response("pong", version=version, end_session=True)

    # Exit commands close the skill session
    if normalized in EXIT_COMMANDS:
        _sessions.pop(session_id, None)
        return yandex_response("Пока! Если понадоблюсь, просто позови.", version=version, end_session=True)

    # Greeting when user opens the skill without an immediate question
    if is_new_session and not user_text:
        _sessions.pop(session_id, None)
        return yandex_response("Привет! Я на связи. О чём поговорим?", version=version)

    if not user_text:
        return yandex_response(
            "Я тебя не расслышал. Повтори, пожалуйста.",
            version=version,
            interaction_id=prev_interaction_id,
        )

    try:
        answer, new_interaction_id = ask_gemini(session_id, user_text, prev_interaction_id)
        return yandex_response(answer, version=version, interaction_id=new_interaction_id)
    except Exception as exc:
        logger.exception("Gemini request failed: %s", exc)
        return yandex_response(
            "Извини, я немного задумался или не успел ответить. Попробуй спросить ещё раз.",
            version=version,
            interaction_id=prev_interaction_id,
        )
