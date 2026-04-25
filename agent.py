"""OCI + OpenAI Agents runtime for Streamlit."""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, TypedDict

from agents import (
    Agent,
    GuardrailFunctionOutput,
    OpenAIResponsesModel,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    input_guardrail,
    set_tracing_disabled,
)
from agents.exceptions import InputGuardrailTripwireTriggered
from agents.memory.sqlite_session import SQLiteSession
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel
from rich.logging import RichHandler
from rich.markup import escape

load_dotenv()
set_tracing_disabled(disabled=True)

logger = logging.getLogger(__name__)
if not logger.handlers:
    handler = RichHandler(
        show_time=True,
        show_level=True,
        show_path=False,
        markup=True,
        rich_tracebacks=True,
        omit_repeated_times=False,
    )
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(os.getenv("AGENT_LOG_LEVEL", "INFO").upper())
logger.propagate = False

RUNTIME_DATA_DIR = Path("data")
SESSION_DB_PATH = RUNTIME_DATA_DIR / "agents_sdk_sessions.db"
LEGACY_SESSION_DB_PATH = Path(".streamlit/agents_sdk_sessions.db")
OPENAI_TIMEOUT_SECONDS = 90.0
STAGE_STYLES = {
    "runtime": "cyan",
    "session": "magenta",
    "guardrail": "yellow",
    "chat": "green",
}


class ChatMessage(TypedDict):
    role: str
    content: str
    kind: str


class ChurnGuardrailOutput(BaseModel):
    reasoning: str
    is_churn_risk: bool


@dataclass
class GuardrailContext:
    session_id: str = ""
    recent_messages: list[ChatMessage] = field(default_factory=list)


AppContext = GuardrailContext | None


class AgentConfigError(ValueError):
    pass


@dataclass(frozen=True)
class RuntimeConfig:
    api_key: str
    base_url: str
    model_id: str


@dataclass
class RuntimeResources:
    config: RuntimeConfig
    guardrail_agent: Agent[AppContext]
    assistant_agent: Agent[AppContext]


_runtime: RuntimeResources | None = None


def _session_label(session_id: str) -> str:
    if len(session_id) <= 16:
        return session_id
    return f"...{session_id[-12:]}"


def _log_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, bool):
        return "sim" if value else "nao"
    text = str(value)
    if len(text) > 96:
        text = f"{text[:93].rstrip()}..."
    if any(char.isspace() for char in text):
        text = repr(text)
    return escape(text)


def _log(level: int, stage: str, event: str, **fields: Any) -> None:
    style = STAGE_STYLES.get(stage, "white")
    prefix = f"[bold {style}][{stage.upper()}][/bold {style}] {event}"
    if fields:
        details = " ".join(f"{key}={_log_value(value)}" for key, value in fields.items())
        prefix = f"{prefix} {details}"
    logger.log(level, prefix)


def _session_db_path() -> Path:
    SESSION_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SESSION_DB_PATH.exists() and LEGACY_SESSION_DB_PATH.exists():
        try:
            LEGACY_SESSION_DB_PATH.replace(SESSION_DB_PATH)
            _log(
                logging.INFO,
                "session",
                "db.migrated",
                origem=LEGACY_SESSION_DB_PATH,
                destino=SESSION_DB_PATH,
            )
        except OSError as error:
            _log(
                logging.WARNING,
                "session",
                "db.migration_failed",
                origem=LEGACY_SESSION_DB_PATH,
                destino=SESSION_DB_PATH,
                err=error,
            )
    return SESSION_DB_PATH


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        if isinstance(text, dict):
            value = text.get("value")
            return value if isinstance(value, str) else ""
        return ""
    if isinstance(content, list):
        return "".join(_message_text(part) for part in content)
    return ""


def _history_message(item: Any) -> ChatMessage | None:
    if not isinstance(item, dict):
        return None

    role = item.get("role")
    if role not in {"user", "assistant"}:
        return None

    content = _message_text(item.get("content")).strip()
    if not content:
        return None

    return ChatMessage(role=role, content=content, kind="chat")


def _append_history_message(messages: list[ChatMessage], message: ChatMessage) -> None:
    if messages:
        previous = messages[-1]
        if previous["role"] == message["role"] and previous["content"] == message["content"]:
            return
    messages.append(message)


def _input_summary(value: str | list[TResponseInputItem]) -> str:
    if isinstance(value, str):
        preview = " ".join(value.split())
        if len(preview) > 24:
            preview = f"{preview[:24].rstrip()}..."
        return f"{len(value)}:{preview!r}"
    return f"items:{len(value)}"


def _event_delta(event: Any) -> str:
    if isinstance(event, ResponseTextDeltaEvent):
        return event.delta or ""

    data = getattr(event, "data", None)
    if isinstance(data, ResponseTextDeltaEvent):
        return data.delta or ""
    if getattr(event, "type", None) == "response.output_text.delta":
        return getattr(event, "delta", "") or ""
    if getattr(data, "type", None) == "response.output_text.delta":
        return getattr(data, "delta", "") or ""
    return ""


def _guardrail_input_text(value: str | list[TResponseInputItem]) -> str:
    if isinstance(value, str):
        return value.strip()

    parts: list[str] = []
    for item in value:
        if isinstance(item, dict):
            text = _message_text(item.get("content")).strip()
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def _guardrail_input_with_history(
    value: str | list[TResponseInputItem],
    context: GuardrailContext | None,
) -> str | list[TResponseInputItem]:
    current_message = _guardrail_input_text(value)
    recent_messages = context.recent_messages if context else []
    if not recent_messages:
        return current_message or value

    history_lines = [f"{message['role']}: {message['content']}" for message in recent_messages]
    return (
        "Considere a conversa recente para identificar o motivo do cancelamento.\n"
        f"Historico recente:\n" + "\n".join(history_lines) + "\n"
        f"Mensagem atual do usuario:\n{current_message}"
    )


def _settings() -> RuntimeConfig:
    config = RuntimeConfig(
        api_key=os.getenv("OCI_API_KEY", "").strip(),
        base_url=os.getenv("OCI_BASE_URL", "").strip().rstrip("/"),
        model_id=os.getenv("OCI_MODEL_ID", "").strip(),
    )
    missing = []
    if not config.api_key:
        missing.append("OCI_API_KEY")
    if not config.base_url:
        missing.append("OCI_BASE_URL")
    if not config.model_id:
        missing.append("OCI_MODEL_ID")
    if missing:
        raise AgentConfigError(f"Variaveis ausentes: {', '.join(missing)}")
    return config


def _build_runtime(config: RuntimeConfig) -> RuntimeResources:
    _log(
        logging.INFO,
        "runtime",
        "init",
        base=config.base_url,
        model=config.model_id,
        timeout=OPENAI_TIMEOUT_SECONDS,
    )
    model = OpenAIResponsesModel(
        model=config.model_id,
        openai_client=AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=OPENAI_TIMEOUT_SECONDS,
        ),
    )
    guardrail_agent = Agent[AppContext](
        name="Guardrail Check",
        instructions=(
            "Classifique se o usuario esta expressando intencao atual de churn ou cancelamento. "
            "Responda sempre em portugues do Brasil. "
            "Retorne apenas um reasoning curto e um is_churn_risk booleano. "
            "Se houver risco de cancelamento, use o contexto recente da conversa quando ele ajudar a explicar o motivo. "
            "Nao responda como atendimento e nao ofereca solucoes."
        ),
        model=model,
        output_type=ChurnGuardrailOutput,
    )
    assistant_agent = Agent[AppContext](
        name="Atendimento",
        instructions=(
            "Voce e um agente de suporte ao cliente. Ajude o cliente com perguntas e problemas. "
            "Responda de forma curta, objetiva e clara."
        ),
        model=model,
        input_guardrails=[churn_guardrail],
    )
    return RuntimeResources(
        config=config,
        guardrail_agent=guardrail_agent,
        assistant_agent=assistant_agent,
    )


def _get_runtime() -> RuntimeResources:
    global _runtime
    config = _settings()
    if _runtime is None or _runtime.config != config:
        _runtime = _build_runtime(config)
    return _runtime


def _guardrail_agent() -> Agent[AppContext]:
    return _get_runtime().guardrail_agent


def _assistant_agent() -> Agent[AppContext]:
    return _get_runtime().assistant_agent


def clear_agent_session(session_id: str) -> None:
    _log(logging.DEBUG, "session", "clear.start", session=_session_label(session_id))
    session = SQLiteSession(session_id=session_id, db_path=_session_db_path())
    with asyncio.Runner() as runner:
        try:
            runner.run(session.clear_session())
        finally:
            session.close()
    _log(logging.INFO, "session", "clear.done", session=_session_label(session_id))


def load_agent_session_history(session_id: str) -> list[ChatMessage]:
    _log(logging.DEBUG, "session", "load.start", session=_session_label(session_id))
    session = SQLiteSession(session_id=session_id, db_path=_session_db_path())
    with asyncio.Runner() as runner:
        try:
            items = runner.run(session.get_items())
        finally:
            session.close()

    messages: list[ChatMessage] = []
    for item in items:
        message = _history_message(item)
        if message:
            _append_history_message(messages, message)

    _log(
        logging.DEBUG,
        "session",
        "load.done",
        session=_session_label(session_id),
        mensagens=len(messages),
    )
    return messages


@input_guardrail
async def churn_guardrail(
    context: RunContextWrapper[AppContext],
    agent: Agent[AppContext],
    input: str | list[TResponseInputItem],
) -> GuardrailFunctionOutput:
    _ = agent
    started_at = asyncio.get_running_loop().time()
    guardrail_context = context.context if isinstance(context.context, GuardrailContext) else None
    guardrail_input = _guardrail_input_with_history(input, guardrail_context)
    _log(logging.DEBUG, "guardrail", "start", entrada=_input_summary(guardrail_input))
    result = await Runner.run(
        _guardrail_agent(),
        guardrail_input,
        context=guardrail_context,
    )
    output = result.final_output_as(
        ChurnGuardrailOutput,
        raise_if_incorrect_type=True,
    )
    _log(
        logging.INFO,
        "guardrail",
        "done",
        risk=output.is_churn_risk,
        t=asyncio.get_running_loop().time() - started_at,
        why=output.reasoning,
    )
    return GuardrailFunctionOutput(
        output_info=output,
        tripwire_triggered=output.is_churn_risk,
    )


def run_guardrail_check_sync(
    user_input: str | list[TResponseInputItem],
    session_id: str | None = None,
) -> ChurnGuardrailOutput:
    _log(logging.DEBUG, "guardrail", "sync.start", entrada=_input_summary(user_input))
    guardrail_context = None
    if session_id:
        guardrail_context = GuardrailContext(
            session_id=session_id,
            recent_messages=load_agent_session_history(session_id)[-6:],
        )
    guardrail_input = _guardrail_input_with_history(user_input, guardrail_context)
    with asyncio.Runner() as runner:
        result = runner.run(Runner.run(_guardrail_agent(), guardrail_input, context=guardrail_context))
    output = result.final_output_as(
        ChurnGuardrailOutput,
        raise_if_incorrect_type=True,
    )
    _log(
        logging.INFO,
        "guardrail",
        "sync.done",
        risk=output.is_churn_risk,
        why=output.reasoning,
    )
    return output


def stream_agent_reply(
    user_prompt: str,
    session_id: str,
    turn_id: str | None = None,
) -> Iterable[str]:
    turn = turn_id or "-"
    _log(
        logging.INFO,
        "chat",
        "start",
        sid=_session_label(session_id),
        turn=turn,
        inp=_input_summary(user_prompt),
    )
    recent_messages = load_agent_session_history(session_id)[-6:]
    session = SQLiteSession(session_id=session_id, db_path=_session_db_path())

    async def _stream() -> AsyncIterator[str]:
        emitted_delta = False
        chunk_count = 0
        total_chars = 0
        started_at = asyncio.get_running_loop().time()
        first_token_at: float | None = None
        stream = Runner.run_streamed(
            _assistant_agent(),
            input=user_prompt,
            context=GuardrailContext(
                session_id=session_id,
                recent_messages=recent_messages,
            ),
            session=session,
        )

        async for event in stream.stream_events():
            delta = _event_delta(event)
            if not delta:
                continue

            emitted_delta = True
            chunk_count += 1
            total_chars += len(delta)
            if first_token_at is None:
                first_token_at = asyncio.get_running_loop().time()
                _log(
                    logging.DEBUG,
                    "chat",
                    "first_token",
                    sid=_session_label(session_id),
                    turn=turn,
                    t=first_token_at - started_at,
                )
            yield delta

        if not emitted_delta:
            final_output = getattr(stream, "final_output", None)
            if final_output is not None:
                final_text = str(final_output).strip()
                if final_text:
                    _log(
                        logging.DEBUG,
                        "chat",
                        "final_output_fallback",
                        sid=_session_label(session_id),
                        turn=turn,
                        t=asyncio.get_running_loop().time() - started_at,
                        chars=len(final_text),
                    )
                    total_chars = len(final_text)
                    yield final_text

        _log(
            logging.INFO,
            "chat",
            "done",
            sid=_session_label(session_id),
            turn=turn,
            t=asyncio.get_running_loop().time() - started_at,
            ch=chunk_count,
            chars=total_chars,
        )

    with asyncio.Runner() as runner:
        iterator = _stream()
        try:
            while True:
                try:
                    chunk = runner.run(anext(iterator))
                except StopAsyncIteration:
                    break
                if chunk:
                    yield chunk
        except InputGuardrailTripwireTriggered as error:
            guardrail_result = getattr(error, "guardrail_result", None)
            guardrail_output = getattr(guardrail_result, "output", None)
            output_info = getattr(guardrail_output, "output_info", None)
            reason = getattr(output_info, "reasoning", None)
            _log(
                logging.WARNING,
                "chat",
                "blocked_by_guardrail",
                sid=_session_label(session_id),
                turn=turn,
                why=reason or "-",
            )
            raise
        except RateLimitError as error:
            _log(
                logging.WARNING,
                "chat",
                "rate_limit_error",
                sid=_session_label(session_id),
                turn=turn,
                err=error,
            )
            raise
        except APIStatusError as error:
            status = getattr(error, "status_code", None)
            if status in (401, 403):
                _log(
                    logging.ERROR,
                    "chat",
                    "auth_error",
                    sid=_session_label(session_id),
                    turn=turn,
                    st=status,
                )
            elif status == 429:
                _log(
                    logging.WARNING,
                    "chat",
                    "rate_limited",
                    sid=_session_label(session_id),
                    turn=turn,
                )
            else:
                _log(
                    logging.WARNING,
                    "chat",
                    "status_error",
                    sid=_session_label(session_id),
                    turn=turn,
                    st=status,
                    err=error,
                )
            raise
        except (APIConnectionError, APITimeoutError) as error:
            _log(
                logging.WARNING,
                "chat",
                "connection_error",
                sid=_session_label(session_id),
                turn=turn,
                err=error,
            )
            raise
        except Exception as error:  # noqa: BLE001
            _log(
                logging.WARNING,
                "chat",
                "unexpected_error",
                sid=_session_label(session_id),
                turn=turn,
                typ=type(error).__name__,
                err=error,
            )
            raise
        finally:
            session.close()
            _log(logging.DEBUG, "chat", "session.closed", sid=_session_label(session_id), turn=turn)
