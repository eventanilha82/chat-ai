import json
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

import streamlit as st
from agents.exceptions import InputGuardrailTripwireTriggered
from openai import APITimeoutError

from agent import AgentConfigError, ChatMessage, clear_agent_session, load_agent_session_history, stream_agent_reply

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())
logger.propagate = False

RUNTIME_ERROR_MESSAGE = "Nao consegui completar a resposta agora. Tente novamente em instantes."
TIMEOUT_ERROR_MESSAGE = "A resposta demorou demais e foi interrompida. Tente novamente."
CONFIG_ERROR_MESSAGE = "A configuracao do agente esta invalida. Revise o .env e tente novamente."
UI_STATE_DIR = Path(".streamlit/ui_chat_state")
ACTIVE_SESSION_FILE_NAME = "active_session.json"


def _state_dir() -> Path:
    UI_STATE_DIR.mkdir(parents=True, exist_ok=True)
    return UI_STATE_DIR


def _active_session_file() -> Path:
    return _state_dir() / ACTIVE_SESSION_FILE_NAME


def _normalize_overlay_messages(value: Any) -> list[ChatMessage]:
    if not isinstance(value, list):
        return []

    messages: list[ChatMessage] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        kind = item.get("kind")
        if role in {"user", "assistant"} and isinstance(content, str) and isinstance(kind, str):
            messages.append(ChatMessage(role=role, content=content, kind=kind))
    return messages


def _normalize_notice_message(value: Any) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    kind = value.get("kind")
    text = value.get("text")
    if kind in {"warning", "error"} and isinstance(text, str) and text.strip():
        return {"kind": kind, "text": text}
    return None


def _append_visible_message(messages: list[ChatMessage], message: ChatMessage) -> None:
    if messages:
        previous = messages[-1]
        if previous["role"] == message["role"] and previous["content"] == message["content"]:
            return
    messages.append(message)


def _save_persisted_ui_state() -> None:
    _active_session_file().write_text(
        json.dumps(
            {
                "session_id": st.session_state.get("agent_session_id"),
                "notice_message": st.session_state.get("notice_message"),
                "overlay_messages": st.session_state.get("overlay_messages", []),
            },
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    logger.info("UI: estado persistido salvo session_id=%s", st.session_state.get("agent_session_id"))


def _load_persisted_ui_state() -> dict[str, Any]:
    path = _active_session_file()
    if not path.exists():
        return {}

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        logger.warning("UI: falha ao carregar estado persistido detalhe=%s", error)
        return {}

    return raw if isinstance(raw, dict) else {}


def _load_active_session_id() -> str | None:
    raw = _load_persisted_ui_state()

    session_id = raw.get("session_id") if isinstance(raw, dict) else None
    return session_id if isinstance(session_id, str) and session_id.strip() else None


def _new_session_id() -> str:
    return f"chat-{uuid4().hex}"


def _init_state() -> None:
    persisted = _load_persisted_ui_state()
    session_id = st.session_state.get("agent_session_id") or _load_active_session_id() or _new_session_id()
    st.session_state.agent_session_id = session_id
    st.session_state.setdefault("toast_message", None)
    st.session_state.setdefault("notice_message", _normalize_notice_message(persisted.get("notice_message")))
    st.session_state.setdefault("overlay_messages", _normalize_overlay_messages(persisted.get("overlay_messages")))

    if st.session_state.get("loaded_session_id") != session_id:
        st.session_state.messages = load_agent_session_history(session_id)
        for message in st.session_state.overlay_messages:
            _append_visible_message(st.session_state.messages, message)
        st.session_state.loaded_session_id = session_id
        logger.info(
            "UI: sessao carregada session_id=%s mensagens=%s",
            session_id,
            len(st.session_state.messages),
        )
    else:
        st.session_state.setdefault("messages", [])

    _save_persisted_ui_state()


def _avatar_for(role: str) -> str:
    return ":material/person:" if role == "user" else ":material/robot_2:"


def _reload_messages() -> None:
    session_id = st.session_state.agent_session_id
    st.session_state.messages = load_agent_session_history(session_id)
    for message in st.session_state.get("overlay_messages", []):
        _append_visible_message(st.session_state.messages, message)
    st.session_state.loaded_session_id = session_id
    logger.info(
        "UI: historico recarregado da sessao session_id=%s mensagens=%s",
        session_id,
        len(st.session_state.messages),
    )


def _stream_response(
    prompt: str,
    session_id: str,
    turn_id: str,
    placeholder: st.delta_generator.DeltaGenerator,
    loading_placeholder: st.delta_generator.DeltaGenerator,
    chunks: list[str],
) -> str:
    logger.info(
        "UI: iniciando renderizacao incremental session_id=%s prompt_len=%s",
        session_id,
        len(prompt),
    )
    waiting_first_chunk = True
    for chunk in stream_agent_reply(prompt, session_id, turn_id=turn_id):
        if not chunk:
            continue
        if waiting_first_chunk:
            loading_placeholder.empty()
            waiting_first_chunk = False
        chunks.append(chunk)
        placeholder.markdown("".join(chunks))
    if waiting_first_chunk:
        loading_placeholder.empty()
    response = "".join(chunks)
    logger.info(
        "UI: renderizacao incremental concluida session_id=%s chunks=%s chars=%s",
        session_id,
        len(chunks),
        len(response),
    )
    return response


def _extract_guardrail_reason(error: InputGuardrailTripwireTriggered) -> str | None:
    guardrail_result = getattr(error, "guardrail_result", None)
    guardrail_output = getattr(guardrail_result, "output", None)
    output_info = getattr(guardrail_output, "output_info", None)
    reason = getattr(output_info, "reasoning", None)
    if isinstance(reason, str) and reason.strip():
        return reason.strip()
    return None


def _render_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar=_avatar_for(message["role"])):
            st.markdown(message["content"])


def _set_notice_message(kind: str, text: str) -> None:
    st.session_state.notice_message = {"kind": kind, "text": text}


def _render_notice_message() -> None:
    notice_message = st.session_state.get("notice_message")
    if not isinstance(notice_message, dict):
        return

    kind = notice_message.get("kind")
    text = notice_message.get("text")
    if not isinstance(text, str) or not text.strip():
        st.session_state.notice_message = None
        return

    if kind == "warning":
        st.warning(text)
    elif kind == "error":
        st.error(text)

    _save_persisted_ui_state()


def _sync_ui_from_session(
    notice_kind: str | None = None,
    notice_text: str | None = None,
    overlay_messages: list[ChatMessage] | None = None,
) -> None:
    st.session_state.overlay_messages = overlay_messages or []
    _reload_messages()
    if notice_kind and notice_text:
        _set_notice_message(notice_kind, notice_text)
    elif notice_kind is None and notice_text is None:
        st.session_state.notice_message = None
    _save_persisted_ui_state()
    st.rerun()


def _clear_chat() -> None:
    clear_agent_session(st.session_state.agent_session_id)
    st.session_state.messages = []
    st.session_state.agent_session_id = _new_session_id()
    st.session_state.loaded_session_id = st.session_state.agent_session_id
    st.session_state.notice_message = None
    st.session_state.overlay_messages = []
    st.session_state.toast_message = "Conversa limpa. Voce pode comecar uma nova agora."
    _save_persisted_ui_state()
    st.rerun()


def _render_sidebar() -> None:
    with st.sidebar:
        st.subheader(":material/chat: Assistente")
        st.caption("Historico pela memoria do agente, guardrail paralelo e streaming incremental.")
        st.divider()
        st.markdown("**Conversa atual**")
        st.caption(f"Mensagens visiveis: {len(st.session_state.messages)}")
        st.caption(f"Sessao: `{st.session_state.agent_session_id[-12:]}`")
        if st.button("Limpar conversa", type="secondary", icon=":material/delete:"):
            _clear_chat()
        st.divider()
        st.markdown("**Como funciona**")
        st.caption("1. Pergunte normalmente.")
        st.caption("2. Atualize a pagina quando quiser: o historico volta pela memoria do agente.")
        st.caption("3. Limpe a conversa para reiniciar do zero.")


def _handle_prompt(prompt: str) -> None:
    prompt = prompt.strip()
    if not prompt:
        return

    session_id = st.session_state.agent_session_id
    turn_id = uuid4().hex[:8]
    logger.info("UI: recebida nova pergunta session_id=%s prompt_len=%s", session_id, len(prompt))

    with st.chat_message("user", avatar=_avatar_for("user")):
        st.markdown(prompt)

    response_chunks: list[str] = []
    with st.chat_message("assistant", avatar=_avatar_for("assistant")):
        loading_placeholder = st.empty()
        loading_placeholder.caption("Preparando resposta...")
        placeholder = st.empty()
        try:
            response_text = _stream_response(
                prompt,
                session_id,
                turn_id,
                placeholder,
                loading_placeholder,
                response_chunks,
            )
        except InputGuardrailTripwireTriggered as error:
            loading_placeholder.empty()
            reason = _extract_guardrail_reason(error)
            logger.info(
                "UI: guardrail bloqueou resposta session_id=%s resposta_parcial_len=%s motivo=%r",
                session_id,
                len("".join(response_chunks)),
                reason,
            )
            overlay_messages = [ChatMessage(role="user", content=prompt, kind="chat")]
            _sync_ui_from_session(
                "warning",
                "Cancelamento detectado. Interrompi a resposta automatica neste ponto."
                + (f" Motivo: {reason}" if reason else ""),
                overlay_messages=overlay_messages,
            )
            return
        except AgentConfigError as error:
            loading_placeholder.empty()
            logger.exception(
                "UI: falha de configuracao/runtime session_id=%s tipo=%s parcial_len=%s detalhe=%s",
                session_id,
                type(error).__name__,
                len("".join(response_chunks)),
                error,
            )
            _sync_ui_from_session(
                "error",
                CONFIG_ERROR_MESSAGE,
                overlay_messages=[ChatMessage(role="user", content=prompt, kind="chat")],
            )
            return
        except APITimeoutError:
            loading_placeholder.empty()
            _sync_ui_from_session(
                "error",
                TIMEOUT_ERROR_MESSAGE,
                overlay_messages=[ChatMessage(role="user", content=prompt, kind="chat")],
            )
            return
        except Exception as error:
            loading_placeholder.empty()
            logger.exception(
                "UI: falha inesperada session_id=%s tipo=%s parcial_len=%s detalhe=%s",
                session_id,
                type(error).__name__,
                len("".join(response_chunks)),
                error,
            )
            _sync_ui_from_session(
                "error",
                RUNTIME_ERROR_MESSAGE,
                overlay_messages=[ChatMessage(role="user", content=prompt, kind="chat")],
            )
            return

        if not response_text.strip():
            response_text = RUNTIME_ERROR_MESSAGE
            placeholder.markdown(response_text)
            logger.warning("UI: resposta vazia session_id=%s", session_id)

    _sync_ui_from_session()
    logger.info("UI: resposta final exibida session_id=%s len=%s", session_id, len(response_text))


def main() -> None:
    st.set_page_config(page_title="Chat AI", page_icon=":material/chat:")
    st.title("Chat AI")
    st.caption("Suporte conversacional com memoria do agente, guardrail nativo e resposta em streaming.")
    _init_state()
    if st.session_state.toast_message:
        st.toast(st.session_state.toast_message, icon=":material/check_circle:")
        st.session_state.toast_message = None
    _render_sidebar()
    _render_history()
    _render_notice_message()
    if prompt := st.chat_input("Digite sua pergunta"):
        _handle_prompt(prompt)


if __name__ == "__main__":
    main()
