from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from httpx import Request
from agents import GuardrailFunctionOutput, InputGuardrail, InputGuardrailResult
from agents.exceptions import InputGuardrailTripwireTriggered
from openai import APITimeoutError

import app


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class AppUnitTests(TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.session_state = SessionState(messages=[], agent_session_id="chat-test")
        app.st.session_state = self.session_state
        app.UI_STATE_DIR = Path(self.temp_dir.name)
        app.st.sidebar = nullcontext()
        app.st.chat_message = Mock(return_value=nullcontext())
        self.loading_placeholder = SimpleNamespace(caption=Mock(), empty=Mock())
        self.response_placeholder = SimpleNamespace(markdown=Mock(), empty=Mock())
        app.st.empty = Mock(side_effect=[self.loading_placeholder, self.response_placeholder])
        app.st.button = Mock(return_value=False)
        app.st.subheader = Mock()
        app.st.caption = Mock()
        app.st.divider = Mock()
        app.st.info = Mock()
        app.st.success = Mock()
        app.st.error = Mock()
        app.st.warning = Mock()
        app.st.markdown = Mock()
        app.st.toast = Mock()
        app.st.rerun = Mock()
        self.load_history_patch = patch.object(app, "load_agent_session_history", return_value=[])
        self.mock_load_agent_session_history = self.load_history_patch.start()
        self.addCleanup(self.load_history_patch.stop)
        self.session_state.notice_message = None
        self.session_state.overlay_messages = []

    def _tripwire_error(self, reason: str) -> InputGuardrailTripwireTriggered:
        guardrail = InputGuardrail(
            guardrail_function=lambda context, agent_, input_: GuardrailFunctionOutput(
                output_info=None,
                tripwire_triggered=True,
            ),
            name="churn_guardrail",
        )
        result = InputGuardrailResult(
            guardrail=guardrail,
            output=GuardrailFunctionOutput(
                output_info=SimpleNamespace(reasoning=reason),
                tripwire_triggered=True,
            ),
        )
        return InputGuardrailTripwireTriggered(result)

    def test_extract_guardrail_reason_returns_clean_reason(self) -> None:
        reason = app._extract_guardrail_reason(self._tripwire_error("  motivo real  "))
        self.assertEqual(reason, "motivo real")

    def test_stream_response_clears_loading_on_first_chunk(self) -> None:
        placeholder = SimpleNamespace(markdown=Mock())
        loading_placeholder = SimpleNamespace(empty=Mock())

        with patch.object(app, "stream_agent_reply", return_value=iter(["Ola", " mundo"])):
            response = app._stream_response(
                "oi",
                "chat-test",
                "turn-1",
                placeholder,
                loading_placeholder,
                [],
            )

        self.assertEqual(response, "Ola mundo")
        loading_placeholder.empty.assert_called_once()
        placeholder.markdown.assert_called()

    def test_handle_prompt_reloads_session_after_successful_response(self) -> None:
        self.mock_load_agent_session_history.return_value = [
            {"role": "user", "content": "oi", "kind": "chat"},
            {"role": "assistant", "content": "Resposta final", "kind": "chat"},
        ]
        with patch.object(app, "_stream_response", return_value="Resposta final"):
            app._handle_prompt("oi")

        self.assertEqual(
            self.session_state.messages,
            [
                {"role": "user", "content": "oi", "kind": "chat"},
                {"role": "assistant", "content": "Resposta final", "kind": "chat"},
            ],
        )
        app.st.rerun.assert_called_once()

    def test_handle_prompt_reloads_session_after_runtime_error(self) -> None:
        def broken_stream(prompt, session_id, turn_id, placeholder, loading_placeholder, chunks):
            chunks.extend(["resposta", " parcial"])
            raise RuntimeError("falhou no meio")

        self.mock_load_agent_session_history.return_value = [
            {"role": "user", "content": "oi", "kind": "chat"},
        ]
        with patch.object(app, "_stream_response", side_effect=broken_stream):
            app._handle_prompt("oi")

        self.assertEqual(
            self.session_state.messages,
            [
                {"role": "user", "content": "oi", "kind": "chat"},
            ],
        )
        self.assertEqual(
            self.session_state.notice_message,
            {"kind": "error", "text": app.RUNTIME_ERROR_MESSAGE},
        )
        self.assertEqual(
            self.session_state.overlay_messages,
            [{"role": "user", "content": "oi", "kind": "chat"}],
        )
        app.st.rerun.assert_called_once()

    def test_handle_prompt_reloads_session_after_config_error(self) -> None:
        def broken_stream(prompt, session_id, turn_id, placeholder, loading_placeholder, chunks):
            raise app.AgentConfigError("faltou env")

        self.mock_load_agent_session_history.return_value = [
            {"role": "user", "content": "oi", "kind": "chat"},
        ]
        with patch.object(app, "_stream_response", side_effect=broken_stream):
            app._handle_prompt("oi")

        self.assertEqual(
            self.session_state.messages,
            [
                {"role": "user", "content": "oi", "kind": "chat"},
            ],
        )
        self.assertEqual(
            self.session_state.notice_message,
            {"kind": "error", "text": app.CONFIG_ERROR_MESSAGE},
        )
        self.assertEqual(
            self.session_state.overlay_messages,
            [{"role": "user", "content": "oi", "kind": "chat"}],
        )
        app.st.rerun.assert_called_once()

    def test_handle_prompt_reloads_session_after_timeout(self) -> None:
        def stalled_stream(prompt, session_id, turn_id, placeholder, loading_placeholder, chunks):
            chunks.extend(["resposta"])
            raise APITimeoutError(request=Request("POST", "https://example.test"))

        self.mock_load_agent_session_history.return_value = [
            {"role": "user", "content": "oi", "kind": "chat"},
        ]
        with patch.object(app, "_stream_response", side_effect=stalled_stream):
            app._handle_prompt("oi")

        self.assertEqual(
            self.session_state.messages,
            [
                {"role": "user", "content": "oi", "kind": "chat"},
            ],
        )
        self.assertEqual(
            self.session_state.notice_message,
            {"kind": "error", "text": app.TIMEOUT_ERROR_MESSAGE},
        )
        self.assertEqual(
            self.session_state.overlay_messages,
            [{"role": "user", "content": "oi", "kind": "chat"}],
        )
        app.st.rerun.assert_called_once()

    def test_handle_prompt_reloads_session_before_guardrail_warning(self) -> None:
        def blocked_stream(prompt, session_id, turn_id, placeholder, loading_placeholder, chunks):
            chunks.extend(["quase", " resposta"])
            raise self._tripwire_error("pedido de cancelamento")

        self.mock_load_agent_session_history.return_value = [
            {"role": "user", "content": "oi", "kind": "chat"},
        ]
        with patch.object(app, "_stream_response", side_effect=blocked_stream):
            app._handle_prompt("oi")

        self.assertEqual(self.session_state.messages, [{"role": "user", "content": "oi", "kind": "chat"}])
        self.assertEqual(
            self.session_state.notice_message,
            {
                "kind": "warning",
                "text": "Cancelamento detectado. Interrompi a resposta automatica neste ponto. Motivo: pedido de cancelamento",
            },
        )
        self.assertEqual(
            self.session_state.overlay_messages,
            [{"role": "user", "content": "oi", "kind": "chat"}],
        )
        app.st.rerun.assert_called_once()

    def test_handle_prompt_ignores_blank_input(self) -> None:
        with patch.object(app, "_stream_response") as stream_response:
            app._handle_prompt("   ")

        self.assertEqual(self.session_state.messages, [])
        stream_response.assert_not_called()

    def test_init_state_restores_messages_from_persisted_active_session(self) -> None:
        self.session_state.agent_session_id = "chat-restored"
        self.session_state.notice_message = {"kind": "warning", "text": "mantem"}
        self.session_state.overlay_messages = [
            app.ChatMessage(role="user", content="bloqueada", kind="chat")
        ]
        app._save_persisted_ui_state()
        self.mock_load_agent_session_history.return_value = [
            app.ChatMessage(role="assistant", content="voltou", kind="chat")
        ]
        self.session_state.pop("agent_session_id", None)
        self.session_state.pop("loaded_session_id", None)
        self.session_state.pop("messages", None)

        app._init_state()

        self.assertEqual(self.session_state.agent_session_id, "chat-restored")
        self.assertEqual(
            self.session_state.messages,
            [
                {"role": "assistant", "content": "voltou", "kind": "chat"},
                {"role": "user", "content": "bloqueada", "kind": "chat"},
            ],
        )
        self.mock_load_agent_session_history.assert_called_with("chat-restored")
        self.assertEqual(self.session_state.notice_message, {"kind": "warning", "text": "mantem"})

    def test_load_active_session_id_returns_none_for_corrupted_file(self) -> None:
        app._active_session_file().write_text("{invalid-json", encoding="utf-8")

        session_id = app._load_active_session_id()

        self.assertIsNone(session_id)

    def test_handle_prompt_replaces_empty_response_with_runtime_message(self) -> None:
        self.mock_load_agent_session_history.return_value = [
            {"role": "user", "content": "oi", "kind": "chat"},
            {"role": "assistant", "content": app.RUNTIME_ERROR_MESSAGE, "kind": "chat"},
        ]
        with patch.object(app, "_stream_response", return_value="   "):
            app._handle_prompt("oi")

        self.response_placeholder.markdown.assert_called_with(app.RUNTIME_ERROR_MESSAGE)
        self.assertEqual(
            self.session_state.messages,
            [
                {"role": "user", "content": "oi", "kind": "chat"},
                {"role": "assistant", "content": app.RUNTIME_ERROR_MESSAGE, "kind": "chat"},
            ],
        )
        app.st.rerun.assert_called_once()

    def test_render_notice_message_keeps_notice_persisted(self) -> None:
        self.session_state.notice_message = {"kind": "warning", "text": "atenção"}

        app._render_notice_message()

        app.st.warning.assert_called_once_with("atenção")
        self.assertEqual(self.session_state.notice_message, {"kind": "warning", "text": "atenção"})

    def test_render_sidebar_clears_chat_and_prepares_toast(self) -> None:
        self.session_state.agent_session_id = "chat-to-clear"
        self.session_state.loaded_session_id = "chat-to-clear"
        self.session_state.messages = [
            app.ChatMessage(role="user", content="oi", kind="chat"),
        ]
        app.st.button.return_value = True
        with patch.object(app, "clear_agent_session") as clear_agent_session:
            app._render_sidebar()

        clear_agent_session.assert_called_once_with("chat-to-clear")
        self.assertEqual(self.session_state.messages, [])
        self.assertTrue(self.session_state.agent_session_id.startswith("chat-"))
        self.assertNotEqual(self.session_state.agent_session_id, "chat-to-clear")
        self.assertEqual(
            self.session_state.toast_message,
            "Conversa limpa. Voce pode comecar uma nova agora.",
        )
        app.st.rerun.assert_called_once()

    def test_render_history_keeps_session_order(self) -> None:
        self.session_state.messages = [
            {"role": "user", "content": "primeira", "kind": "chat"},
            {"role": "assistant", "content": "segunda", "kind": "chat"},
            {"role": "user", "content": "terceira", "kind": "chat"},
        ]
        app.st.chat_message = Mock(side_effect=[nullcontext(), nullcontext(), nullcontext()])

        app._render_history()

        self.assertEqual(
            [call.args[0] for call in app.st.chat_message.call_args_list],
            ["user", "assistant", "user"],
        )
        self.assertEqual(
            [call.args[0] for call in app.st.markdown.call_args_list[-3:]],
            ["primeira", "segunda", "terceira"],
        )
