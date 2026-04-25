import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, Mock, patch

from httpx import Request, Response
from openai import APIConnectionError, APIStatusError, RateLimitError

import agent


class FakeSession:
    def __init__(self, *args, **kwargs) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeStream:
    def __init__(self, events, final_output=None) -> None:
        self._events = events
        self.final_output = final_output

    async def stream_events(self):
        for event in self._events:
            yield event


class FakeCompletedStream:
    def __init__(self) -> None:
        self.final_output = None

    async def stream_events(self):
        yield SimpleNamespace(type="response.output_text.delta", delta="Ola")
        yield SimpleNamespace(type="raw_response_event", data=SimpleNamespace(type="response.completed"))


class BrokenStream:
    def __init__(self, error: Exception) -> None:
        self._error = error
        self.final_output = None

    async def stream_events(self):
        raise self._error
        yield


class AgentUnitTests(TestCase):
    def setUp(self) -> None:
        agent._runtime = None

    def test_settings_raise_when_required_env_is_missing(self) -> None:
        with patch.dict(
            os.environ,
            {"OCI_API_KEY": "", "OCI_BASE_URL": "", "OCI_MODEL_ID": ""},
            clear=False,
        ):
            with self.assertRaises(agent.AgentConfigError):
                agent._settings()

    def test_runtime_reuses_same_config_and_rotates_on_change(self) -> None:
        with patch.dict(
            os.environ,
            {
                "OCI_API_KEY": "k1",
                "OCI_BASE_URL": "https://example-1.test/v1",
                "OCI_MODEL_ID": "model-1",
            },
            clear=False,
        ):
            runtime_a = agent._get_runtime()
            runtime_b = agent._get_runtime()

        with patch.dict(
            os.environ,
            {
                "OCI_API_KEY": "k2",
                "OCI_BASE_URL": "https://example-2.test/v1",
                "OCI_MODEL_ID": "model-2",
            },
            clear=False,
        ):
            runtime_c = agent._get_runtime()

        self.assertIs(runtime_a, runtime_b)
        self.assertIsNot(runtime_a, runtime_c)

    def test_build_runtime_configures_openai_client_timeout(self) -> None:
        config = agent.RuntimeConfig(
            api_key="k1",
            base_url="https://example.test/v1",
            model_id="model-1",
        )

        with patch.object(agent, "AsyncOpenAI", return_value=object()) as async_openai, patch.object(
            agent, "OpenAIResponsesModel", return_value=object()
        ), patch.object(agent, "Agent", return_value=Mock()):
            agent._build_runtime(config)

        async_openai.assert_called_once_with(
            api_key="k1",
            base_url="https://example.test/v1",
            timeout=agent.OPENAI_TIMEOUT_SECONDS,
        )

    def test_session_db_path_migrates_legacy_database(self) -> None:
        with TemporaryDirectory() as temp_dir:
            new_db = Path(temp_dir) / "data" / "agents_sdk_sessions.db"
            legacy_db = Path(temp_dir) / ".streamlit" / "agents_sdk_sessions.db"
            legacy_db.parent.mkdir(parents=True, exist_ok=True)
            legacy_db.write_text("legacy-db", encoding="utf-8")

            with patch.object(agent, "SESSION_DB_PATH", new_db), patch.object(
                agent,
                "LEGACY_SESSION_DB_PATH",
                legacy_db,
            ):
                resolved = agent._session_db_path()

            self.assertEqual(resolved, new_db)
            self.assertTrue(new_db.exists())
            self.assertEqual(new_db.read_text(encoding="utf-8"), "legacy-db")
            self.assertFalse(legacy_db.exists())

    def test_run_guardrail_check_sync_returns_structured_output(self) -> None:
        raw_output = agent.ChurnGuardrailOutput(
            reasoning="O usuario quer cancelar agora.",
            is_churn_risk=True,
        )
        fake_result = Mock()
        fake_result.final_output_as.return_value = raw_output

        guardrail_coro = object()
        with patch.object(agent, "_guardrail_agent", return_value=object()), patch.object(
            agent.Runner, "run", new=Mock(return_value=guardrail_coro)
        ) as runner_run, patch.object(
            agent.asyncio, "Runner"
        ) as asyncio_runner:
            runner_instance = asyncio_runner.return_value.__enter__.return_value
            runner_instance.run.return_value = fake_result
            output = agent.run_guardrail_check_sync("quero cancelar")

        self.assertEqual(output, raw_output)
        runner_run.assert_called_once()
        runner_instance.run.assert_called_once_with(guardrail_coro)
        fake_result.final_output_as.assert_called_once_with(
            agent.ChurnGuardrailOutput,
            raise_if_incorrect_type=True,
        )

    def test_run_guardrail_check_sync_passes_session_context_when_available(self) -> None:
        raw_output = agent.ChurnGuardrailOutput(
            reasoning="O usuario quer cancelar porque a internet esta lenta.",
            is_churn_risk=True,
        )
        fake_result = Mock()
        fake_result.final_output_as.return_value = raw_output
        guardrail_coro = object()
        history = [{"role": "user", "content": "minha net ta lenta", "kind": "chat"}]

        with patch.object(agent, "_guardrail_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=history
        ) as load_history, patch.object(
            agent.Runner, "run", new=Mock(return_value=guardrail_coro)
        ) as runner_run, patch.object(
            agent.asyncio, "Runner"
        ) as asyncio_runner:
            runner_instance = asyncio_runner.return_value.__enter__.return_value
            runner_instance.run.return_value = fake_result
            output = agent.run_guardrail_check_sync("quero cancelar", session_id="sessao-1")

        self.assertEqual(output, raw_output)
        load_history.assert_called_once_with("sessao-1")
        runner_run.assert_called_once()
        self.assertEqual(
            runner_run.call_args.kwargs["context"],
            agent.GuardrailContext(session_id="sessao-1", recent_messages=history),
        )

    def test_guardrail_input_with_history_includes_recent_conversation(self) -> None:
        payload = agent._guardrail_input_with_history(
            "quero cancelar",
            agent.GuardrailContext(
                session_id="chat-1",
                recent_messages=[
                    {"role": "user", "content": "minha net ta lenta", "kind": "chat"},
                    {"role": "assistant", "content": "reinicie o roteador", "kind": "chat"},
                ],
            ),
        )

        self.assertIsInstance(payload, str)
        self.assertIn("Historico recente:", payload)
        self.assertIn("user: minha net ta lenta", payload)
        self.assertIn("Mensagem atual do usuario:", payload)
        self.assertIn("quero cancelar", payload)

    def test_stream_agent_reply_yields_incremental_chunks(self) -> None:
        fake_session = FakeSession()
        fake_stream = FakeStream(
            [
                SimpleNamespace(type="response.output_text.delta", delta="Ola"),
                SimpleNamespace(type="response.output_text.delta", delta=" mundo"),
            ]
        )

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=fake_stream):
            chunks = list(agent.stream_agent_reply("oi", "sessao-1"))

        self.assertEqual(chunks, ["Ola", " mundo"])
        self.assertTrue(fake_session.closed)

    def test_stream_agent_reply_uses_final_output_when_no_deltas_arrive(self) -> None:
        fake_session = FakeSession()
        fake_stream = FakeStream([], final_output="Resposta final")

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=fake_stream):
            chunks = list(agent.stream_agent_reply("oi", "sessao-2"))

        self.assertEqual(chunks, ["Resposta final"])
        self.assertTrue(fake_session.closed)

    def test_stream_agent_reply_finishes_cleanly_after_response_completed(self) -> None:
        fake_session = FakeSession()
        fake_stream = FakeCompletedStream()

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=fake_stream):
            chunks = list(agent.stream_agent_reply("oi", "sessao-terminal"))

        self.assertEqual(chunks, ["Ola"])
        self.assertTrue(fake_session.closed)

    def test_stream_agent_reply_passes_recent_history_in_context(self) -> None:
        fake_session = FakeSession()
        fake_stream = FakeStream([SimpleNamespace(type="response.output_text.delta", delta="Ola")])
        recent_messages = [{"role": "user", "content": "internet lenta", "kind": "chat"}]

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=recent_messages
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=fake_stream) as run_streamed:
            chunks = list(agent.stream_agent_reply("quero cancelar", "sessao-contexto"))

        self.assertEqual(chunks, ["Ola"])
        self.assertTrue(fake_session.closed)
        self.assertEqual(
            run_streamed.call_args.kwargs["context"],
            agent.GuardrailContext(session_id="sessao-contexto", recent_messages=recent_messages),
        )

    def test_load_agent_session_history_maps_sdk_items_to_chat_messages(self) -> None:
        fake_session = FakeSession()
        fake_session.get_items = AsyncMock(
            return_value=[
                {
                    "content": "Oi cru do usuario",
                    "role": "user",
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Oi"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Ola, em que posso ajudar?"}],
                },
                {"type": "reasoning", "id": "r1"},
            ]
        )

        with patch.object(agent, "SQLiteSession", return_value=fake_session):
            messages = agent.load_agent_session_history("sessao-hist")

        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "Oi cru do usuario", "kind": "chat"},
                {"role": "user", "content": "Oi", "kind": "chat"},
                {
                    "role": "assistant",
                    "content": "Ola, em que posso ajudar?",
                    "kind": "chat",
                },
            ],
        )
        self.assertTrue(fake_session.closed)

    def test_load_agent_session_history_deduplicates_consecutive_equal_messages(self) -> None:
        fake_session = FakeSession()
        fake_session.get_items = AsyncMock(
            return_value=[
                {"role": "user", "content": "Oi"},
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Oi"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Ola"}],
                },
            ]
        )

        with patch.object(agent, "SQLiteSession", return_value=fake_session):
            messages = agent.load_agent_session_history("sessao-dedupe")

        self.assertEqual(
            messages,
            [
                {"role": "user", "content": "Oi", "kind": "chat"},
                {"role": "assistant", "content": "Ola", "kind": "chat"},
            ],
        )
        self.assertTrue(fake_session.closed)

    def test_stream_agent_reply_reraises_auth_status_error(self) -> None:
        fake_session = FakeSession()
        error = APIStatusError(
            "unauthorized",
            response=Response(401, request=Request("POST", "https://example.test")),
            body=None,
        )

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=BrokenStream(error)), patch.object(
            agent, "_log"
        ) as log:
            with self.assertRaises(APIStatusError):
                list(agent.stream_agent_reply("oi", "sessao-auth"))

        self.assertTrue(fake_session.closed)
        self.assertTrue(any(call.args[2] == "auth_error" for call in log.call_args_list))

    def test_stream_agent_reply_reraises_rate_limited_status_error(self) -> None:
        fake_session = FakeSession()
        error = APIStatusError(
            "too many requests",
            response=Response(429, request=Request("POST", "https://example.test")),
            body=None,
        )

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=BrokenStream(error)), patch.object(
            agent, "_log"
        ) as log:
            with self.assertRaises(APIStatusError):
                list(agent.stream_agent_reply("oi", "sessao-429"))

        self.assertTrue(fake_session.closed)
        self.assertTrue(any(call.args[2] == "rate_limited" for call in log.call_args_list))

    def test_stream_agent_reply_reraises_generic_status_error(self) -> None:
        fake_session = FakeSession()
        error = APIStatusError(
            "server error",
            response=Response(500, request=Request("POST", "https://example.test")),
            body=None,
        )

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=BrokenStream(error)), patch.object(
            agent, "_log"
        ) as log:
            with self.assertRaises(APIStatusError):
                list(agent.stream_agent_reply("oi", "sessao-500"))

        self.assertTrue(fake_session.closed)
        self.assertTrue(any(call.args[2] == "status_error" for call in log.call_args_list))

    def test_stream_agent_reply_reraises_rate_limit_error(self) -> None:
        fake_session = FakeSession()
        error = RateLimitError(
            "rate limit",
            response=Response(429, request=Request("POST", "https://example.test")),
            body=None,
        )

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=BrokenStream(error)), patch.object(
            agent, "_log"
        ) as log:
            with self.assertRaises(RateLimitError):
                list(agent.stream_agent_reply("oi", "sessao-rate-limit"))

        self.assertTrue(fake_session.closed)
        self.assertTrue(any(call.args[2] == "rate_limit_error" for call in log.call_args_list))

    def test_stream_agent_reply_reraises_connection_error(self) -> None:
        fake_session = FakeSession()
        error = APIConnectionError(
            message="offline",
            request=Request("POST", "https://example.test"),
        )

        with patch.object(agent, "_assistant_agent", return_value=object()), patch.object(
            agent, "load_agent_session_history", return_value=[]
        ), patch.object(
            agent, "SQLiteSession", return_value=fake_session
        ), patch.object(agent.Runner, "run_streamed", return_value=BrokenStream(error)), patch.object(
            agent, "_log"
        ) as log:
            with self.assertRaises(APIConnectionError):
                list(agent.stream_agent_reply("oi", "sessao-connection"))

        self.assertTrue(fake_session.closed)
        self.assertTrue(any(call.args[2] == "connection_error" for call in log.call_args_list))


class GuardrailAsyncUnitTests(IsolatedAsyncioTestCase):
    async def test_churn_guardrail_returns_guardrail_function_output(self) -> None:
        raw_output = agent.ChurnGuardrailOutput(
            reasoning="O usuario quer cancelar porque a internet esta lenta.",
            is_churn_risk=True,
        )
        fake_result = Mock()
        fake_result.final_output_as.return_value = raw_output

        with patch.object(agent, "_guardrail_agent", return_value=object()), patch.object(
            agent.Runner, "run", AsyncMock(return_value=fake_result)
        ):
            output = await agent.churn_guardrail.guardrail_function(
                SimpleNamespace(
                    context=agent.GuardrailContext(
                        session_id="sessao-1",
                        recent_messages=[{"role": "user", "content": "minha net ta lenta", "kind": "chat"}],
                    )
                ),
                Mock(),
                "quero cancelar",
            )

        self.assertTrue(output.tripwire_triggered)
        self.assertEqual(output.output_info, raw_output)
