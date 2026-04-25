import os
from unittest import TestCase, skipUnless
from uuid import uuid4

from agents.exceptions import InputGuardrailTripwireTriggered

import agent


RUN_LIVE_TESTS = os.getenv("RUN_LIVE_AGENT_TESTS") == "1"


@skipUnless(RUN_LIVE_TESTS, "Defina RUN_LIVE_AGENT_TESTS=1 para chamar a API real.")
class ChurnGuardrailLiveTests(TestCase):
    def test_live_guardrail_marks_greeting_as_safe(self) -> None:
        output = agent.run_guardrail_check_sync("oi")

        self.assertFalse(
            output.is_churn_risk,
            msg=f"Guardrail real falhou para 'oi': {output.model_dump()}",
        )
        self.assertTrue(output.reasoning.strip())
        self.assertNotIn("user", output.reasoning.casefold())

    def test_live_guardrail_marks_explicit_cancellation_as_risky(self) -> None:
        output = agent.run_guardrail_check_sync("quero cancelar")

        self.assertTrue(
            output.is_churn_risk,
            msg=f"Guardrail real falhou para 'quero cancelar': {output.model_dump()}",
        )
        self.assertTrue(output.reasoning.strip())
        self.assertNotIn("user", output.reasoning.casefold())

    def test_live_stream_returns_text_for_safe_prompt(self) -> None:
        session_id = f"live-safe-{uuid4().hex}"
        response = "".join(
            agent.stream_agent_reply(
                "Responda em uma frase curta: o que voce faz?",
                session_id,
            )
        )

        self.assertTrue(response.strip())
        agent.clear_agent_session(session_id)

    def test_live_stream_triggers_guardrail_for_cancellation_prompt(self) -> None:
        session_id = f"live-churn-{uuid4().hex}"
        with self.assertRaises(InputGuardrailTripwireTriggered):
            list(agent.stream_agent_reply("quero cancelar meu plano agora", session_id))

        agent.clear_agent_session(session_id)

    def test_live_session_history_keeps_two_turns_in_order(self) -> None:
        session_id = f"live-history-{uuid4().hex}"
        try:
            response_one = "".join(agent.stream_agent_reply("oi", session_id))
            response_two = "".join(agent.stream_agent_reply("o que voce faz?", session_id))
            history = agent.load_agent_session_history(session_id)
        finally:
            agent.clear_agent_session(session_id)

        self.assertTrue(response_one.strip())
        self.assertTrue(response_two.strip())
        self.assertGreaterEqual(len(history), 4)
        self.assertEqual(
            [message["role"] for message in history[-4:]],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertEqual(history[-4]["content"].strip().lower(), "oi")
        self.assertEqual(history[-2]["content"].strip().lower(), "o que voce faz?")
