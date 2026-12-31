"""Tests for per-turn message boxes in ``ConversationPane``."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from dearpyharness.app import HarnessGUI
from dearpyharness.conversation import ConversationPane


class ConversationPaneTests(unittest.TestCase):
    """Exercise dynamic per-turn message tracking and turn routing."""

    def test_spawns_separate_boxes_for_user_and_model_turns(self) -> None:
        """Spawn distinct boxes for user prompts and model responses."""
        pane = ConversationPane(pane_id="conv_test")

        user_box = pane.start_message("user", "hello")
        agent_box_1 = pane.start_message("agent")
        pane.append_to_current("hi ")
        pane.append_to_current("there")
        user_box_2 = pane.start_message("user", "next?")
        agent_box_2 = pane.start_message("agent", "sure")

        self.assertEqual(
            pane.messages,
            [
                ("user", "hello"),
                ("agent", "hi there"),
                ("user", "next?"),
                ("agent", "sure"),
            ],
        )
        self.assertEqual(len({user_box, agent_box_1, user_box_2, agent_box_2}), 4)

    def test_thinking_box_tracks_active_spinner_state(self) -> None:
        """Keep active spinner enabled until the next message box or finish."""
        pane = ConversationPane(pane_id="think_test")
        pane.start_message("thinking", "line 1\nline 2")
        self.assertTrue(pane._messages[0].is_active)

        pane.start_message("agent", "final")
        self.assertFalse(pane._messages[0].is_active)

    def test_harness_gui_routes_events_into_separate_turn_boxes(self) -> None:
        """Route connected, user, thinking/model, and next-turn events into separate boxes."""
        gui = HarnessGUI()
        try:
            with patch.object(gui._acp_worker, "send_prompt"):
                gui._events.put(("connected", "sess-1"))
                gui.process_events()

                gui._message_text = "First question"
                gui._on_send()
                gui._events.put(("thought_chunk", "plan"))
                gui._events.put(("agent_chunk", "First answer"))
                gui._events.put(("turn_finished", ""))
                gui.process_events()

                gui._message_text = "Second question"
                gui._on_send()
                gui._events.put(("agent_chunk", "Second answer"))
                gui._events.put(("turn_finished", ""))
                gui.process_events()

            self.assertEqual(
                gui._conversation.messages,
                [
                    ("system", "Connected to ACP session sess-1"),
                    ("user", "First question"),
                    ("thinking", "plan"),
                    ("agent", "First answer"),
                    ("user", "Second question"),
                    ("agent", "Second answer"),
                ],
            )
        finally:
            gui.close()


if __name__ == "__main__":
    unittest.main()
