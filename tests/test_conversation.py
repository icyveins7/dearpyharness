"""Tests for per-turn message boxes in ``ConversationPane``."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import dearpygui.dearpygui as dpg

from dearpyharness.app import HarnessGUI
from dearpyharness.conversation import ConversationPane


class ConversationPaneTests(unittest.TestCase):
    """Exercise dynamic per-turn widget creation and turn routing."""

    def setUp(self) -> None:
        """Create an isolated Dear PyGui context for each test."""
        dpg.create_context()

    def tearDown(self) -> None:
        """Destroy the Dear PyGui context."""
        dpg.destroy_context()

    def test_spawns_separate_boxes_for_user_and_model_turns(self) -> None:
        """Spawn distinct boxes for user prompts and model responses."""
        window = dpg.add_window(label="Test", width=600, height=400)
        pane = ConversationPane(tag_prefix="conv_test")
        pane.build(parent=window, height=-1)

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
        for box in (user_box, agent_box_1, user_box_2, agent_box_2):
            self.assertTrue(dpg.does_item_exist(box))

    def test_thinking_box_uses_collapsed_header_by_default(self) -> None:
        """Create thinking boxes with a collapsing header that starts collapsed."""
        window = dpg.add_window(label="Test", width=600, height=400)
        pane = ConversationPane(tag_prefix="think_test")
        pane.build(parent=window, height=-1)

        box = pane.start_message("thinking", "line 1\nline 2")
        self.assertTrue(dpg.does_item_exist(box))
        self.assertTrue(dpg.does_item_exist("think_test_msg_0_header"))
        self.assertFalse(dpg.get_value("think_test_msg_0_header"))
        self.assertTrue(dpg.get_item_configuration("think_test_msg_0_spinner")["show"])

        pane.start_message("agent", "final")
        self.assertFalse(dpg.get_item_configuration("think_test_msg_0_spinner")["show"])

    def test_harness_gui_routes_events_into_separate_turn_boxes(self) -> None:
        """Route connected, user, thinking/model, and next-turn events into separate boxes."""
        gui = HarnessGUI()
        try:
            gui.build()
            with patch.object(gui._acp_worker, "send_prompt"):
                gui._events.put(("connected", "sess-1"))
                gui.process_events()

                dpg.set_value("message_input", "First question")
                gui._on_send(None, None, None)
                gui._events.put(("thought_chunk", "plan"))
                gui._events.put(("agent_chunk", "First answer"))
                gui._events.put(("turn_finished", ""))
                gui.process_events()

                dpg.set_value("message_input", "Second question")
                gui._on_send(None, None, None)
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
