"""Unit tests for ACP model extraction and update handling."""

from __future__ import annotations

import queue
import unittest
from typing import Any

from acp.schema import (
    AgentThoughtChunk,
    ConfigOptionUpdate,
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
    TextContentBlock,
)

from dearpyharness.app import (
    _HarnessClient,
    _extract_acp_model,
    _extract_acp_model_info,
    _extract_acp_thought_info,
)


class ACPModelTests(unittest.TestCase):
    """Exercise ACP model extraction from session config options."""

    def test_extracts_labeled_model_from_flat_options(self) -> None:
        """Return display name and model identifier when both are present."""
        options = [
            SessionConfigOptionSelect(
                id="mode",
                name="Session Mode",
                category="mode",
                current_value="accept-edits",
                options=[SessionConfigSelectOption(value="accept-edits", name="Code")],
            ),
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                current_value="gpt-6-luna-medium",
                options=[SessionConfigSelectOption(value="gpt-6-luna-medium", name="GPT-6 Luna")],
            ),
        ]
        self.assertEqual(_extract_acp_model(options), "GPT-6 Luna")

    def test_extracts_model_from_grouped_options_and_id_fallback(self) -> None:
        """Support grouped select options and ``id='model'`` without category."""
        options = [
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                current_value="gemini-4-hydrogen",
                options=[
                    SessionConfigSelectGroup(
                        group="gemini",
                        name="Gemini",
                        options=[
                            SessionConfigSelectOption(
                                value="gemini-4-hydrogen",
                                name="gemini-4-hydrogen",
                            )
                        ],
                    )
                ],
            )
        ]
        self.assertEqual(_extract_acp_model(options), "gemini-4-hydrogen")

    def test_returns_none_when_no_model_option_exists(self) -> None:
        """Return ``None`` when config options are missing or omit model."""
        self.assertIsNone(_extract_acp_model(None))
        self.assertIsNone(_extract_acp_model([]))


class HarnessClientModelUpdateTests(unittest.IsolatedAsyncioTestCase):
    """Exercise ``ConfigOptionUpdate`` handling in ``_HarnessClient``."""

    async def test_config_option_update_emits_acp_model(self) -> None:
        """Queue an ``acp_model`` event when ACP sends a config option update."""
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        client = _HarnessClient(events)
        update = ConfigOptionUpdate(
            config_options=[
                SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    category="model",
                    current_value="gpt-6-sol-medium",
                    options=[
                        SessionConfigSelectOption(value="gpt-6-sol-medium", name="GPT-6 Sol")
                    ],
                )
            ]
        )
        await client.session_update("sess-1", update)
        self.assertEqual(events.get_nowait(), ("acp_model", "GPT-6 Sol"))
        self.assertEqual(
            events.get_nowait(),
            (
                "acp_model_options",
                {
                    "config_id": "model",
                    "current_value": "gpt-6-sol-medium",
                    "current_label": "GPT-6 Sol",
                    "options": [("gpt-6-sol-medium", "GPT-6 Sol")],
                },
            ),
        )

    def test_extract_acp_model_info_lists_all_options(self) -> None:
        """Return ``config_id``, active selection, and full option list."""
        options = [
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                current_value="m1",
                options=[
                    SessionConfigSelectOption(value="m1", name="Model One"),
                    SessionConfigSelectOption(value="m2", name="Model Two"),
                ],
            )
        ]
        info = _extract_acp_model_info(options)
        self.assertEqual(
            info,
            {
                "config_id": "model",
                "current_value": "m1",
                "current_label": "Model One",
                "options": [("m1", "Model One"), ("m2", "Model Two")],
            },
        )

    def test_extract_acp_model_info_disambiguates_duplicate_names(self) -> None:
        """Include option IDs only when multiple options share the same name."""
        options = [
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                current_value="m1-fast",
                options=[
                    SessionConfigSelectOption(value="m1-fast", name="Shared"),
                    SessionConfigSelectOption(value="m1-full", name="Shared"),
                ],
            )
        ]
        self.assertEqual(
            _extract_acp_model_info(options),
            {
                "config_id": "model",
                "current_value": "m1-fast",
                "current_label": "Shared (m1-fast)",
                "options": [("m1-fast", "Shared (m1-fast)"), ("m1-full", "Shared (m1-full)")],
            },
        )

    def test_extract_acp_thought_info_lists_levels(self) -> None:
        """Extract ``thought_level`` options with clean casing labels."""
        options = [
            SessionConfigOptionSelect(
                id="thought_level",
                name="Thinking",
                category="thought_level",
                current_value="none",
                options=[
                    SessionConfigSelectOption(value="none", name="None"),
                    SessionConfigSelectOption(value="high", name="High"),
                ],
            )
        ]
        self.assertEqual(
            _extract_acp_thought_info(options),
            {
                "config_id": "thought_level",
                "current_value": "none",
                "current_label": "None",
                "options": [("none", "None"), ("high", "High")],
            },
        )

    async def test_thought_chunk_emits_thought_event(self) -> None:
        """Queue a ``thought_chunk`` event when ACP sends ``AgentThoughtChunk``."""
        events: queue.Queue[tuple[str, Any]] = queue.Queue()
        client = _HarnessClient(events)
        update = AgentThoughtChunk(content=TextContentBlock(text="planning step"))
        await client.session_update("sess-1", update)
        self.assertEqual(events.get_nowait(), ("thought_chunk", "planning step"))


if __name__ == "__main__":
    unittest.main()
