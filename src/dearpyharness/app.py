"""Minimal Dear PyGui client for an ACP WebSocket endpoint."""

from __future__ import annotations

import asyncio
import os
import queue
import re
import threading
from pathlib import Path
from typing import Any

import dearpygui.dearpygui as dpg
from acp import PROTOCOL_VERSION, Client, connect_to_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
)
from acp.ws import create_websocket_stream

_DEFAULT_ENDPOINT = "ws://127.0.0.1:8765/acp"
_FONT_PATH = Path(__file__).parent / "assets" / "fonts" / "NotoSans-Regular.ttf"


def _format_session_capabilities(agent_capabilities: AgentCapabilities | None) -> str:
    """Format the session capabilities advertised by an ACP agent.

    Parameters
    ----------
    agent_capabilities : AgentCapabilities | None
        Capabilities returned by the agent during initialization.

    Returns
    -------
    str
        Human-readable session capability summary.
    """
    session_capabilities = (
        agent_capabilities.session_capabilities if agent_capabilities is not None else None
    )
    if session_capabilities is None:
        return "No session capabilities advertised\nSystem prompt: not advertised"

    lines: list[str] = []
    system_prompt = session_capabilities.system_prompt
    if system_prompt is None:
        lines.append("System prompt: not advertised")
    else:
        modes = ["append"]
        if system_prompt.mode is not None and system_prompt.mode.override is not None:
            modes.append("override")
        lines.append(f"System prompt: {', '.join(modes)}")

    capability_labels = (
        ("list", "List sessions"),
        ("delete", "Delete sessions"),
        ("additional_directories", "Additional directories"),
        ("fork", "Fork sessions"),
        ("archive", "Archive sessions"),
        ("status", "Session status"),
        ("options", "Session options"),
        ("title", "Set session title"),
        ("resume", "Resume sessions"),
        ("close", "Close sessions"),
    )
    for attribute, label in capability_labels:
        if getattr(session_capabilities, attribute) is not None:
            lines.append(f"{label}: supported")

    return "\n".join(lines)


def _format_tool_update(update: ToolCallStart | ToolCallProgress, title: str, label: str) -> str:
    """Format a concise tool-call event for the transcript.

    Parameters
    ----------
    update : ToolCallStart | ToolCallProgress
        ACP tool-call update.
    title : str
        Human-readable tool-call title.
    label : str
        Event label to display.

    Returns
    -------
    str
        Formatted transcript line.
    """
    details = [title]
    if update.kind is not None:
        details.append(f"kind={update.kind}")
    if update.status is not None:
        details.append(f"status={update.status.replace('_', ' ')}")
    return f"[{label}: {'; '.join(details)}]"


class _HarnessClient(Client):
    """Forward ACP agent text and tool updates to the GUI event queue."""

    def __init__(self, events: queue.Queue[tuple[str, str]]) -> None:
        """Initialize the client update sink.

        Parameters
        ----------
        events : queue.Queue[tuple[str, str]]
            Thread-safe queue used to notify the GUI.
        """
        self._events = events
        self._tool_calls: dict[str, tuple[str, str]] = {}

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        """Queue text and tool-call updates from the active ACP session.

        Parameters
        ----------
        session_id : str
            ACP session identifier.
        update : Any
            ACP session update.
        **kwargs : Any
            Additional ACP fields.
        """
        if isinstance(update, AgentMessageChunk):
            text = getattr(update.content, "text", None)
            if text:
                self._events.put(("agent_chunk", text))
        elif isinstance(update, ToolCallStart):
            line = _format_tool_update(update, update.title, "Tool call")
            self._tool_calls[update.tool_call_id] = (update.title, line)
            self._events.put(("tool_call", line))
        elif isinstance(update, ToolCallProgress):
            previous_title, previous_line = self._tool_calls.get(
                update.tool_call_id, (update.name or update.tool_call_id, "")
            )
            title = (
                update.title
                or previous_title
                or update.name
                or update.tool_call_id
            )
            line = _format_tool_update(update, title, "Tool update")
            if line != previous_line:
                self._events.put(("tool_call_update", line))
            if update.status in ("completed", "failed"):
                self._tool_calls.pop(update.tool_call_id, None)
            else:
                self._tool_calls[update.tool_call_id] = (title, line)


class _ACPClientWorker:
    """Own the asyncio ACP client on a background thread."""

    def __init__(self, events: queue.Queue[tuple[str, str]]) -> None:
        """Start the worker event loop.

        Parameters
        ----------
        events : queue.Queue[tuple[str, str]]
            Thread-safe queue used to notify the GUI.
        """
        self._events = events
        self._loop: asyncio.AbstractEventLoop | None = None
        self._disconnect_event: asyncio.Event | None = None
        self._connect_task: asyncio.Task[Any] | None = None
        self._prompt_tasks: set[asyncio.Task[Any]] = set()
        self._connection: Any | None = None
        self._session_id: str | None = None
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="ACP client", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("ACP client event loop did not start")

    def connect(self, endpoint: str, token: str) -> None:
        """Connect to an ACP WebSocket endpoint.

        Parameters
        ----------
        endpoint : str
            ACP WebSocket URL.
        token : str
            Optional bearer token for the endpoint.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._connect(endpoint, token), self._loop)

    def disconnect(self) -> None:
        """Request disconnect from the active ACP session."""
        if self._loop is not None and self._disconnect_event is not None:
            self._loop.call_soon_threadsafe(self._disconnect_event.set)

    def send_prompt(self, text: str) -> None:
        """Send a text prompt to the active session.

        Parameters
        ----------
        text : str
            User message to send.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._send_prompt(text), self._loop)

    def close(self) -> None:
        """Stop the ACP connection and worker thread."""
        if self._loop is None or not self._loop.is_running():
            return
        shutdown = asyncio.run_coroutine_threadsafe(self._shutdown(), self._loop)
        try:
            shutdown.result(timeout=8)
        except TimeoutError:
            shutdown.cancel()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def _run_loop(self) -> None:
        """Run the worker's asyncio event loop."""
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._disconnect_event = asyncio.Event()
        self._ready.set()
        loop.run_forever()

        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        loop.close()

    async def _connect(self, endpoint: str, token: str) -> None:
        """Initialize an ACP connection and wait for disconnect.

        Parameters
        ----------
        endpoint : str
            ACP WebSocket URL.
        token : str
            Optional bearer token for the endpoint.
        """
        self._connect_task = asyncio.current_task()
        if self._disconnect_event is None:
            self._events.put(("error", "ACP worker is not ready"))
            return
        self._disconnect_event.clear()
        transport: Any | None = None
        connection: Any | None = None
        try:
            headers = {"Authorization": f"Bearer {token}"} if token else None
            transport = await create_websocket_stream(endpoint, headers=headers)
            connection = connect_to_agent(_HarnessClient(self._events), transport)
            self._connection = connection
            initialized = await connection.initialize(protocol_version=PROTOCOL_VERSION)
            session = await connection.new_session(cwd=os.getcwd())
            self._session_id = session.session_id
            self._events.put(
                (
                    "session_capabilities",
                    _format_session_capabilities(initialized.agent_capabilities),
                )
            )
            self._events.put(("connected", session.session_id))
            await self._disconnect_event.wait()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("error", f"Connection failed: {exc}"))
        finally:
            self._connection = None
            self._session_id = None
            if connection is not None:
                try:
                    await connection.close()
                except Exception as exc:
                    self._events.put(("error", f"Disconnect failed: {exc}"))
            elif transport is not None:
                await transport.close()
            self._events.put(("disconnected", ""))
            self._connect_task = None

    async def _send_prompt(self, text: str) -> None:
        """Send a prompt and report when the turn completes.

        Parameters
        ----------
        text : str
            User message to send.
        """
        task = asyncio.current_task()
        if task is not None:
            self._prompt_tasks.add(task)
        try:
            if self._connection is None or self._session_id is None:
                self._events.put(("error", "Not connected"))
                return
            await self._connection.prompt(
                session_id=self._session_id,
                prompt=[TextContentBlock(text=text)],
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("error", f"Prompt failed: {exc}"))
        finally:
            if task is not None:
                self._prompt_tasks.discard(task)
            self._events.put(("turn_finished", ""))

    async def _shutdown(self) -> None:
        """Cancel active prompts and close the active connection."""
        for task in tuple(self._prompt_tasks):
            task.cancel()
        if self._prompt_tasks:
            await asyncio.gather(*self._prompt_tasks, return_exceptions=True)
        if self._disconnect_event is not None:
            self._disconnect_event.set()
        task = self._connect_task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=5)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


class HarnessGUI:
    """Build and run the Dear PyGui ACP chat window."""

    def __init__(self) -> None:
        """Initialize GUI state and the ACP worker."""
        self._events: queue.Queue[tuple[str, str]] = queue.Queue()
        self._worker = _ACPClientWorker(self._events)
        self._connecting = False
        self._connected = False
        self._sending = False
        self._agent_turn_open = False
        self._transcript_raw = ""
        self._transcript_wrap = 0
        self._transcript_dirty = True
        self._scroll_pending = False

    def build(self) -> None:
        """Create the chat interface widgets."""
        with dpg.window(label="DearPyHarness", tag="main_window", width=900, height=680):
            dpg.add_text("ACP CHAT", bullet=True)
            dpg.add_separator()
            dpg.add_text("ACP endpoint")
            dpg.add_input_text(
                label="",
                tag="endpoint",
                default_value=_DEFAULT_ENDPOINT,
                width=-1,
            )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Connect", tag="connect_button", callback=self._on_connect)
                dpg.add_button(
                    label="Disconnect",
                    tag="disconnect_button",
                    callback=self._on_disconnect,
                    enabled=False,
                )
            dpg.add_text("Bearer token (optional)")
            dpg.add_input_text(
                label="",
                tag="token",
                password=True,
                width=-1,
            )
            dpg.add_text("Disconnected", tag="connection_status")
            with dpg.collapsing_header(label="Session capabilities", default_open=False):
                dpg.add_text(
                    "Unknown",
                    tag="session_capabilities_text",
                    wrap=840,
                )
            dpg.add_text("Conversation")
            with dpg.child_window(
                tag="transcript_panel",
                width=-1,
                height=400,
                border=True,
            ):
                dpg.add_input_text(
                    label="",
                    tag="transcript_text",
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=400,
                )
            with dpg.theme() as transcript_theme:
                with dpg.theme_component(dpg.mvInputText):
                    dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (0, 0, 0, 0))
                    dpg.add_theme_color(dpg.mvThemeCol_Border, (0, 0, 0, 0))
                    dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0)
            dpg.bind_item_theme("transcript_text", transcript_theme)
            with dpg.item_handler_registry(tag="transcript_resize_handler"):
                dpg.add_item_resize_handler(callback=self._on_transcript_resize)
            dpg.bind_item_handler_registry("transcript_panel", "transcript_resize_handler")
            dpg.add_text("Message")
            dpg.add_input_text(
                label="",
                tag="message_input",
                multiline=True,
                height=92,
                on_enter=True,
                ctrl_enter_for_new_line=True,
                callback=self._on_send,
                width=-1,
                enabled=False,
            )
            with dpg.group(horizontal=True):
                dpg.add_button(
                    label="Send",
                    tag="send_button",
                    callback=self._on_send,
                    enabled=False,
                )
                dpg.add_text("Enter sends; Ctrl+Enter adds a line")

    def process_events(self) -> None:
        """Apply worker events to the Dear PyGui widgets."""
        focus_message = False
        while True:
            try:
                event, payload = self._events.get_nowait()
            except queue.Empty:
                break

            if event == "connected":
                self._connecting = False
                self._connected = True
                dpg.set_value("connection_status", f"Connected · session {payload}")
                self._append(f"Connected to ACP session {payload}\n\n")
                focus_message = True
            elif event == "session_capabilities":
                dpg.set_value("session_capabilities_text", payload)
            elif event == "agent_chunk":
                if not self._agent_turn_open:
                    self._append("Agent: ")
                    self._agent_turn_open = True
                self._append(payload)
            elif event in ("tool_call", "tool_call_update"):
                self._append(f"{payload}\n")
            elif event == "error":
                dpg.set_value("connection_status", "Connection error")
                self._append(f"\n[Error] {payload}\n")
            elif event == "turn_finished":
                if self._agent_turn_open:
                    self._append("\n\n")
                self._agent_turn_open = False
                self._sending = False
                focus_message = True
            elif event == "disconnected":
                if self._agent_turn_open:
                    self._append("\n\n")
                self._connecting = False
                self._connected = False
                self._sending = False
                self._agent_turn_open = False
                dpg.set_value("connection_status", "Disconnected")
                dpg.set_value("session_capabilities_text", "Unknown")

        self._update_controls()
        self._update_transcript_wrap()
        if focus_message and self._connected:
            dpg.focus_item("message_input")

    def close(self) -> None:
        """Disconnect the ACP client and stop its worker."""
        self._worker.close()

    def _on_connect(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Start connecting to the entered ACP endpoint.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Optional callback data.
        """
        endpoint = dpg.get_value("endpoint").strip()
        token = dpg.get_value("token").strip()
        if not endpoint:
            dpg.set_value("connection_status", "Enter an ACP WebSocket URL")
            return
        self._connecting = True
        dpg.set_value("connection_status", "Connecting...")
        dpg.set_value("session_capabilities_text", "Unknown")
        self._update_controls()
        self._worker.connect(endpoint, token)

    def _on_disconnect(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Request disconnection from the ACP endpoint.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Optional callback data.
        """
        if self._connecting or self._connected:
            dpg.set_value("connection_status", "Disconnecting...")
            self._worker.disconnect()

    def _on_send(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Send the entered chat message.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Optional callback data.
        """
        if not self._connected or self._sending:
            return
        text = dpg.get_value("message_input")
        if not text.strip():
            return
        self._sending = True
        self._agent_turn_open = True
        dpg.set_value("message_input", "")
        self._append(f"You: {text}\n\nAgent: ")
        self._update_controls()
        self._worker.send_prompt(text)

    def _append(self, text: str) -> None:
        """Append text to the raw transcript buffer.

        Parameters
        ----------
        text : str
            Text to append.
        """
        self._transcript_raw += text
        self._transcript_dirty = True
        self._scroll_pending = True

    def scroll_transcript_to_bottom(self) -> None:
        """Scroll after transcript layout has updated for the current frame."""
        if self._scroll_pending:
            maximum = dpg.get_y_scroll_max("transcript_panel")
            dpg.set_y_scroll("transcript_panel", maximum, when=dpg.mvSetScrollFlags_Both)
            self._scroll_pending = False

    def _update_transcript_wrap(self) -> None:
        """Reflow the selectable transcript to its current pixel width."""
        width = dpg.get_item_rect_size("transcript_text")[0]
        if width <= 0 or not self._transcript_raw:
            return
        wrap_width = max(120, int(width) - 12)
        if wrap_width == self._transcript_wrap and not self._transcript_dirty:
            return

        wrapped = self._wrap_transcript(self._transcript_raw, wrap_width)
        dpg.set_value("transcript_text", wrapped)
        line_height = dpg.get_text_size("Ag", font="app_font")[1]
        line_count = wrapped.count("\n") + 1
        dpg.configure_item(
            "transcript_text",
            height=max(400, int(line_height * line_count + 12)),
        )
        self._transcript_wrap = wrap_width
        self._transcript_dirty = False

    def _wrap_transcript(self, text: str, max_width: int) -> str:
        """Insert display line breaks using the active font's pixel metrics.

        Parameters
        ----------
        text : str
            Original transcript text.
        max_width : int
            Maximum line width in pixels.

        Returns
        -------
        str
            Transcript wrapped at word boundaries.
        """
        wrapped_lines: list[str] = []
        for paragraph in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            if not paragraph:
                wrapped_lines.append("")
                continue

            indent = paragraph[: len(paragraph) - len(paragraph.lstrip(" \t"))]
            current_line = ""
            for token in re.findall(r"\s+|\S+", paragraph):
                candidate = current_line + token
                line_width = dpg.get_text_size(candidate, font="app_font")[0]
                if current_line.strip() and not token.isspace() and line_width > max_width:
                    wrapped_lines.append(current_line.rstrip())
                    current_line = indent + token.lstrip()
                else:
                    current_line = candidate
            wrapped_lines.append(current_line)

        return "\n".join(wrapped_lines)

    def _on_transcript_resize(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Mark the transcript for reflow after its panel resizes.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Resize event data.
        user_data : Any
            Optional callback data.
        """
        self._transcript_dirty = True

    def _update_controls(self) -> None:
        """Enable controls according to connection and prompt state."""
        active = self._connecting or self._connected
        can_send = self._connected and not self._sending
        dpg.configure_item("connect_button", enabled=not active)
        dpg.configure_item("disconnect_button", enabled=active)
        dpg.configure_item("endpoint", enabled=not active)
        dpg.configure_item("token", enabled=not active)
        dpg.configure_item("message_input", enabled=can_send)
        dpg.configure_item("send_button", enabled=can_send)


def main() -> int:
    """Launch the Dear PyGui ACP chat client.

    Returns
    -------
    int
        Process exit status.
    """
    dpg.create_context()
    gui: HarnessGUI | None = None
    try:
        dpg.configure_app(manual_callback_management=True)
        with dpg.font_registry() as font_registry:
            app_font = dpg.add_font(
                str(_FONT_PATH),
                16,
                tag="app_font",
                parent=font_registry,
            )
        dpg.bind_font(app_font)
        gui = HarnessGUI()
        gui.build()
        dpg.create_viewport(title="DearPyHarness", width=960, height=720)
        dpg.setup_dearpygui()
        dpg.show_viewport()
        while dpg.is_dearpygui_running():
            callbacks = dpg.get_callback_queue()
            if callbacks:
                dpg.run_callbacks(callbacks)
            gui.process_events()
            dpg.render_dearpygui_frame()
            gui.scroll_transcript_to_bottom()
    finally:
        if gui is not None:
            gui.close()
        dpg.destroy_context()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
