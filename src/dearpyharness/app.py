"""Minimal Dear PyGui client for an ACP WebSocket endpoint."""

from __future__ import annotations

import asyncio
import os
import queue
import threading
from pathlib import Path
from typing import Any

import dearpygui.dearpygui as dpg
from acp import PROTOCOL_VERSION, Client, connect_to_agent
from acp.schema import AgentMessageChunk, TextContentBlock
from acp.ws import create_websocket_stream

_DEFAULT_ENDPOINT = "ws://127.0.0.1:8765/acp"
_FONT_PATH = Path(__file__).parent / "assets" / "fonts" / "NotoSans-Regular.ttf"


class _HarnessClient(Client):
    """Forward ACP agent text updates to the GUI event queue."""

    def __init__(self, events: queue.Queue[tuple[str, str]]) -> None:
        """Initialize the client update sink.

        Parameters
        ----------
        events : queue.Queue[tuple[str, str]]
            Thread-safe queue used to notify the GUI.
        """
        self._events = events

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        """Queue text chunks from the active ACP session.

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
            await connection.initialize(protocol_version=PROTOCOL_VERSION)
            session = await connection.new_session(cwd=os.getcwd())
            self._session_id = session.session_id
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
        self._transcript_wrap = 0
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
            dpg.add_text("Conversation")
            with dpg.child_window(
                tag="transcript_panel",
                width=-1,
                height=400,
                border=True,
                tracked=True,
                track_offset=1.0,
            ):
                dpg.add_text("", tag="transcript_text", label="", wrap=800)
            dpg.add_text("Message")
            dpg.add_input_text(
                label="",
                tag="message_input",
                hint="Type a message and press Enter",
                on_enter=True,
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
                dpg.add_text("Press Enter to send")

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
            elif event == "agent_chunk":
                if not self._agent_turn_open:
                    self._append("Agent: ")
                    self._agent_turn_open = True
                self._append(payload)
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
        """Append text to the read-only transcript.

        Parameters
        ----------
        text : str
            Text to append.
        """
        current = dpg.get_value("transcript_text")
        dpg.set_value("transcript_text", current + text)
        self._update_transcript_wrap()
        self._scroll_pending = True

    def scroll_transcript_to_bottom(self) -> None:
        """Scroll after transcript layout has updated for the current frame."""
        if self._scroll_pending:
            maximum = dpg.get_y_scroll_max("transcript_panel")
            dpg.set_y_scroll("transcript_panel", maximum, when=dpg.mvSetScrollFlags_Both)
            self._scroll_pending = False

    def _update_transcript_wrap(self) -> None:
        """Set transcript wrapping to the available panel width."""
        width = dpg.get_item_rect_size("transcript_panel")[0]
        if width <= 0:
            return
        wrap_width = max(120, int(width) - 24)
        if wrap_width != self._transcript_wrap:
            dpg.configure_item("transcript_text", wrap=wrap_width)
            self._transcript_wrap = wrap_width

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
