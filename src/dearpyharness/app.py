"""Minimal Dear PyGui client for ACP WebSocket and OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import base64
import json
import queue
import threading
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import dearpygui.dearpygui as dpg
from acp import PROTOCOL_VERSION, Client, connect_to_agent
from acp.schema import (
    AllowedOutcome,
    AgentCapabilities,
    AgentMessageChunk,
    AgentThoughtChunk,
    ConfigOptionUpdate,
    DeniedOutcome,
    PermissionOption,
    RequestPermissionResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)
from acp.ws import create_websocket_stream
from openai import AsyncOpenAI

from dearpyharness.conversation import ConversationPane

_MODE_ACP = "ACP"
_MODE_OPENAI = "OpenAI-compatible"
_DEFAULT_ENDPOINT = "ws://127.0.0.1:8765/acp"
_DEFAULT_OPENAI_ENDPOINT = "http://127.0.0.1:11434/v1"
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


def _extract_acp_select_info(
    config_options: list[Any] | None,
    category: str,
    fallback_id: str | None = None,
) -> dict[str, Any] | None:
    """Extract active selection and options for an ACP select config option.

    Parameters
    ----------
    config_options : list[Any] | None
        Configuration options returned by ``session/new`` or ``config_option_update``.
    category : str
        ACP config option category to match.
    fallback_id : str | None, optional
        Fallback option ``id`` to match if ``category`` is omitted.

    Returns
    -------
    dict[str, Any] | None
        Mapping with ``config_id``, ``current_value``, ``current_label``, and
        ``options`` (list of ``(value, label)`` pairs), or ``None`` if absent.
    """
    if not config_options:
        return None

    select_options = [
        option for option in config_options if isinstance(option, SessionConfigOptionSelect)
    ]
    matched = next(
        (option for option in select_options if option.category == category),
        None,
    )
    if matched is None and fallback_id is not None:
        matched = next(
            (option for option in select_options if option.id == fallback_id),
            None,
        )
    if matched is None or not matched.current_value:
        return None

    current_value = matched.current_value
    choices = []
    for item in matched.options:
        if isinstance(item, SessionConfigSelectGroup):
            choices.extend(item.options)
        else:
            choices.append(item)

    name_counts: dict[str, int] = {}
    for choice in choices:
        if choice.name:
            name_counts[choice.name] = name_counts.get(choice.name, 0) + 1

    options: list[tuple[str, str]] = []
    current_label = current_value
    for choice in choices:
        if choice.name and name_counts.get(choice.name, 0) == 1:
            label = choice.name
        elif choice.name and choice.name.casefold() != choice.value.casefold():
            label = f"{choice.name} ({choice.value})"
        else:
            label = choice.name or choice.value
        options.append((choice.value, label))
        if choice.value == current_value:
            current_label = label

    return {
        "config_id": matched.id,
        "current_value": current_value,
        "current_label": current_label,
        "options": options,
    }


def _extract_acp_model_info(config_options: list[Any] | None) -> dict[str, Any] | None:
    """Extract the active model and available model options from ACP config options.

    Parameters
    ----------
    config_options : list[Any] | None
        Configuration options returned by ``session/new`` or ``config_option_update``.

    Returns
    -------
    dict[str, Any] | None
        Mapping with ``config_id``, ``current_value``, ``current_label``, and
        ``options`` (list of ``(value, label)`` pairs), or ``None`` if not advertised.
    """
    return _extract_acp_select_info(config_options, "model", "model")


def _extract_acp_thought_info(config_options: list[Any] | None) -> dict[str, Any] | None:
    """Extract the active thinking level and options from ACP config options.

    Parameters
    ----------
    config_options : list[Any] | None
        Configuration options returned by ``session/new`` or ``config_option_update``.

    Returns
    -------
    dict[str, Any] | None
        Mapping with ``config_id``, ``current_value``, ``current_label``, and
        ``options`` (list of ``(value, label)`` pairs), or ``None`` if not advertised.
    """
    return _extract_acp_select_info(config_options, "thought_level", "thought_level")


def _extract_acp_model(config_options: list[Any] | None) -> str | None:
    """Extract the active model label from ACP session config options.

    Parameters
    ----------
    config_options : list[Any] | None
        Configuration options returned by ``session/new`` or ``config_option_update``.

    Returns
    -------
    str | None
        Human-readable active model label, or ``None`` if not advertised.
    """
    info = _extract_acp_model_info(config_options)
    return info["current_label"] if info is not None else None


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


def _extract_tool_command(tool_call: dict[str, Any]) -> str | None:
    """Extract the executable command from ACP tool-call data."""
    raw_input = tool_call.get("rawInput")
    if isinstance(raw_input, dict) and isinstance(raw_input.get("command"), str):
        return raw_input["command"]
    if isinstance(raw_input, str):
        return raw_input
    metadata = tool_call.get("_meta", {})
    if isinstance(metadata, dict) and isinstance(
        metadata.get("cognition.ai/editableCommand"), str
    ):
        return metadata["cognition.ai/editableCommand"]
    for item in tool_call.get("content") or []:
        content = item.get("content", {})
        if isinstance(content, dict):
            if isinstance(content.get("text"), str):
                return content["text"]
            resource = content.get("resource", {})
            if isinstance(resource, dict) and isinstance(resource.get("text"), str):
                return resource["text"]
    return None


class _HarnessClient(Client):
    """Forward ACP agent text and tool updates to the GUI event queue."""

    def __init__(self, events: queue.Queue[tuple[str, Any]]) -> None:
        """Initialize the client update sink.

        Parameters
        ----------
        events : queue.Queue[tuple[str, Any]]
            Thread-safe queue used to notify the GUI.
        """
        self._events = events
        self._tool_calls: dict[str, dict[str, Any]] = {}
        self._tool_call_lines: dict[str, str] = {}
        self._loop = asyncio.get_running_loop()
        self._pending_permissions: dict[str, asyncio.Future[RequestPermissionResponse]] = {}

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
        elif isinstance(update, AgentThoughtChunk):
            text = getattr(update.content, "text", None)
            if text:
                self._events.put(("thought_chunk", text))
        elif isinstance(update, ConfigOptionUpdate):
            info = _extract_acp_model_info(update.config_options)
            if info is not None:
                self._events.put(("acp_model", info["current_label"]))
                self._events.put(("acp_model_options", info))
            thought_info = _extract_acp_thought_info(update.config_options)
            if thought_info is not None:
                self._events.put(("acp_thought_options", thought_info))
        elif isinstance(update, ToolCallStart):
            line = _format_tool_update(update, update.title, "Tool call")
            details = update.model_dump(mode="json", by_alias=True, exclude_none=True)
            details.pop("sessionUpdate", None)
            self._tool_calls[update.tool_call_id] = details
            self._tool_call_lines[update.tool_call_id] = line
            self._events.put(("tool_call", line))
        elif isinstance(update, ToolCallProgress):
            details = self._tool_calls.setdefault(
                update.tool_call_id, {"toolCallId": update.tool_call_id}
            )
            update_title = update.title
            if update_title == update.tool_call_id:
                update_title = None
            title = (
                update_title
                or details.get("title")
                or update.name
                or details.get("name")
                or update.tool_call_id
            )
            line = _format_tool_update(update, title, "Tool update")
            if line != self._tool_call_lines.get(update.tool_call_id):
                self._events.put(("tool_call_update", line))
            updates = update.model_dump(mode="json", by_alias=True, exclude_none=True)
            updates.pop("sessionUpdate", None)
            if updates.get("title") == update.tool_call_id and details.get("title") not in (
                None,
                update.tool_call_id,
            ):
                updates.pop("title")
            details.update(updates)
            if update.status in ("completed", "failed"):
                self._tool_calls.pop(update.tool_call_id, None)
                self._tool_call_lines.pop(update.tool_call_id, None)
            else:
                self._tool_call_lines[update.tool_call_id] = line

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        """Ask the GUI user to choose an ACP permission option.

        Parameters
        ----------
        session_id : str
            ACP session requesting permission.
        tool_call : ToolCallUpdate
            Tool call requiring approval.
        options : list[PermissionOption]
            Choices provided by the agent.
        **kwargs : Any
            Additional ACP fields.

        Returns
        -------
        RequestPermissionResponse
            The user's selected option or cancellation.
        """
        request_id = uuid.uuid4().hex
        future = self._loop.create_future()
        self._pending_permissions[request_id] = future
        tool_details = tool_call.model_dump(mode="json", by_alias=True, exclude_none=True)
        start_details = self._tool_calls.get(tool_call.tool_call_id, {})
        self._events.put(
            (
                "permission_request",
                {
                    "request_id": request_id,
                    "tool_call": tool_details,
                    "command": _extract_tool_command(tool_details)
                    or _extract_tool_command(start_details),
                    "options": [
                        option.model_dump(mode="json", by_alias=True, exclude_none=True)
                        for option in options
                    ],
                },
            )
        )
        try:
            return await future
        finally:
            self._pending_permissions.pop(request_id, None)

    def resolve_permission(self, request_id: str, option_id: str | None) -> None:
        """Resolve a pending ACP permission request on the worker loop."""
        future = self._pending_permissions.get(request_id)
        if future is None or future.done():
            return
        if option_id is None:
            response = RequestPermissionResponse(outcome=DeniedOutcome())
        else:
            response = RequestPermissionResponse(outcome=AllowedOutcome(option_id=option_id))
        future.set_result(response)

    def cancel_pending_permissions(self) -> None:
        """Cancel permission callbacks when the ACP connection closes."""
        for future in self._pending_permissions.values():
            if not future.done():
                future.cancel()


class _ACPClientWorker:
    """Own the asyncio ACP client on a background thread."""

    def __init__(self, events: queue.Queue[tuple[str, Any]]) -> None:
        """Start the worker event loop.

        Parameters
        ----------
        events : queue.Queue[tuple[str, Any]]
            Thread-safe queue used to notify the GUI.
        """
        self._events = events
        self._loop: asyncio.AbstractEventLoop | None = None
        self._disconnect_event: asyncio.Event | None = None
        self._connect_task: asyncio.Task[Any] | None = None
        self._prompt_tasks: set[asyncio.Task[Any]] = set()
        self._connection: Any | None = None
        self._client: _HarnessClient | None = None
        self._session_id: str | None = None
        self._workspace_id: str | None = None
        self._workspace_max_upload_bytes = 0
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

    def upload_workspace_file(self, file_path: str) -> None:
        """Upload a local file into the active workspace.

        Parameters
        ----------
        file_path : str
            Local path selected by the user.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._upload_workspace_file(file_path), self._loop)

    def delete_workspace_file(self, name: str) -> None:
        """Delete a file from the active workspace.

        Parameters
        ----------
        name : str
            Workspace file name.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._delete_workspace_file(name), self._loop)

    def set_model(self, config_id: str, value: str) -> None:
        """Switch the active ACP session model.

        Parameters
        ----------
        config_id : str
            ACP configuration option identifier.
        value : str
            Target model identifier.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._set_model(config_id, value), self._loop)

    def respond_to_permission(self, request_id: str, option_id: str | None) -> None:
        """Send a GUI permission decision to the ACP worker loop."""
        client = self._client
        if self._loop is not None and self._loop.is_running() and client is not None:
            self._loop.call_soon_threadsafe(client.resolve_permission, request_id, option_id)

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
            self._client = _HarnessClient(self._events)
            connection = connect_to_agent(self._client, transport)
            self._connection = connection
            initialized = await connection.initialize(protocol_version=PROTOCOL_VERSION)
            workspace = await connection.ext_method("dearpyharness/workspace/new", {})
            required_workspace_fields = ("path", "workspace_id", "max_upload_bytes")
            if not isinstance(workspace, dict) or not all(
                field in workspace for field in required_workspace_fields
            ):
                raise RuntimeError(
                    "The bridge is outdated: workspace/new must return path, workspace_id, "
                    "and max_upload_bytes. Restart it using the current DearPyHarness code."
                )
            workspace_path = workspace["path"]
            self._workspace_id = workspace["workspace_id"]
            self._workspace_max_upload_bytes = workspace["max_upload_bytes"]
            self._events.put(
                (
                    "workspace",
                    {
                        "path": workspace_path,
                        "max_upload_bytes": self._workspace_max_upload_bytes,
                    },
                )
            )
            session = await connection.new_session(cwd=workspace_path)
            self._session_id = session.session_id
            info = _extract_acp_model_info(session.config_options)
            self._events.put(("acp_model", info["current_label"] if info is not None else "unknown"))
            if info is not None:
                self._events.put(("acp_model_options", info))
            thought_info = _extract_acp_thought_info(session.config_options)
            if thought_info is not None:
                self._events.put(("acp_thought_options", thought_info))
            await self._refresh_workspace_files()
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
            if self._client is not None:
                self._client.cancel_pending_permissions()
            self._connection = None
            self._client = None
            self._session_id = None
            self._workspace_id = None
            self._workspace_max_upload_bytes = 0
            if connection is not None:
                try:
                    await connection.close()
                except Exception as exc:
                    self._events.put(("error", f"Disconnect failed: {exc}"))
            elif transport is not None:
                await transport.close()
            self._events.put(("disconnected", ""))
            self._connect_task = None

    async def _refresh_workspace_files(self) -> None:
        """Fetch the active workspace file list and queue it for the GUI."""
        if self._connection is None or self._workspace_id is None:
            raise RuntimeError("Not connected to a workspace")
        response = await self._connection.ext_method(
            "dearpyharness/workspace/list",
            {"workspace_id": self._workspace_id},
        )
        self._events.put(("workspace_files", response["files"]))

    async def _upload_workspace_file(self, file_path: str) -> None:
        """Read and upload a local file into the active workspace.

        Parameters
        ----------
        file_path : str
            Local path selected by the user.
        """
        try:
            if self._connection is None or self._workspace_id is None:
                raise RuntimeError("Not connected to a workspace")
            source = Path(file_path)
            if source.stat().st_size > self._workspace_max_upload_bytes:
                raise ValueError(
                    f"File exceeds the {self._workspace_max_upload_bytes}-byte upload limit"
                )
            data = await asyncio.to_thread(source.read_bytes)
            if len(data) > self._workspace_max_upload_bytes:
                raise ValueError(
                    f"File exceeds the {self._workspace_max_upload_bytes}-byte upload limit"
                )
            await self._connection.ext_method(
                "dearpyharness/workspace/upload",
                {
                    "workspace_id": self._workspace_id,
                    "name": source.name,
                    "data": base64.b64encode(data).decode("ascii"),
                },
            )
            await self._refresh_workspace_files()
            self._events.put(("workspace_file_status", f"Uploaded {source.name}"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("workspace_file_error", str(exc)))
        finally:
            self._events.put(("workspace_file_done", ""))

    async def _delete_workspace_file(self, name: str) -> None:
        """Delete a file from the active workspace.

        Parameters
        ----------
        name : str
            Workspace file name.
        """
        try:
            if self._connection is None or self._workspace_id is None:
                raise RuntimeError("Not connected to a workspace")
            await self._connection.ext_method(
                "dearpyharness/workspace/delete",
                {"workspace_id": self._workspace_id, "name": name},
            )
            await self._refresh_workspace_files()
            self._events.put(("workspace_file_status", f"Removed {name}"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("workspace_file_error", str(exc)))
        finally:
            self._events.put(("workspace_file_done", ""))

    async def _set_model(self, config_id: str, value: str) -> None:
        """Send ``session/set_config_option`` to switch the active ACP model.

        Parameters
        ----------
        config_id : str
            ACP configuration option identifier.
        value : str
            Target model identifier.
        """
        try:
            if self._connection is None or self._session_id is None:
                raise RuntimeError("Not connected to an ACP session")
            response = await self._connection.set_config_option(
                config_id=config_id,
                session_id=self._session_id,
                value=value,
            )
            info = _extract_acp_model_info(response.config_options)
            if info is not None:
                self._events.put(("acp_model", info["current_label"]))
                self._events.put(("acp_model_options", info))
            thought_info = _extract_acp_thought_info(response.config_options)
            if thought_info is not None:
                self._events.put(("acp_thought_options", thought_info))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("error", f"Config change failed: {exc}"))
        finally:
            self._events.put(("acp_model_done", ""))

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
            try:
                await self._refresh_workspace_files()
            except Exception as exc:
                self._events.put(("workspace_file_error", f"Refresh failed: {exc}"))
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


class _ThinkTagParser:
    """Split streamed text into reasoning and answer chunks on ``<think>`` tags."""

    def __init__(self) -> None:
        """Initialize parser state outside any ``<think>`` block."""
        self._in_think = False
        self._buffer = ""

    def feed(self, text: str) -> list[tuple[str, str]]:
        """Process the next streamed text fragment.

        Parameters
        ----------
        text : str
            Incoming text fragment from a completion delta.

        Returns
        -------
        list[tuple[str, str]]
            Sequence of ``("thought_chunk" | "agent_chunk", text)`` pairs.
        """
        self._buffer += text
        items: list[tuple[str, str]] = []
        while self._buffer:
            tag = "</think>" if self._in_think else "<think>"
            kind = "thought_chunk" if self._in_think else "agent_chunk"
            index = self._buffer.find(tag)
            if index != -1:
                if index > 0:
                    items.append((kind, self._buffer[:index]))
                self._buffer = self._buffer[index + len(tag) :]
                self._in_think = not self._in_think
                continue

            hold = 0
            max_prefix = min(len(tag) - 1, len(self._buffer))
            for size in range(max_prefix, 0, -1):
                if self._buffer.endswith(tag[:size]):
                    hold = size
                    break
            emit_len = len(self._buffer) - hold
            if emit_len > 0:
                items.append((kind, self._buffer[:emit_len]))
                self._buffer = self._buffer[emit_len:]
            break
        return items

    def flush(self) -> list[tuple[str, str]]:
        """Flush any buffered trailing characters at end of stream.

        Returns
        -------
        list[tuple[str, str]]
            Remaining ``("thought_chunk" | "agent_chunk", text)`` pair, if any.
        """
        if not self._buffer:
            return []
        kind = "thought_chunk" if self._in_think else "agent_chunk"
        remaining = self._buffer
        self._buffer = ""
        return [(kind, remaining)]


class _OpenAIClientWorker:
    """Own the asyncio OpenAI-compatible client on a background thread."""

    def __init__(self, events: queue.Queue[tuple[str, Any]]) -> None:
        """Start the worker event loop.

        Parameters
        ----------
        events : queue.Queue[tuple[str, Any]]
            Thread-safe queue used to notify the GUI.
        """
        self._events = events
        self._loop: asyncio.AbstractEventLoop | None = None
        self._disconnect_event: asyncio.Event | None = None
        self._connect_task: asyncio.Task[Any] | None = None
        self._prompt_tasks: set[asyncio.Task[Any]] = set()
        self._client: AsyncOpenAI | None = None
        self._model = ""
        self._messages: list[dict[str, str]] = []
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="OpenAI client", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=5):
            raise RuntimeError("OpenAI client event loop did not start")

    def connect(self, endpoint: str, token: str, model: str) -> None:
        """Connect to an OpenAI-compatible base URL.

        Parameters
        ----------
        endpoint : str
            OpenAI-compatible base URL.
        token : str
            Optional API key for the endpoint.
        model : str
            Model identifier sent in chat completion requests.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._connect(endpoint, token, model), self._loop)

    def disconnect(self) -> None:
        """Request disconnect from the active OpenAI session."""
        if self._loop is not None and self._disconnect_event is not None:
            self._loop.call_soon_threadsafe(self._disconnect_event.set)

    def send_prompt(self, text: str) -> None:
        """Send a text prompt to the active OpenAI chat session.

        Parameters
        ----------
        text : str
            User message to send.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._send_prompt(text), self._loop)

    def list_models(self, endpoint: str, token: str) -> None:
        """Fetch available model IDs from an OpenAI-compatible endpoint.

        Parameters
        ----------
        endpoint : str
            OpenAI-compatible base URL.
        token : str
            Optional API key for the endpoint.
        """
        if self._loop is not None:
            asyncio.run_coroutine_threadsafe(self._list_models(endpoint, token), self._loop)

    def close(self) -> None:
        """Stop the OpenAI client and worker thread."""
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

    async def _connect(self, endpoint: str, token: str, model: str) -> None:
        """Create an OpenAI client and hold the session until disconnect.

        Parameters
        ----------
        endpoint : str
            OpenAI-compatible base URL.
        token : str
            Optional API key for the endpoint.
        model : str
            Model identifier sent in chat completion requests.
        """
        self._connect_task = asyncio.current_task()
        if self._disconnect_event is None:
            self._events.put(("error", "OpenAI worker is not ready"))
            return
        self._disconnect_event.clear()
        client: AsyncOpenAI | None = None
        try:
            client = AsyncOpenAI(base_url=endpoint, api_key=token or "no-key")
            self._client = client
            self._model = model
            self._messages = []
            self._events.put(("connected", f"OpenAI ({model})"))
            await self._disconnect_event.wait()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("error", f"Connection failed: {exc}"))
        finally:
            for task in tuple(self._prompt_tasks):
                task.cancel()
            if self._prompt_tasks:
                await asyncio.gather(*self._prompt_tasks, return_exceptions=True)
            self._client = None
            self._model = ""
            self._messages = []
            if client is not None:
                try:
                    await client.close()
                except Exception as exc:
                    self._events.put(("error", f"Disconnect failed: {exc}"))
            self._events.put(("disconnected", ""))
            self._connect_task = None

    async def _send_prompt(self, text: str) -> None:
        """Stream a chat completion response for the given prompt.

        Parameters
        ----------
        text : str
            User message to send.
        """
        task = asyncio.current_task()
        if task is not None:
            self._prompt_tasks.add(task)
        try:
            if self._client is None or not self._model:
                self._events.put(("error", "Not connected"))
                return
            request_messages = [*self._messages, {"role": "user", "content": text}]
            stream = await self._client.chat.completions.create(
                model=self._model,
                messages=request_messages,  # type: ignore[arg-type]
                stream=True,
            )
            reply_parts: list[str] = []
            parser = _ThinkTagParser()
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None) or getattr(
                    delta, "reasoning", None
                )
                if isinstance(reasoning, str) and reasoning:
                    self._events.put(("thought_chunk", reasoning))
                content = delta.content
                if content:
                    for kind, piece in parser.feed(content):
                        if kind == "agent_chunk":
                            reply_parts.append(piece)
                        self._events.put((kind, piece))
            for kind, piece in parser.flush():
                if kind == "agent_chunk":
                    reply_parts.append(piece)
                self._events.put((kind, piece))
            self._messages = [
                *request_messages,
                {"role": "assistant", "content": "".join(reply_parts)},
            ]
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("error", f"Prompt failed: {exc}"))
        finally:
            if task is not None:
                self._prompt_tasks.discard(task)
            self._events.put(("turn_finished", ""))

    async def _list_models(self, endpoint: str, token: str) -> None:
        """Query ``GET /models`` on an OpenAI-compatible endpoint.

        Parameters
        ----------
        endpoint : str
            OpenAI-compatible base URL.
        token : str
            Optional API key for the endpoint.
        """
        client = AsyncOpenAI(base_url=endpoint, api_key=token or "no-key")
        try:
            page = await client.models.list()
            model_ids = sorted({item.id for item in page.data if getattr(item, "id", None)})
            self._events.put(("openai_models", model_ids))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._events.put(("openai_models_error", str(exc)))
        finally:
            with suppress(Exception):
                await client.close()
            self._events.put(("openai_models_done", ""))

    async def _shutdown(self) -> None:
        """Cancel active prompts and close the active OpenAI client."""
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
    """Build and run the Dear PyGui chat window."""

    def __init__(self) -> None:
        """Initialize GUI state and the backend workers."""
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._acp_worker = _ACPClientWorker(self._events)
        self._openai_worker = _OpenAIClientWorker(self._events)
        self._mode = _MODE_ACP
        self._endpoints = {
            _MODE_ACP: _DEFAULT_ENDPOINT,
            _MODE_OPENAI: _DEFAULT_OPENAI_ENDPOINT,
        }
        self._tokens = {
            _MODE_ACP: "",
            _MODE_OPENAI: "",
        }
        self._connecting = False
        self._connected = False
        self._sending = False
        self._active_box_role: str | None = None
        self._workspace_file_busy = False
        self._acp_model_busy = False
        self._acp_model_config_id: str | None = None
        self._acp_model_label: str | None = None
        self._acp_model_by_label: dict[str, str] = {}
        self._acp_thought_config_id: str | None = None
        self._acp_thought_label: str | None = None
        self._acp_thought_by_label: dict[str, str] = {}
        self._openai_models_busy = False
        self._workspace_file_remove_tags: list[str] = []
        self._permission_queue: list[dict[str, Any]] = []
        self._active_permission_request: dict[str, Any] | None = None
        self._conversation = ConversationPane()

    def _active_worker(self) -> _ACPClientWorker | _OpenAIClientWorker:
        """Return the worker for the currently selected connection mode.

        Returns
        -------
        _ACPClientWorker | _OpenAIClientWorker
            Active backend worker instance.
        """
        return self._acp_worker if self._mode == _MODE_ACP else self._openai_worker

    def build(self) -> None:
        """Create the chat interface widgets."""
        with dpg.window(label="DearPyHarness", tag="main_window", width=900, height=680):
            dpg.add_text("HARNESS CHAT", bullet=True)
            dpg.add_separator()
            dpg.add_text("Connection mode")
            dpg.add_radio_button(
                items=[_MODE_ACP, _MODE_OPENAI],
                tag="connection_mode",
                default_value=_MODE_ACP,
                horizontal=True,
                callback=self._on_mode_change,
            )
            dpg.add_text("ACP endpoint", tag="endpoint_label")
            dpg.add_input_text(
                label="",
                tag="endpoint",
                default_value=_DEFAULT_ENDPOINT,
                width=-1,
            )
            with dpg.group(tag="model_group", show=False):
                dpg.add_text("Model")
                with dpg.group(horizontal=True):
                    dpg.add_input_text(
                        label="",
                        tag="model",
                        hint="e.g. gpt-4o-mini, llama3.2",
                        width=-130,
                    )
                    dpg.add_button(
                        label="Fetch models",
                        tag="fetch_models_button",
                        callback=self._on_fetch_openai_models,
                    )
                dpg.add_text("", tag="openai_model_status", show=False, wrap=840)
                dpg.add_combo(
                    items=[],
                    tag="openai_model_combo",
                    width=-1,
                    show=False,
                    callback=self._on_openai_model_picked,
                )
            with dpg.group(horizontal=True):
                dpg.add_button(label="Connect", tag="connect_button", callback=self._on_connect)
                dpg.add_button(
                    label="Disconnect",
                    tag="disconnect_button",
                    callback=self._on_disconnect,
                    enabled=False,
                )
            dpg.add_text("Bearer token (optional)", tag="token_label")
            dpg.add_input_text(
                label="",
                tag="token",
                password=True,
                width=-1,
            )
            dpg.add_text("Disconnected", tag="connection_status")
            with dpg.group(tag="acp_panels_group"):
                dpg.add_text(
                    "Model: not connected",
                    tag="acp_model_text",
                    wrap=840,
                )
                with dpg.group(tag="acp_model_row", horizontal=True, show=False):
                    dpg.add_combo(
                        items=[],
                        tag="acp_model_combo",
                        width=-170,
                        show=False,
                        callback=self._on_acp_model_selected,
                    )
                    dpg.add_combo(
                        items=[],
                        tag="acp_thought_combo",
                        width=160,
                        show=False,
                        callback=self._on_acp_thought_selected,
                    )
                dpg.add_text(
                    "Workspace: not connected",
                    tag="workspace_status_text",
                    wrap=840,
                )
                with dpg.collapsing_header(label="Workspace Files", default_open=False):
                    dpg.add_text(
                        "Files uploaded here are available to the agent in this session.",
                        wrap=840,
                    )
                    with dpg.group(horizontal=True):
                        dpg.add_button(
                            label="Upload file",
                            tag="workspace_upload_button",
                            callback=self._on_workspace_upload,
                            enabled=False,
                        )
                        dpg.add_text(
                            "Connect to manage workspace files",
                            tag="workspace_file_status",
                        )
                    with dpg.child_window(
                        tag="workspace_files_panel",
                        width=-1,
                        height=130,
                        border=True,
                    ):
                        dpg.add_text("No files uploaded", tag="workspace_files_empty")
                with dpg.collapsing_header(label="Session capabilities", default_open=False):
                    dpg.add_text(
                        "Unknown",
                        tag="session_capabilities_text",
                        wrap=840,
                    )
            dpg.add_text("Conversation")
            self._conversation.build(height=-156)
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

        with dpg.file_dialog(
            label="Upload workspace file",
            tag="workspace_file_dialog",
            width=700,
            height=400,
            show=False,
            modal=True,
            default_filename="",
            callback=self._on_workspace_file_selected,
        ):
            dpg.add_file_extension(".*")

        with dpg.window(
            label="Tool permission",
            tag="permission_dialog",
            modal=True,
            show=False,
            no_close=True,
            no_resize=True,
            width=560,
            height=400,
        ):
            dpg.add_text("Review the command the agent wants to run:")
            with dpg.child_window(
                tag="permission_details_panel",
                width=-1,
                height=170,
                border=True,
            ):
                dpg.add_text("", tag="permission_details_text", wrap=520)
            dpg.add_text("Choose an option:")
            with dpg.child_window(
                tag="permission_options_panel",
                width=-1,
                height=120,
                border=False,
            ):
                dpg.add_group(tag="permission_options")
            dpg.add_button(
                label="Cancel request",
                tag="permission_cancel_button",
                callback=self._on_permission_cancel,
            )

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
                if self._mode == _MODE_ACP:
                    dpg.set_value("connection_status", f"Connected · session {payload}")
                    self._conversation.start_message("system", f"Connected to ACP session {payload}")
                else:
                    dpg.set_value("connection_status", f"Connected · {payload}")
                    self._conversation.start_message("system", f"Connected to {payload}")
                focus_message = True
            elif event == "workspace":
                dpg.set_value("workspace_status_text", f"Workspace: {payload['path']}")
                limit_mib = payload["max_upload_bytes"] / (1024 * 1024)
                dpg.set_value(
                    "workspace_file_status",
                    f"Upload limit: {limit_mib:g} MiB per file",
                )
            elif event == "workspace_files":
                self._render_workspace_files(payload)
            elif event == "workspace_file_status":
                dpg.set_value("workspace_file_status", payload)
            elif event == "workspace_file_error":
                dpg.set_value("workspace_file_status", f"File operation failed: {payload}")
            elif event == "workspace_file_done":
                self._workspace_file_busy = False
            elif event == "session_capabilities":
                dpg.set_value("session_capabilities_text", payload)
            elif event == "acp_model":
                self._acp_model_label = payload
                self._refresh_acp_model_text()
            elif event == "acp_model_options":
                self._acp_model_config_id = payload["config_id"]
                self._acp_model_label = payload["current_label"]
                self._acp_model_by_label = {
                    label: value for value, label in payload["options"]
                }
                labels = [label for _, label in payload["options"]]
                dpg.configure_item("acp_model_combo", items=labels, show=bool(labels))
                if payload["current_label"] in self._acp_model_by_label:
                    dpg.set_value("acp_model_combo", payload["current_label"])
                self._refresh_acp_model_text()
                self._sync_acp_model_row()
            elif event == "acp_thought_options":
                self._acp_thought_config_id = payload["config_id"]
                self._acp_thought_label = payload["current_label"]
                self._acp_thought_by_label = {
                    label: value for value, label in payload["options"]
                }
                labels = [label for _, label in payload["options"]]
                dpg.configure_item("acp_thought_combo", items=labels, show=bool(labels))
                if payload["current_label"] in self._acp_thought_by_label:
                    dpg.set_value("acp_thought_combo", payload["current_label"])
                self._refresh_acp_model_text()
                self._sync_acp_model_row()
            elif event == "acp_model_done":
                self._acp_model_busy = False
            elif event == "openai_models":
                if payload:
                    dpg.configure_item("openai_model_combo", items=payload, show=True)
                    current_model = dpg.get_value("model").strip()
                    if not current_model:
                        dpg.set_value("model", payload[0])
                        dpg.set_value("openai_model_combo", payload[0])
                    elif current_model in payload:
                        dpg.set_value("openai_model_combo", current_model)
                    dpg.set_value("openai_model_status", f"Found {len(payload)} model(s)")
                else:
                    dpg.configure_item("openai_model_combo", items=[], show=False)
                    dpg.set_value("openai_model_status", "No models returned by endpoint")
                dpg.configure_item("openai_model_status", show=True)
            elif event == "openai_models_error":
                dpg.set_value("openai_model_status", f"Could not fetch models: {payload}")
                dpg.configure_item("openai_model_status", show=True)
            elif event == "openai_models_done":
                self._openai_models_busy = False
            elif event == "permission_request":
                self._permission_queue.append(payload)
                self._show_next_permission_request()
            elif event == "thought_chunk":
                self._ensure_active_box("thinking")
                self._conversation.append_to_current(payload)
            elif event == "agent_chunk":
                self._ensure_active_box("agent")
                self._conversation.append_to_current(payload)
            elif event in ("tool_call", "tool_call_update"):
                self._ensure_active_box("agent")
                current = self._conversation.current_text()
                prefix = "" if not current or current.endswith("\n") else "\n"
                self._conversation.append_to_current(f"{prefix}{payload}\n")
            elif event == "error":
                self._active_box_role = None
                self._conversation.finish_active()
                dpg.set_value("connection_status", "Connection error")
                if dpg.get_value("acp_model_text") == "Model: requesting...":
                    dpg.set_value("acp_model_text", "Model: unavailable")
                if dpg.get_value("workspace_status_text") == "Workspace: requesting...":
                    dpg.set_value("workspace_status_text", "Workspace: unavailable")
                self._conversation.start_message("system", f"[Error] {payload}")
            elif event == "turn_finished":
                self._active_box_role = None
                self._conversation.finish_active()
                self._sending = False
                focus_message = True
            elif event == "disconnected":
                self._connecting = False
                self._connected = False
                self._sending = False
                self._workspace_file_busy = False
                self._acp_model_busy = False
                self._acp_model_config_id = None
                self._acp_model_label = None
                self._acp_model_by_label.clear()
                self._acp_thought_config_id = None
                self._acp_thought_label = None
                self._acp_thought_by_label.clear()
                self._active_box_role = None
                self._conversation.finish_active()
                dpg.set_value("connection_status", "Disconnected")
                dpg.set_value("acp_model_text", "Model: not connected")
                dpg.configure_item("acp_model_combo", items=[], show=False)
                dpg.configure_item("acp_thought_combo", items=[], show=False)
                dpg.configure_item("acp_model_row", show=False)
                dpg.set_value("session_capabilities_text", "Unknown")
                self._clear_permission_requests()

        self._update_controls()
        self._conversation.update()
        if focus_message and self._connected:
            dpg.focus_item("message_input")

    def _render_workspace_files(self, files: list[dict[str, Any]]) -> None:
        """Render the files currently stored in the active workspace.

        Parameters
        ----------
        files : list[dict[str, Any]]
            File names and byte sizes returned by the bridge.
        """
        dpg.delete_item("workspace_files_panel", children_only=True)
        self._workspace_file_remove_tags.clear()
        if not files:
            dpg.add_text("No files uploaded", parent="workspace_files_panel")
            return

        for file_info in files:
            name = file_info["name"]
            size = file_info["size"]
            row = dpg.add_group(horizontal=True, parent="workspace_files_panel")
            dpg.add_text(f"{name} ({size} bytes)", parent=row)
            tag = f"workspace_file_remove_{uuid.uuid4().hex}"
            dpg.add_button(
                label="Remove",
                tag=tag,
                parent=row,
                callback=self._on_workspace_remove_file,
                user_data=name,
            )
            self._workspace_file_remove_tags.append(tag)

    def _show_next_permission_request(self) -> None:
        """Show the next queued tool permission request."""
        if self._active_permission_request is not None or not self._permission_queue:
            return

        request = self._permission_queue.pop(0)
        self._active_permission_request = request
        command = request.get("command")
        if command:
            details = f"Command:\n{command}"
        else:
            details = "Command not provided; exact ACP tool call:\n"
            details += json.dumps(request["tool_call"], indent=2, ensure_ascii=False)
        dpg.set_value("permission_details_text", details)

        dpg.delete_item("permission_options", children_only=True)
        request_id = request["request_id"]
        for index, option in enumerate(request["options"]):
            option_id = option["optionId"]
            label = option.get("name") or option_id
            if option.get("kind"):
                label = f"{label} ({option['kind'].replace('_', ' ')})"
            tag = f"permission_option_{request_id}_{index}"
            dpg.add_button(
                label=label,
                tag=tag,
                parent="permission_options",
                width=-1,
                callback=self._on_permission_option,
                user_data=(request_id, option_id),
            )

        dpg.configure_item("permission_dialog", show=True)
        dpg.focus_item("permission_dialog")

    def _finish_permission_request(self, request_id: str, option_id: str | None) -> None:
        """Send the user's choice and display the next queued request.

        Parameters
        ----------
        request_id : str
            GUI-side identifier for the permission request.
        option_id : str | None
            Selected option ID, or ``None`` when the user cancels.
        """
        request = self._active_permission_request
        if request is None or request["request_id"] != request_id:
            return
        self._acp_worker.respond_to_permission(request_id, option_id)
        self._active_permission_request = None
        dpg.configure_item("permission_dialog", show=False)
        dpg.delete_item("permission_options", children_only=True)
        self._show_next_permission_request()

    def _on_permission_option(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Return the selected ACP permission option.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Request ID and selected option ID.
        """
        request_id, option_id = user_data
        self._finish_permission_request(request_id, option_id)

    def _on_permission_cancel(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Cancel the active ACP permission request.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Optional callback data.
        """
        request = self._active_permission_request
        if request is not None:
            self._finish_permission_request(request["request_id"], None)

    def _clear_permission_requests(self) -> None:
        """Clear permission dialogs after disconnect."""
        self._permission_queue.clear()
        self._active_permission_request = None
        dpg.configure_item("permission_dialog", show=False)
        dpg.delete_item("permission_options", children_only=True)

    def close(self) -> None:
        """Disconnect active clients and stop their workers."""
        self._acp_worker.close()
        self._openai_worker.close()

    def _on_mode_change(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Switch between ACP and OpenAI-compatible connection settings.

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
            dpg.set_value("connection_mode", self._mode)
            return
        mode = dpg.get_value("connection_mode")
        if mode not in (_MODE_ACP, _MODE_OPENAI) or mode == self._mode:
            return
        self._endpoints[self._mode] = dpg.get_value("endpoint")
        self._tokens[self._mode] = dpg.get_value("token")
        self._mode = mode
        dpg.set_value("endpoint", self._endpoints[mode])
        dpg.set_value("token", self._tokens[mode])
        if mode == _MODE_OPENAI:
            dpg.set_value("endpoint_label", "OpenAI base URL")
            dpg.set_value("token_label", "API key (optional)")
            dpg.configure_item("model_group", show=True)
            dpg.configure_item("acp_panels_group", show=False)
        else:
            dpg.set_value("endpoint_label", "ACP endpoint")
            dpg.set_value("token_label", "Bearer token (optional)")
            dpg.configure_item("model_group", show=False)
            dpg.configure_item("acp_panels_group", show=True)
        dpg.set_value("connection_status", "Disconnected")

    def _on_connect(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Start connecting to the entered ACP or OpenAI-compatible endpoint.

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
            message = (
                "Enter an ACP WebSocket URL"
                if self._mode == _MODE_ACP
                else "Enter an OpenAI base URL"
            )
            dpg.set_value("connection_status", message)
            return
        if self._mode == _MODE_OPENAI:
            model = dpg.get_value("model").strip()
            if not model:
                dpg.set_value("connection_status", "Enter a model name")
                return
            self._connecting = True
            dpg.set_value("connection_status", "Connecting...")
            self._update_controls()
            self._openai_worker.connect(endpoint, token, model)
            return

        self._connecting = True
        dpg.set_value("connection_status", "Connecting...")
        dpg.set_value("acp_model_text", "Model: requesting...")
        dpg.set_value("workspace_status_text", "Workspace: requesting...")
        dpg.set_value("session_capabilities_text", "Unknown")
        self._update_controls()
        self._acp_worker.connect(endpoint, token)

    def _on_disconnect(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Request disconnection from the active endpoint.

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
            self._active_worker().disconnect()

    def _on_fetch_openai_models(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Fetch available model IDs from the entered OpenAI-compatible URL.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Optional callback data.
        """
        if self._mode != _MODE_OPENAI or self._connecting or self._connected or self._openai_models_busy:
            return
        endpoint = dpg.get_value("endpoint").strip()
        token = dpg.get_value("token").strip()
        if not endpoint:
            dpg.set_value("openai_model_status", "Enter an OpenAI base URL first")
            dpg.configure_item("openai_model_status", show=True)
            return
        self._openai_models_busy = True
        dpg.set_value("openai_model_status", "Fetching models...")
        dpg.configure_item("openai_model_status", show=True)
        self._update_controls()
        self._openai_worker.list_models(endpoint, token)

    def _on_openai_model_picked(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Populate the OpenAI model input when a fetched model is selected.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Selected model identifier.
        user_data : Any
            Optional callback data.
        """
        if isinstance(app_data, str) and app_data:
            dpg.set_value("model", app_data)

    def _on_acp_model_selected(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Switch the active ACP session model when the user picks one.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Selected display label.
        user_data : Any
            Optional callback data.
        """
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._acp_model_busy
            or self._acp_model_config_id is None
        ):
            return
        selected = dpg.get_value("acp_model_combo")
        value = self._acp_model_by_label.get(selected)
        if not value:
            return
        self._acp_model_busy = True
        dpg.set_value("acp_model_text", f"Model: switching to {selected}...")
        self._update_controls()
        self._acp_worker.set_model(self._acp_model_config_id, value)

    def _on_acp_thought_selected(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Switch the active ACP thinking level when the user picks one.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Selected display label.
        user_data : Any
            Optional callback data.
        """
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._acp_model_busy
            or self._acp_thought_config_id is None
        ):
            return
        selected = dpg.get_value("acp_thought_combo")
        value = self._acp_thought_by_label.get(selected)
        if not value:
            return
        self._acp_model_busy = True
        dpg.set_value(
            "acp_model_text",
            f"Model: {self._acp_model_label or 'unknown'} · Thinking: switching to {selected}...",
        )
        self._update_controls()
        self._acp_worker.set_model(self._acp_thought_config_id, value)

    def _refresh_acp_model_text(self) -> None:
        """Update the ACP model and thinking status text."""
        if not self._acp_model_label:
            return
        text = f"Model: {self._acp_model_label}"
        if self._acp_thought_label:
            text += f" · Thinking: {self._acp_thought_label}"
        dpg.set_value("acp_model_text", text)

    def _sync_acp_model_row(self) -> None:
        """Adjust widths and visibility for the ACP model and thinking row."""
        has_model = bool(self._acp_model_by_label)
        has_thought = bool(self._acp_thought_by_label)
        dpg.configure_item("acp_model_combo", width=-170 if has_thought else -1)
        dpg.configure_item("acp_model_row", show=has_model or has_thought)

    def _on_workspace_upload(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Open the local file picker for workspace uploads.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Optional callback data.
        """
        if (
            self._mode == _MODE_ACP
            and self._connected
            and not self._sending
            and not self._workspace_file_busy
        ):
            dpg.configure_item("workspace_file_dialog", show=True)

    def _on_workspace_file_selected(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Upload the selected local file to the active workspace.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            File dialog selection data.
        user_data : Any
            Optional callback data.
        """
        dialog_info = dpg.get_file_dialog_info(sender)
        data_sources = [data for data in (app_data, dialog_info) if isinstance(data, dict)]
        candidates: list[str] = []
        for data in data_sources:
            file_path = data.get("file_path_name")
            if isinstance(file_path, str):
                candidates.append(file_path)
            for key in ("file_path_names", "selections"):
                selections = data.get(key)
                if isinstance(selections, dict):
                    candidates.extend(
                        path for path in selections.values() if isinstance(path, str)
                    )
            current_path = data.get("current_path")
            file_name = data.get("file_name")
            if isinstance(current_path, str) and isinstance(file_name, str) and file_name:
                candidates.append(str(Path(current_path) / file_name))
        file_path = next((path for path in candidates if Path(path).is_file()), None)
        if not file_path:
            dpg.set_value("workspace_file_status", "No valid file selected")
            return
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._workspace_file_busy
        ):
            return
        self._workspace_file_busy = True
        dpg.set_value("workspace_file_status", f"Uploading {Path(file_path).name}...")
        self._update_controls()
        self._acp_worker.upload_workspace_file(file_path)

    def _on_workspace_remove_file(self, sender: Any, app_data: Any, user_data: Any) -> None:
        """Remove a selected file from the active workspace.

        Parameters
        ----------
        sender : Any
            Dear PyGui sender identifier.
        app_data : Any
            Dear PyGui callback value.
        user_data : Any
            Workspace file name.
        """
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._workspace_file_busy
        ):
            return
        self._workspace_file_busy = True
        dpg.set_value("workspace_file_status", f"Removing {user_data}...")
        self._update_controls()
        self._acp_worker.delete_workspace_file(user_data)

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
        if not self._connected or self._sending or self._workspace_file_busy:
            return
        text = dpg.get_value("message_input")
        if not text.strip():
            return
        self._sending = True
        self._active_box_role = None
        dpg.set_value("message_input", "")
        self._conversation.start_message("user", text)
        self._update_controls()
        self._active_worker().send_prompt(text)

    def _ensure_active_box(self, role: str) -> None:
        """Open a new message box when the active response role changes.

        Parameters
        ----------
        role : str
            Box role to ensure (``"thinking"`` or ``"agent"``).
        """
        if self._active_box_role != role:
            self._conversation.start_message(role)
            self._active_box_role = role

    def scroll_transcript_to_bottom(self) -> None:
        """Scroll after transcript layout has updated for the current frame."""
        self._conversation.scroll_to_bottom()

    def _update_controls(self) -> None:
        """Enable controls according to connection and prompt state."""
        active = self._connecting or self._connected
        can_send = self._connected and not self._sending and not self._workspace_file_busy
        can_manage_files = (
            self._mode == _MODE_ACP
            and self._connected
            and not self._sending
            and not self._workspace_file_busy
        )
        can_switch_acp_model = (
            self._mode == _MODE_ACP
            and self._connected
            and not self._sending
            and not self._acp_model_busy
        )
        can_fetch_openai_models = (
            self._mode == _MODE_OPENAI
            and not active
            and not self._openai_models_busy
        )
        dpg.configure_item("connection_mode", enabled=not active)
        dpg.configure_item("connect_button", enabled=not active)
        dpg.configure_item("disconnect_button", enabled=active)
        dpg.configure_item("endpoint", enabled=not active)
        dpg.configure_item("model", enabled=not active)
        dpg.configure_item("fetch_models_button", enabled=can_fetch_openai_models)
        dpg.configure_item("openai_model_combo", enabled=not active and not self._openai_models_busy)
        dpg.configure_item("acp_model_combo", enabled=can_switch_acp_model)
        dpg.configure_item("acp_thought_combo", enabled=can_switch_acp_model)
        dpg.configure_item("token", enabled=not active)
        dpg.configure_item("message_input", enabled=can_send)
        dpg.configure_item("send_button", enabled=can_send)
        dpg.configure_item("workspace_upload_button", enabled=can_manage_files)
        for tag in self._workspace_file_remove_tags:
            dpg.configure_item(tag, enabled=can_manage_files)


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
