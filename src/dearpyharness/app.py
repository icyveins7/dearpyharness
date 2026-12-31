"""Minimal imgui-bundle client for ACP WebSocket and OpenAI-compatible endpoints."""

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
from imgui_bundle import hello_imgui, imgui, imgui_md, immapp
from imgui_bundle import portable_file_dialogs as pfd
from openai import AsyncOpenAI

from dearpyharness.conversation import ConversationPane

_MODE_ACP = "ACP"
_MODE_OPENAI = "OpenAI-compatible"
_DEFAULT_ENDPOINT = "ws://127.0.0.1:8765/acp"
_DEFAULT_OPENAI_ENDPOINT = "http://127.0.0.1:11434/v1"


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
    """Build and run the Dear ImGui chat window."""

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
        self._endpoint_text = _DEFAULT_ENDPOINT
        self._token_text = ""
        self._model_text = ""
        self._message_text = ""
        self._connection_status = "Disconnected"
        self._acp_model_text = "Model: not connected"
        self._workspace_status_text = "Workspace: not connected"
        self._workspace_file_status = "Connect to manage workspace files"
        self._workspace_files: list[dict[str, Any]] = []
        self._session_capabilities_text = "Unknown"
        self._openai_model_status = ""
        self._openai_models: list[str] = []
        self._openai_model_idx = -1
        self._connecting = False
        self._connected = False
        self._sending = False
        self._active_box_role: str | None = None
        self._workspace_file_busy = False
        self._acp_model_busy = False
        self._acp_model_config_id: str | None = None
        self._acp_model_label: str | None = None
        self._acp_model_labels: list[str] = []
        self._acp_model_idx = -1
        self._acp_model_by_label: dict[str, str] = {}
        self._acp_thought_config_id: str | None = None
        self._acp_thought_label: str | None = None
        self._acp_thought_labels: list[str] = []
        self._acp_thought_idx = -1
        self._acp_thought_by_label: dict[str, str] = {}
        self._openai_models_busy = False
        self._permission_queue: list[dict[str, Any]] = []
        self._active_permission_request: dict[str, Any] | None = None
        self._open_permission_modal = False
        self._focus_message = False
        self._file_dialog: pfd.open_file | None = None
        self._conversation = ConversationPane()

    def _active_worker(self) -> _ACPClientWorker | _OpenAIClientWorker:
        """Return the worker for the currently selected connection mode.

        Returns
        -------
        _ACPClientWorker | _OpenAIClientWorker
            Active backend worker instance.
        """
        return self._acp_worker if self._mode == _MODE_ACP else self._openai_worker

    def process_events(self) -> None:
        """Apply worker events to GUI state."""
        while True:
            try:
                event, payload = self._events.get_nowait()
            except queue.Empty:
                break

            if event == "connected":
                self._connecting = False
                self._connected = True
                if self._mode == _MODE_ACP:
                    self._connection_status = f"Connected · session {payload}"
                    self._conversation.start_message("system", f"Connected to ACP session {payload}")
                else:
                    self._connection_status = f"Connected · {payload}"
                    self._conversation.start_message("system", f"Connected to {payload}")
                self._focus_message = True
            elif event == "workspace":
                self._workspace_status_text = f"Workspace: {payload['path']}"
                limit_mib = payload["max_upload_bytes"] / (1024 * 1024)
                self._workspace_file_status = f"Upload limit: {limit_mib:g} MiB per file"
            elif event == "workspace_files":
                self._workspace_files = list(payload)
            elif event == "workspace_file_status":
                self._workspace_file_status = payload
            elif event == "workspace_file_error":
                self._workspace_file_status = f"File operation failed: {payload}"
            elif event == "workspace_file_done":
                self._workspace_file_busy = False
            elif event == "session_capabilities":
                self._session_capabilities_text = payload
            elif event == "acp_model":
                self._acp_model_label = payload
                self._refresh_acp_model_text()
            elif event == "acp_model_options":
                self._acp_model_config_id = payload["config_id"]
                self._acp_model_label = payload["current_label"]
                self._acp_model_by_label = {
                    label: value for value, label in payload["options"]
                }
                self._acp_model_labels = [label for _, label in payload["options"]]
                self._acp_model_idx = (
                    self._acp_model_labels.index(payload["current_label"])
                    if payload["current_label"] in self._acp_model_labels
                    else -1
                )
                self._refresh_acp_model_text()
            elif event == "acp_thought_options":
                self._acp_thought_config_id = payload["config_id"]
                self._acp_thought_label = payload["current_label"]
                self._acp_thought_by_label = {
                    label: value for value, label in payload["options"]
                }
                self._acp_thought_labels = [label for _, label in payload["options"]]
                self._acp_thought_idx = (
                    self._acp_thought_labels.index(payload["current_label"])
                    if payload["current_label"] in self._acp_thought_labels
                    else -1
                )
                self._refresh_acp_model_text()
            elif event == "acp_model_done":
                self._acp_model_busy = False
            elif event == "openai_models":
                self._openai_models = list(payload)
                if self._openai_models:
                    current = self._model_text.strip()
                    if not current:
                        self._model_text = self._openai_models[0]
                        self._openai_model_idx = 0
                    elif current in self._openai_models:
                        self._openai_model_idx = self._openai_models.index(current)
                    else:
                        self._openai_model_idx = -1
                    self._openai_model_status = f"Found {len(self._openai_models)} model(s)"
                else:
                    self._openai_model_idx = -1
                    self._openai_model_status = "No models returned by endpoint"
            elif event == "openai_models_error":
                self._openai_model_status = f"Could not fetch models: {payload}"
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
                self._connection_status = "Connection error"
                if self._acp_model_text == "Model: requesting...":
                    self._acp_model_text = "Model: unavailable"
                if self._workspace_status_text == "Workspace: requesting...":
                    self._workspace_status_text = "Workspace: unavailable"
                self._conversation.start_message("system", f"[Error] {payload}")
            elif event == "turn_finished":
                self._active_box_role = None
                self._conversation.finish_active()
                self._sending = False
                self._focus_message = True
            elif event == "disconnected":
                self._connecting = False
                self._connected = False
                self._sending = False
                self._workspace_file_busy = False
                self._acp_model_busy = False
                self._acp_model_config_id = None
                self._acp_model_label = None
                self._acp_model_labels.clear()
                self._acp_model_idx = -1
                self._acp_model_by_label.clear()
                self._acp_thought_config_id = None
                self._acp_thought_label = None
                self._acp_thought_labels.clear()
                self._acp_thought_idx = -1
                self._acp_thought_by_label.clear()
                self._active_box_role = None
                self._conversation.finish_active()
                self._connection_status = "Disconnected"
                self._acp_model_text = "Model: not connected"
                self._session_capabilities_text = "Unknown"
                self._workspace_files.clear()
                self._clear_permission_requests()

    def render(self) -> None:
        """Render one ImGui frame of the harness window."""
        self.process_events()
        self._poll_file_dialog()

        active = self._connecting or self._connected
        can_send = self._connected and not self._sending and not self._workspace_file_busy
        can_manage_files = can_send and self._mode == _MODE_ACP
        can_switch_acp_model = (
            self._mode == _MODE_ACP
            and self._connected
            and not self._sending
            and not self._acp_model_busy
        )

        imgui.set_next_window_size((900, 680), imgui.Cond_.first_use_ever)
        opened, _ = imgui.begin("DearPyHarness")
        if opened:
            imgui.bullet_text("HARNESS CHAT")
            imgui.separator()

            imgui.text("Connection mode")
            imgui.begin_disabled(active)
            for mode in (_MODE_ACP, _MODE_OPENAI):
                if imgui.radio_button(mode, self._mode == mode) and mode != self._mode:
                    self._switch_mode(mode)
                if mode == _MODE_ACP:
                    imgui.same_line()

            endpoint_label = "ACP endpoint" if self._mode == _MODE_ACP else "OpenAI base URL"
            imgui.text(endpoint_label)
            imgui.set_next_item_width(-1)
            _, self._endpoint_text = imgui.input_text("##endpoint", self._endpoint_text)

            if self._mode == _MODE_OPENAI:
                imgui.text("Model")
                imgui.set_next_item_width(-120)
                _, self._model_text = imgui.input_text_with_hint(
                    "##model",
                    "e.g. gpt-4o-mini, llama3.2",
                    self._model_text,
                )
                imgui.same_line()
                imgui.begin_disabled(self._openai_models_busy)
                if imgui.button("Fetch models"):
                    self._on_fetch_openai_models()
                imgui.end_disabled()
                if self._openai_model_status:
                    imgui.text_wrapped(self._openai_model_status)
                if self._openai_models:
                    imgui.set_next_item_width(-1)
                    changed, new_idx = imgui.combo(
                        "##openai_models",
                        self._openai_model_idx,
                        self._openai_models,
                    )
                    if changed and 0 <= new_idx < len(self._openai_models):
                        self._openai_model_idx = new_idx
                        self._model_text = self._openai_models[new_idx]
            imgui.end_disabled()

            imgui.begin_disabled(active)
            if imgui.button("Connect"):
                self._on_connect()
            imgui.end_disabled()
            imgui.same_line()
            imgui.begin_disabled(not active)
            if imgui.button("Disconnect"):
                self._on_disconnect()
            imgui.end_disabled()

            token_label = (
                "Bearer token (optional)" if self._mode == _MODE_ACP else "API key (optional)"
            )
            imgui.text(token_label)
            imgui.begin_disabled(active)
            imgui.set_next_item_width(-1)
            _, self._token_text = imgui.input_text(
                "##token",
                self._token_text,
                imgui.InputTextFlags_.password,
            )
            imgui.end_disabled()

            imgui.text(self._connection_status)

            if self._mode == _MODE_ACP:
                imgui.text_wrapped(self._acp_model_text)
                has_model = bool(self._acp_model_labels)
                has_thought = bool(self._acp_thought_labels)
                if has_model or has_thought:
                    imgui.begin_disabled(not can_switch_acp_model)
                    if has_model:
                        imgui.set_next_item_width(-170 if has_thought else -1)
                        changed, new_idx = imgui.combo(
                            "##acp_model_combo",
                            self._acp_model_idx,
                            self._acp_model_labels,
                        )
                        if changed and 0 <= new_idx < len(self._acp_model_labels):
                            self._acp_model_idx = new_idx
                            self._on_acp_model_selected(self._acp_model_labels[new_idx])
                    if has_thought:
                        if has_model:
                            imgui.same_line()
                        imgui.set_next_item_width(160)
                        changed, new_idx = imgui.combo(
                            "##acp_thought_combo",
                            self._acp_thought_idx,
                            self._acp_thought_labels,
                        )
                        if changed and 0 <= new_idx < len(self._acp_thought_labels):
                            self._acp_thought_idx = new_idx
                            self._on_acp_thought_selected(self._acp_thought_labels[new_idx])
                    imgui.end_disabled()

                imgui.text_wrapped(self._workspace_status_text)
                if imgui.collapsing_header("Workspace Files"):
                    imgui.text_wrapped(
                        "Files uploaded here are available to the agent in this session."
                    )
                    imgui.begin_disabled(not can_manage_files)
                    if imgui.button("Upload file"):
                        self._on_workspace_upload()
                    imgui.end_disabled()
                    imgui.same_line()
                    imgui.text_wrapped(self._workspace_file_status)
                    if imgui.begin_child("##workspace_files", (-1, 115), imgui.ChildFlags_.borders):
                        if not self._workspace_files:
                            imgui.text_disabled("No files uploaded")
                        else:
                            for file_info in self._workspace_files:
                                name = file_info["name"]
                                size = file_info["size"]
                                imgui.text(f"{name} ({size} bytes)")
                                imgui.same_line()
                                imgui.begin_disabled(not can_manage_files)
                                if imgui.button(f"Remove##{name}"):
                                    self._on_workspace_remove_file(name)
                                imgui.end_disabled()
                    imgui.end_child()

                if imgui.collapsing_header("Session capabilities"):
                    imgui.text_wrapped(self._session_capabilities_text)

            imgui.text("Conversation")
            avail_height = imgui.get_content_region_avail().y
            conv_height = max(140.0, avail_height - 148.0)
            self._conversation.render(height=conv_height)

            imgui.text("Message")
            imgui.begin_disabled(not can_send)
            msg_flags = (
                imgui.InputTextFlags_.enter_returns_true
                | imgui.InputTextFlags_.ctrl_enter_for_new_line
                | imgui.InputTextFlags_.word_wrap
            )
            if self._focus_message and self._connected:
                imgui.set_keyboard_focus_here()
                self._focus_message = False
            submitted, self._message_text = imgui.input_text_multiline(
                "##message_input",
                self._message_text,
                (-1, 92),
                msg_flags,
            )
            send_clicked = imgui.button("Send")
            imgui.end_disabled()
            imgui.same_line()
            imgui.text_disabled("Enter sends; Ctrl+Enter adds a line")
            if (submitted or send_clicked) and can_send:
                self._on_send()

        imgui.end()
        self._render_permission_modal()

    def _render_permission_modal(self) -> None:
        """Render the modal tool permission prompt when active."""
        if self._open_permission_modal:
            imgui.open_popup("Tool permission")
            self._open_permission_modal = False

        modal_flags = imgui.WindowFlags_.always_auto_resize | imgui.WindowFlags_.no_collapse
        opened, _ = imgui.begin_popup_modal("Tool permission", None, modal_flags)
        if not opened:
            return
        request = self._active_permission_request
        if request is None:
            imgui.close_current_popup()
            imgui.end_popup()
            return

        imgui.text("Review the command the agent wants to run:")
        command = request.get("command")
        if command:
            details = f"Command:\n{command}"
        else:
            details = "Command not provided; exact ACP tool call:\n"
            details += json.dumps(request["tool_call"], indent=2, ensure_ascii=False)
        if imgui.begin_child("##permission_details", (520, 170), imgui.ChildFlags_.borders):
            imgui.text_wrapped(details)
        imgui.end_child()

        imgui.text("Choose an option:")
        for index, option in enumerate(request["options"]):
            option_id = option["optionId"]
            label = option.get("name") or option_id
            if option.get("kind"):
                label = f"{label} ({option['kind'].replace('_', ' ')})"
            if imgui.button(f"{label}##perm_{index}", (-1, 0)):
                self._finish_permission_request(request["request_id"], option_id)
                imgui.close_current_popup()
                imgui.end_popup()
                return

        if imgui.button("Cancel request"):
            self._finish_permission_request(request["request_id"], None)
            imgui.close_current_popup()
        imgui.end_popup()

    def _show_next_permission_request(self) -> None:
        """Show the next queued tool permission request."""
        if self._active_permission_request is not None or not self._permission_queue:
            return
        self._active_permission_request = self._permission_queue.pop(0)
        self._open_permission_modal = True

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
        self._show_next_permission_request()

    def _clear_permission_requests(self) -> None:
        """Clear permission dialogs after disconnect."""
        self._permission_queue.clear()
        self._active_permission_request = None
        self._open_permission_modal = False

    def close(self) -> None:
        """Disconnect active clients and stop their workers."""
        self._acp_worker.close()
        self._openai_worker.close()

    def _switch_mode(self, mode: str) -> None:
        """Switch between ACP and OpenAI-compatible connection settings.

        Parameters
        ----------
        mode : str
            Target mode name (``_MODE_ACP`` or ``_MODE_OPENAI``).
        """
        if self._connecting or self._connected or mode == self._mode:
            return
        self._endpoints[self._mode] = self._endpoint_text
        self._tokens[self._mode] = self._token_text
        self._mode = mode
        self._endpoint_text = self._endpoints[mode]
        self._token_text = self._tokens[mode]
        self._connection_status = "Disconnected"

    def _on_connect(self) -> None:
        """Start connecting to the entered ACP or OpenAI-compatible endpoint."""
        endpoint = self._endpoint_text.strip()
        token = self._token_text.strip()
        if not endpoint:
            self._connection_status = (
                "Enter an ACP WebSocket URL"
                if self._mode == _MODE_ACP
                else "Enter an OpenAI base URL"
            )
            return
        if self._mode == _MODE_OPENAI:
            model = self._model_text.strip()
            if not model:
                self._connection_status = "Enter a model name"
                return
            self._connecting = True
            self._connection_status = "Connecting..."
            self._openai_worker.connect(endpoint, token, model)
            return

        self._connecting = True
        self._connection_status = "Connecting..."
        self._acp_model_text = "Model: requesting..."
        self._workspace_status_text = "Workspace: requesting..."
        self._session_capabilities_text = "Unknown"
        self._acp_worker.connect(endpoint, token)

    def _on_disconnect(self) -> None:
        """Request disconnection from the active endpoint."""
        if self._connecting or self._connected:
            self._connection_status = "Disconnecting..."
            self._active_worker().disconnect()

    def _on_fetch_openai_models(self) -> None:
        """Fetch available model IDs from the entered OpenAI-compatible URL."""
        if self._mode != _MODE_OPENAI or self._connecting or self._connected or self._openai_models_busy:
            return
        endpoint = self._endpoint_text.strip()
        token = self._token_text.strip()
        if not endpoint:
            self._openai_model_status = "Enter an OpenAI base URL first"
            return
        self._openai_models_busy = True
        self._openai_model_status = "Fetching models..."
        self._openai_worker.list_models(endpoint, token)

    def _on_acp_model_selected(self, selected: str) -> None:
        """Switch the active ACP session model when the user picks one.

        Parameters
        ----------
        selected : str
            Selected display label.
        """
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._acp_model_busy
            or self._acp_model_config_id is None
        ):
            return
        value = self._acp_model_by_label.get(selected)
        if not value:
            return
        self._acp_model_busy = True
        self._acp_model_text = f"Model: switching to {selected}..."
        self._acp_worker.set_model(self._acp_model_config_id, value)

    def _on_acp_thought_selected(self, selected: str) -> None:
        """Switch the active ACP thinking level when the user picks one.

        Parameters
        ----------
        selected : str
            Selected display label.
        """
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._acp_model_busy
            or self._acp_thought_config_id is None
        ):
            return
        value = self._acp_thought_by_label.get(selected)
        if not value:
            return
        self._acp_model_busy = True
        self._acp_model_text = (
            f"Model: {self._acp_model_label or 'unknown'} · Thinking: switching to {selected}..."
        )
        self._acp_worker.set_model(self._acp_thought_config_id, value)

    def _refresh_acp_model_text(self) -> None:
        """Update the ACP model and thinking status text."""
        if not self._acp_model_label:
            return
        text = f"Model: {self._acp_model_label}"
        if self._acp_thought_label:
            text += f" · Thinking: {self._acp_thought_label}"
        self._acp_model_text = text

    def _on_workspace_upload(self) -> None:
        """Open the native file picker for workspace uploads."""
        if (
            self._mode == _MODE_ACP
            and self._connected
            and not self._sending
            and not self._workspace_file_busy
            and self._file_dialog is None
        ):
            self._file_dialog = pfd.open_file("Upload workspace file")

    def _poll_file_dialog(self) -> None:
        """Complete a pending native file dialog selection if ready."""
        if self._file_dialog is None or not self._file_dialog.ready():
            return
        selected = self._file_dialog.result()
        self._file_dialog = None
        if not selected:
            return
        file_path = selected[0]
        if not Path(file_path).is_file():
            self._workspace_file_status = "No valid file selected"
            return
        if (
            self._mode != _MODE_ACP
            or not self._connected
            or self._sending
            or self._workspace_file_busy
        ):
            return
        self._workspace_file_busy = True
        self._workspace_file_status = f"Uploading {Path(file_path).name}..."
        self._acp_worker.upload_workspace_file(file_path)

    def _on_workspace_remove_file(self, name: str) -> None:
        """Remove a selected file from the active workspace.

        Parameters
        ----------
        name : str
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
        self._workspace_file_status = f"Removing {name}..."
        self._acp_worker.delete_workspace_file(name)

    def _on_send(self) -> None:
        """Send the entered chat message."""
        if not self._connected or self._sending or self._workspace_file_busy:
            return
        text = self._message_text
        if not text.strip():
            return
        self._sending = True
        self._active_box_role = None
        self._message_text = ""
        self._conversation.start_message("user", text)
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


def main() -> int:
    """Launch the imgui-bundle chat client.

    Returns
    -------
    int
        Process exit status.
    """
    gui = HarnessGUI()
    runner_params = hello_imgui.RunnerParams()
    runner_params.app_window_params.window_title = "DearPyHarness"
    runner_params.app_window_params.window_geometry.size = (960, 720)
    runner_params.imgui_window_params.default_imgui_window_type = (
        hello_imgui.DefaultImGuiWindowType.no_default_window
    )
    runner_params.ini_disable = True
    runner_params.imgui_window_params.remember_theme = False
    runner_params.imgui_window_params.tweaked_theme.theme = (
        hello_imgui.ImGuiTheme_.so_dark_accent_blue
    )
    runner_params.callbacks.show_gui = gui.render
    runner_params.callbacks.before_exit = gui.close

    md_options = imgui_md.MarkdownOptions()
    md_options.hard_soft_breaks = True
    md_options.selectable_text = True

    add_ons = immapp.AddOnsParams()
    add_ons.with_markdown = True
    add_ons.with_markdown_options = md_options

    immapp.run(runner_params=runner_params, add_ons_params=add_ons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
