"""Bridge local stdio-based ACP agents to a loopback WebSocket endpoint."""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hmac
import ipaddress
import json
import logging
import os
import ssl
import sys
import uuid
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

_LOGGER = logging.getLogger(__name__)
_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
_MAX_WORKSPACE_FILE_BYTES = 10 * 1024 * 1024
_ACP_PATH = "/acp"
_WORKSPACE_METHODS = {
    "_dearpyharness/workspace/new",
    "_dearpyharness/workspace/list",
    "_dearpyharness/workspace/upload",
    "_dearpyharness/workspace/delete",
}


class ACPBridge(ABC):
    """Expose a stdio ACP agent through a single-client WebSocket bridge.

    Parameters
    ----------
    host : str
        IP address on which to listen. Non-loopback addresses require TLS and a token.
    port : int
        TCP port on which to listen. Use 0 to request an ephemeral port.
    auth_token : str or None, optional
        Bearer token required from WebSocket clients.
    tls_cert : str or None, optional
        TLS certificate path.
    tls_key : str or None, optional
        TLS private key path.
    workspace_root : str, Path, or None, optional
        Host-side directory under which per-session workspaces are created.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str | None = None,
        tls_cert: str | None = None,
        tls_key: str | None = None,
        workspace_root: str | Path | None = None,
    ) -> None:
        """Validate and store listener settings.

        Parameters
        ----------
        host : str
            IP address on which to listen.
        port : int
            TCP port on which to listen.
        auth_token : str or None, optional
            Bearer token required from WebSocket clients.
        tls_cert : str or None, optional
            TLS certificate path.
        tls_key : str or None, optional
            TLS private key path.
        workspace_root : str, Path, or None, optional
            Host-side directory under which per-session workspaces are created.
        """
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError("host must be an IP address") from exc
        if not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        if (tls_cert is None) != (tls_key is None):
            raise ValueError("--tls-cert and --tls-key must be provided together")
        if not address.is_loopback:
            if len(auth_token or "") < 32:
                raise ValueError("non-loopback binding requires a 32-character DEARPYHARNESS_BRIDGE_TOKEN")
            if tls_cert is None:
                raise ValueError("non-loopback binding requires --tls-cert and --tls-key")

        ssl_context = None
        if tls_cert is not None and tls_key is not None:
            ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            try:
                ssl_context.load_cert_chain(tls_cert, tls_key)
            except (OSError, ssl.SSLError) as exc:
                raise ValueError(f"could not load TLS certificate and key: {exc}") from exc

        self.host = host
        self.port = port
        self.auth_token = auth_token
        self._ssl_context = ssl_context
        self._server: Server | None = None
        self._client_active = False
        default_workspace_root = Path(__file__).resolve().parents[3] / "playground"
        self._workspace_root = (
            Path(workspace_root).expanduser().resolve()
            if workspace_root is not None
            else default_workspace_root
        )
        self._workspaces: dict[str, Path] = {}

    @abstractmethod
    def agent_command(self) -> Sequence[str]:
        """Return the argument vector used to start the ACP agent.

        Returns
        -------
        Sequence[str]
            Executable and arguments for the ACP agent process.
        """

    async def start(self) -> Server:
        """Start the WebSocket listener.

        Returns
        -------
        Server
            Running WebSocket server.
        """
        if self._server is not None:
            raise RuntimeError("bridge is already running")

        self._server = await serve(
            self._handle_client,
            self.host,
            self.port,
            max_size=_MAX_MESSAGE_BYTES,
            ssl=self._ssl_context,
        )
        sockets = self._server.sockets or []
        if sockets:
            bound_port = sockets[0].getsockname()[1]
            display_host = f"[{self.host}]" if ":" in self.host else self.host
            scheme = "wss" if self._ssl_context is not None else "ws"
            _LOGGER.info("ACP bridge listening at %s://%s:%s%s", scheme, display_host, bound_port, _ACP_PATH)
        return self._server

    async def serve_forever(self) -> None:
        """Run the WebSocket listener until cancelled."""
        server = await self.start()
        try:
            await server.serve_forever()
        finally:
            await self.close()

    async def close(self) -> None:
        """Close the WebSocket listener and active client connections."""
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle_client(self, websocket: ServerConnection) -> None:
        """Validate a client and bridge its WebSocket to an ACP subprocess.

        Parameters
        ----------
        websocket : ServerConnection
            Accepted WebSocket connection.
        """
        if websocket.request.path != _ACP_PATH:
            await websocket.close(code=1008, reason=f"Use {_ACP_PATH}")
            return
        if websocket.request.headers.get("Origin"):
            await websocket.close(code=1008, reason="Browser-origin connections are not accepted")
            return
        if self.auth_token is not None:
            authorization = websocket.request.headers.get("Authorization", "")
            expected = f"Bearer {self.auth_token}"
            if not hmac.compare_digest(authorization, expected):
                await websocket.close(code=1008, reason="Unauthorized")
                return
        if self._client_active:
            await websocket.close(code=1013, reason="Only one ACP client is supported")
            return

        self._client_active = True
        try:
            await self._bridge_client(websocket)
        except asyncio.CancelledError:
            raise
        except Exception:
            _LOGGER.exception("ACP bridge client failed")
            with suppress(ConnectionClosed):
                await websocket.close(code=1011, reason="ACP bridge failed")
        finally:
            self._client_active = False

    async def _bridge_client(self, websocket: ServerConnection) -> None:
        """Relay ACP JSON-RPC messages between a client and agent subprocess.

        Parameters
        ----------
        websocket : ServerConnection
            Connected WebSocket client.
        """
        command = tuple(self.agent_command())
        if not command:
            raise RuntimeError("agent_command() returned an empty command")

        _LOGGER.info("Starting ACP agent: %s", command[0])
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_MAX_MESSAGE_BYTES,
        )
        if process.stdin is None or process.stdout is None or process.stderr is None:
            await self._stop_agent(process)
            raise RuntimeError("ACP agent pipes could not be created")

        stderr_task = asyncio.create_task(self._log_stderr(process.stderr))
        pumps = (
            asyncio.create_task(self._client_to_agent(websocket, process.stdin)),
            asyncio.create_task(self._agent_to_client(process.stdout, websocket)),
        )
        try:
            done, _ = await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in pumps:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pumps, return_exceptions=True)
            stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)
            await self._stop_agent(process)

    async def _client_to_agent(
        self,
        websocket: ServerConnection,
        stdin: asyncio.StreamWriter,
    ) -> None:
        """Forward JSON-RPC text frames to the agent's newline-delimited stdin.

        Parameters
        ----------
        websocket : ServerConnection
            Connected WebSocket client.
        stdin : asyncio.StreamWriter
            Agent process stdin stream.
        """
        async for frame in websocket:
            if not isinstance(frame, str):
                raise ValueError("ACP WebSocket messages must be text frames")
            message = json.loads(frame)
            if not isinstance(message, dict):
                raise ValueError("ACP messages must be JSON objects")
            method = message.get("method")
            if isinstance(method, str) and method in _WORKSPACE_METHODS:
                response = {"jsonrpc": "2.0", "id": message.get("id")}
                try:
                    response["result"] = self._handle_workspace_request(method, message.get("params"))
                except (ValueError, OSError, binascii.Error) as exc:
                    response["error"] = {"code": -32000, "message": str(exc)}
                await websocket.send(json.dumps(response, separators=(",", ":"), ensure_ascii=False))
                continue
            encoded = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
            stdin.write((encoded + "\n").encode("utf-8"))
            await stdin.drain()

    def _handle_workspace_request(self, method: str, params: Any) -> dict[str, Any]:
        """Handle a bridge-specific workspace operation.

        Parameters
        ----------
        method : str
            Workspace extension method.
        params : Any
            JSON-RPC parameters.

        Returns
        -------
        dict[str, Any]
            Result returned to the GUI.
        """
        if not isinstance(params, dict):
            params = {}

        if method == "_dearpyharness/workspace/new":
            self._workspace_root.mkdir(parents=True, exist_ok=True)
            workspace_id = uuid.uuid4().hex
            workspace_dir = self._workspace_root / f"session-{workspace_id}"
            workspace_dir.mkdir()
            self._workspaces[workspace_id] = workspace_dir
            _LOGGER.info("ACP session workspace: %s", workspace_dir)
            return {
                "workspace_id": workspace_id,
                "path": str(workspace_dir),
                "max_upload_bytes": _MAX_WORKSPACE_FILE_BYTES,
            }

        workspace_id = params.get("workspace_id")
        workspace_dir = self._workspaces.get(workspace_id) if isinstance(workspace_id, str) else None
        if workspace_dir is None:
            raise ValueError("Unknown workspace")

        if method == "_dearpyharness/workspace/list":
            files = [
                {"name": path.name, "size": path.stat().st_size}
                for path in sorted(workspace_dir.iterdir(), key=lambda item: item.name.casefold())
                if not path.is_symlink() and path.is_file()
            ]
            return {"files": files}

        name = params.get("name")
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or ":" in name
            or "\x00" in name
            or any(ord(character) < 32 for character in name)
        ):
            raise ValueError("File name must be a simple name without directory separators")
        file_path = workspace_dir / name

        if method == "_dearpyharness/workspace/upload":
            encoded_data = params.get("data")
            if not isinstance(encoded_data, str):
                raise ValueError("Upload data must be base64 text")
            if len(encoded_data) > 4 * ((_MAX_WORKSPACE_FILE_BYTES + 2) // 3):
                raise ValueError(f"File exceeds {_MAX_WORKSPACE_FILE_BYTES} byte upload limit")
            try:
                data = base64.b64decode(encoded_data, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("Upload data must be valid base64") from exc
            if len(data) > _MAX_WORKSPACE_FILE_BYTES:
                raise ValueError(f"File exceeds {_MAX_WORKSPACE_FILE_BYTES} byte upload limit")
            try:
                with file_path.open("xb") as destination:
                    destination.write(data)
            except FileExistsError as exc:
                raise ValueError(f"A workspace file named {name!r} already exists") from exc
            return {"name": name, "size": len(data)}

        if method == "_dearpyharness/workspace/delete":
            if file_path.is_symlink() or not file_path.is_file():
                raise ValueError(f"No workspace file named {name!r}")
            file_path.unlink()
            return {"name": name}

        raise ValueError("Unsupported workspace operation")

    async def _agent_to_client(
        self,
        stdout: asyncio.StreamReader,
        websocket: ServerConnection,
    ) -> None:
        """Forward newline-delimited agent messages to the WebSocket client.

        Parameters
        ----------
        stdout : asyncio.StreamReader
            Agent process stdout stream.
        websocket : ServerConnection
            Connected WebSocket client.
        """
        while line := await stdout.readline():
            text = line.decode("utf-8").rstrip("\r\n")
            if not text:
                continue
            message = json.loads(text)
            if not isinstance(message, dict):
                raise ValueError("ACP agent wrote a non-object message to stdout")
            await websocket.send(text)

    async def _log_stderr(self, stderr: asyncio.StreamReader) -> None:
        """Forward agent diagnostics to this process's logger.

        Parameters
        ----------
        stderr : asyncio.StreamReader
            Agent process stderr stream.
        """
        async for line in stderr:
            _LOGGER.info("ACP agent: %s", line.decode("utf-8", errors="replace").rstrip())

    async def _stop_agent(self, process: asyncio.subprocess.Process) -> None:
        """Close the agent stdin and stop it if it does not exit promptly.

        Parameters
        ----------
        process : asyncio.subprocess.Process
            Agent subprocess to stop.
        """
        if process.stdin is not None and not process.stdin.is_closing():
            process.stdin.close()
            with suppress(Exception):
                await asyncio.wait_for(process.stdin.wait_closed(), timeout=1.0)

        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except TimeoutError:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()


class DevinACPBridge(ACPBridge):
    """Bridge the local ``devin acp`` stdio server over WebSocket."""

    def agent_command(self) -> Sequence[str]:
        """Return the Devin ACP server command.

        Returns
        -------
        Sequence[str]
            Devin executable, ACP subcommand, and model selection.
        """
        return ("devin", "acp", "--model", "gpt-6-luna-none")


_ACP_BRIDGE_TYPES: dict[str, type[ACPBridge]] = {"devin": DevinACPBridge}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected ACP WebSocket bridge.

    Parameters
    ----------
    argv : Sequence[str] or None, optional
        Command-line arguments. Defaults to ``sys.argv``.

    Returns
    -------
    int
        Process exit status.
    """
    parser = argparse.ArgumentParser(
        description="Expose an ACP stdio agent over WebSocket; secure non-loopback binds with TLS and a token.",
        epilog="For remote binds, set DEARPYHARNESS_BRIDGE_TOKEN to a random token of at least 32 characters.",
    )
    parser.add_argument(
        "--acp-type",
        choices=tuple(_ACP_BRIDGE_TYPES),
        default="devin",
        help="ACP agent type (available: devin)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="IP address to bind (default: 127.0.0.1)",
    )
    parser.add_argument("--port", type=int, default=8765, help="TCP port to bind (default: 8765)")
    parser.add_argument("--tls-cert", help="TLS certificate file (required for non-loopback binds)")
    parser.add_argument("--tls-key", help="TLS private key file (required for non-loopback binds)")
    parser.add_argument(
        "--workspace-root",
        type=Path,
        help="Host-side parent directory for session workspaces (default: <repo>/playground)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(levelname)s %(message)s")
    try:
        bridge_type = _ACP_BRIDGE_TYPES[args.acp_type]
        bridge = bridge_type(
            host=args.host,
            port=args.port,
            auth_token=os.environ.get("DEARPYHARNESS_BRIDGE_TOKEN"),
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            workspace_root=args.workspace_root,
        )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        asyncio.run(bridge.serve_forever())
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
