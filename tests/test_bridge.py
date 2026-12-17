"""CLI and listener validation tests for ACP bridges."""

from __future__ import annotations

import asyncio
import json
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from websockets.asyncio.client import connect

from dearpyharness.tools.bridges import ACPBridge, DevinACPBridge, main


class _DummyBridge(ACPBridge):
    """Bridge with an inert subprocess for workspace tests."""

    def agent_command(self) -> Sequence[str]:
        """Return a process that waits until the bridge closes its stdin."""
        return (sys.executable, "-u", "-c", "import sys; sys.stdin.buffer.read()")


class WorkspaceBridgeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """Exercise workspace creation through a live local bridge."""

    async def test_workspace_request_creates_unique_folders(self) -> None:
        """Create and return workspaces over the bridge's WebSocket endpoint."""
        with TemporaryDirectory() as temporary_root:
            workspace_root = Path(temporary_root) / "test-playground"
            bridge = _DummyBridge(port=0, workspace_root=workspace_root)
            server = await bridge.start()
            port = server.sockets[0].getsockname()[1]
            try:
                async with connect(f"ws://127.0.0.1:{port}/acp") as websocket:
                    paths = []
                    for request_id in (1, 2):
                        await websocket.send(
                            json.dumps(
                                {
                                    "jsonrpc": "2.0",
                                    "id": request_id,
                                    "method": "_dearpyharness/workspace/new",
                                    "params": {},
                                }
                            )
                        )
                        response = json.loads(await asyncio.wait_for(websocket.recv(), timeout=10))
                        self.assertEqual(response["id"], request_id)
                        path = Path(response["result"]["path"])
                        self.assertTrue(path.is_dir())
                        self.assertEqual(path.parent, bridge._workspace_root)
                        paths.append(path)
                    self.assertNotEqual(paths[0], paths[1])
            finally:
                await bridge.close()


class BridgeTests(unittest.TestCase):
    """Exercise bridge CLI validation."""

    def test_devin_bridge_requires_security_for_remote_bind(self) -> None:
        """Require a token and TLS before the Devin bridge listens remotely."""
        with self.assertRaises(ValueError):
            DevinACPBridge(host="0.0.0.0")
        with self.assertRaises(ValueError):
            DevinACPBridge(host="0.0.0.0", auth_token="t" * 32)

    def test_bridge_rejects_unknown_acp_type(self) -> None:
        """Reject ACP types that are not registered."""
        with self.assertRaises(SystemExit) as error:
            main(["--acp-type", "unknown"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
