"""CLI and listener validation tests for ACP bridges."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from websockets.asyncio.client import connect

from dearpyharness.tools.bridges import ACPBridge, DevinACPBridge, main


class _DummyBridge(ACPBridge):
    """Bridge with an inert subprocess for workspace tests."""

    def agent_command(self) -> Sequence[str]:
        """Return a process that waits until the bridge closes its stdin."""
        return (sys.executable, "-u", "-c", "import sys; sys.stdin.buffer.read()")


class WorkspaceBridgeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    """Exercise workspace file operations through a live local bridge."""

    async def _workspace_request(
        self,
        websocket: Any,
        request_id: int,
        operation: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Send a bridge workspace request and receive its JSON-RPC response."""
        await websocket.send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": f"_dearpyharness/workspace/{operation}",
                    "params": params,
                }
            )
        )
        return json.loads(await asyncio.wait_for(websocket.recv(), timeout=10))

    async def test_workspace_file_operations(self) -> None:
        """Create, upload, list, and delete a binary file through the bridge."""
        with TemporaryDirectory() as temporary_root:
            workspace_root = Path(temporary_root) / "test-playground"
            bridge = _DummyBridge(port=0, workspace_root=workspace_root)
            server = await bridge.start()
            port = server.sockets[0].getsockname()[1]
            try:
                async with connect(f"ws://127.0.0.1:{port}/acp") as websocket:
                    first = await self._workspace_request(websocket, 1, "new", {})
                    second = await self._workspace_request(websocket, 2, "new", {})
                    first_path = Path(first["result"]["path"])
                    second_path = Path(second["result"]["path"])
                    self.assertTrue(first_path.is_dir())
                    self.assertTrue(second_path.is_dir())
                    self.assertEqual(first_path.parent, bridge._workspace_root)
                    self.assertNotEqual(first_path, second_path)
                    self.assertNotEqual(
                        first["result"]["workspace_id"],
                        second["result"]["workspace_id"],
                    )

                    workspace_id = first["result"]["workspace_id"]
                    empty_list = await self._workspace_request(
                        websocket,
                        3,
                        "list",
                        {"workspace_id": workspace_id},
                    )
                    self.assertEqual(empty_list["result"]["files"], [])

                    contents = b"\x00\xffbinary workspace data\n"
                    uploaded = await self._workspace_request(
                        websocket,
                        4,
                        "upload",
                        {
                            "workspace_id": workspace_id,
                            "name": "sample.bin",
                            "data": base64.b64encode(contents).decode("ascii"),
                        },
                    )
                    self.assertEqual(uploaded["result"]["size"], len(contents))
                    self.assertEqual((first_path / "sample.bin").read_bytes(), contents)

                    duplicate = await self._workspace_request(
                        websocket,
                        5,
                        "upload",
                        {
                            "workspace_id": workspace_id,
                            "name": "sample.bin",
                            "data": base64.b64encode(b"replacement").decode("ascii"),
                        },
                    )
                    self.assertIn("error", duplicate)
                    self.assertEqual((first_path / "sample.bin").read_bytes(), contents)

                    listed = await self._workspace_request(
                        websocket,
                        6,
                        "list",
                        {"workspace_id": workspace_id},
                    )
                    self.assertEqual(listed["result"]["files"], [{"name": "sample.bin", "size": len(contents)}])

                    traversal = await self._workspace_request(
                        websocket,
                        7,
                        "upload",
                        {
                            "workspace_id": workspace_id,
                            "name": "../outside.bin",
                            "data": base64.b64encode(contents).decode("ascii"),
                        },
                    )
                    self.assertIn("error", traversal)
                    self.assertFalse((workspace_root / "outside.bin").exists())

                    removed = await self._workspace_request(
                        websocket,
                        8,
                        "delete",
                        {"workspace_id": workspace_id, "name": "sample.bin"},
                    )
                    self.assertEqual(removed["result"]["name"], "sample.bin")
                    final_list = await self._workspace_request(
                        websocket,
                        9,
                        "list",
                        {"workspace_id": workspace_id},
                    )
                    self.assertEqual(final_list["result"]["files"], [])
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
