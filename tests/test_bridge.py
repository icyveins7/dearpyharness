"""CLI and listener validation tests for ACP bridges."""

from __future__ import annotations

import unittest

from dearpyharness.tools.bridges import DevinACPBridge, main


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
