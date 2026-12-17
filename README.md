# DearPyHarness

A small Dear PyGui chat harness intended to connect to pluggable ACP backends. File/figure attachments and light customization are future ideas.

Implemented: a minimal Dear PyGui chat client and a WebSocket-to-stdio bridge for `devin acp --model gpt-6-luna-none`. Start the bridge with `dearpyharness-acp-bridge` and the client with `dearpyharness-gui`. The bridge defaults to loopback; remote binds require TLS files and a random `DEARPYHARNESS_BRIDGE_TOKEN` of at least 32 characters.

## Session Working Directory

When connecting, the GUI sends its current working directory as `cwd` in the ACP `session/new` request. ACP interprets this path on the agent host (the machine running the bridge and `devin acp`), and the bridge forwards it unchanged. This sends only a path; it does not copy or share the GUI's files.

This works when that path is also valid on the ACP host, as in a local setup. With the GUI and bridge on different machines, the GUI's path may not exist on the host. The GUI currently has no separate setting for an ACP-host working directory, so remote setups with different path layouts are not reliably supported.