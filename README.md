# DearPyHarness

A small Dear PyGui chat harness intended to connect to pluggable ACP backends. File/figure attachments and light customization are future ideas.

Implemented: a minimal Dear PyGui chat client and a WebSocket-to-stdio bridge for `devin acp --model gpt-6-luna-none`. Start the bridge with `dearpyharness-acp-bridge` and the client with `dearpyharness-gui`. The bridge defaults to loopback; remote binds require TLS files and a random `DEARPYHARNESS_BRIDGE_TOKEN` of at least 32 characters.