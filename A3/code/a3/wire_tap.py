"""
A transparent MCP stdio proxy that records every JSON-RPC message.

    python a3/wire_tap.py LOGFILE -- uv run python -m server.main

The client starts this script instead of the server. It starts the real
server as its own child, copies every line from client to server and back
unchanged, and appends each line to LOGFILE as

    {"dir": "client->server" | "server->client", "t": seconds, "msg": {...}}

Because it only relays bytes, it shows exactly what the MCP SDK puts on the
wire, which the SDK otherwise hides. Used by Parts B, C and D.
"""

import json
import subprocess
import sys
import threading
import time


def main() -> None:
    log_path = sys.argv[1]
    command = sys.argv[sys.argv.index("--") + 1:]
    start = time.time()
    lock = threading.Lock()
    log = open(log_path, "a", encoding="utf-8")

    server = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        bufsize=0,
    )

    def record(direction: str, raw: bytes) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            msg = {"unparsed": raw.decode("utf-8", "replace")}
        with lock:
            log.write(json.dumps({"dir": direction, "t": round(time.time() - start, 3),
                                  "msg": msg}, ensure_ascii=False) + "\n")
            log.flush()

    def server_to_client() -> None:
        for raw in iter(server.stdout.readline, b""):
            record("server->client", raw)
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()

    threading.Thread(target=server_to_client, daemon=True).start()

    # client -> server, on this thread. EOF from the client closes the server.
    for raw in iter(sys.stdin.buffer.readline, b""):
        record("client->server", raw)
        server.stdin.write(raw)
        server.stdin.flush()
    server.stdin.close()
    server.wait()


if __name__ == "__main__":
    main()
