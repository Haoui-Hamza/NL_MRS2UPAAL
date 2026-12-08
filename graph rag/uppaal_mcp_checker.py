#!/usr/bin/env python3
"""
Syntax/type-check UPPAAL queries against the scenario models through the UPPAAL MCP
server (uppaal_mcp, tool `check_syntax`, backed by verifyta).

The MCP server only accepts models inside <workspace>/models/, so this module keeps a
dedicated workspace at uppaal-ground/mcp_workspace/ whose models/ folder holds copies
of dataset/*.xml (with the embedded <queries> block removed).

Usage as a script:
  python uppaal_mcp_checker.py --setup              # (re)build mcp_workspace/models
  python uppaal_mcp_checker.py --check-references   # sanity check: reference properties
  python uppaal_mcp_checker.py scenario_001 "A[] not deadlock"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
import xml.etree.ElementTree as ET
from typing import Any, Dict, Optional, Tuple

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(HERE, "dataset")
WORKSPACE = os.path.join(HERE, "mcp_workspace")

UPPAAL_MCP_BIN = os.getenv("UPPAAL_MCP_BIN", "/home/user/Desktop/Projects/uppaal_mcp/.venv/bin/uppaal-mcp")
VERIFYTA = os.getenv("VERIFYTA", "/home/user/Desktop/uppaal-5.0.0-linux64/bin/verifyta")


def setup_workspace(dataset_dir: str = DATASET_DIR, workspace: str = WORKSPACE) -> int:
    """Copy dataset/*.xml into <workspace>/models/, stripping embedded <queries>."""
    models_dir = os.path.join(workspace, "models")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.join(workspace, "queries", "candidates"), exist_ok=True)
    n = 0
    for f in sorted(os.listdir(dataset_dir)):
        if not f.endswith(".xml"):
            continue
        src = os.path.join(dataset_dir, f)
        with open(src, encoding="utf-8") as fh:
            header = fh.read().split("<nta>", 1)[0]  # keep <?xml ...?> + DOCTYPE
        root = ET.parse(src).getroot()
        for q in root.findall("queries"):
            root.remove(q)
        with open(os.path.join(models_dir, f), "w", encoding="utf-8") as out:
            out.write(header + ET.tostring(root, encoding="unicode") + "\n")
        n += 1
    return n


class UppaalMCPChecker:
    """Synchronous wrapper around one long-lived uppaal-mcp stdio session."""

    def __init__(self, workspace: str = WORKSPACE, server_bin: str = UPPAAL_MCP_BIN, verifyta: str = VERIFYTA):
        self.params = StdioServerParameters(
            command=server_bin,
            args=[],
            env={**os.environ, "UPPAAL_WORKSPACE": workspace, "VERIFYTA": verifyta},
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._session: Optional[ClientSession] = None
        self._stop: Optional[asyncio.Event] = None
        self._ready = threading.Event()
        self._runner = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        if not self._ready.wait(timeout=30):
            raise RuntimeError("uppaal-mcp server did not start")
        if self._runner.done() and self._runner.exception():
            raise self._runner.exception()

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        try:
            async with stdio_client(self.params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()
        finally:
            self._ready.set()

    def _call(self, tool: str, args: Dict[str, Any], timeout: float = 120) -> Dict[str, Any]:
        if self._session is None:
            raise RuntimeError("uppaal-mcp session not available")
        fut = asyncio.run_coroutine_threadsafe(self._session.call_tool(tool, args), self._loop)
        res = fut.result(timeout=timeout)
        if getattr(res, "structuredContent", None):
            data = res.structuredContent
            # FastMCP wraps non-object returns as {"result": ...}
            return data.get("result", data) if isinstance(data, dict) and set(data) == {"result"} else data
        text = "".join(getattr(c, "text", "") for c in res.content)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"status": "error", "message": text}

    def check_syntax(self, model: str, query: str) -> Dict[str, Any]:
        return self._call("check_syntax", {"model": model, "query_text": query})

    def validate(self, model: str, query: str) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """Return (valid, error_message, raw_mcp_result) for one query."""
        if not query or not query.strip():
            return False, "Empty query", {}
        # One query per call: newlines would be read as separate queries.
        one_line = " ".join(query.split())
        try:
            res = self.check_syntax(model, one_line)
        except Exception as e:  # transport / timeout
            return False, f"uppaal-mcp call failed: {e}", {}
        if res.get("status") == "ok" and res.get("queries_ok") is True:
            return True, None, res
        if res.get("model_ok") is False:
            return False, "MODEL does not compile: " + "; ".join(e.get("message", "") for e in res.get("errors", [])), res
        msgs = [e.get("message", "") for e in res.get("errors", [])] or [res.get("message", "validation failed")]
        return False, "; ".join(m for m in msgs if m), res

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
        try:
            self._runner.result(timeout=10)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self) -> "UppaalMCPChecker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _check_references() -> None:
    """Sanity check: every model compiles and every reference property type-checks."""
    total = bad = 0
    with UppaalMCPChecker() as chk:
        for f in sorted(os.listdir(DATASET_DIR)):
            if not f.endswith(".json"):
                continue
            sc = json.load(open(os.path.join(DATASET_DIR, f)))
            model = os.path.splitext(sc.get("uppaal_model") or f.replace(".json", ".xml"))[0]
            for q in sc.get("reference_properties", []):
                total += 1
                ok, err, _ = chk.validate(model, q)
                if not ok:
                    bad += 1
                    print(f"  ✗ {model}: {q}\n      {err}")
    print(f"reference properties: {total - bad}/{total} valid")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--check-references", action="store_true")
    ap.add_argument("model", nargs="?")
    ap.add_argument("query", nargs="?")
    a = ap.parse_args()
    if a.setup:
        print(f"copied {setup_workspace()} models into {WORKSPACE}/models")
    if a.check_references:
        _check_references()
    if a.model and a.query:
        with UppaalMCPChecker() as c:
            print(c.validate(a.model, a.query))
