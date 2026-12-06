"""
Talks to the Blender MCP server (official Blender Lab MCP, Blender 5.1+) with the Python `mcp` SDK.
Tool names and argument names are DISCOVERED at run time, because they differ between servers/versions.
Configure the server command in settings (see README): e.g. {"command": "uvx", "args": ["blender-mcp"]}.
"""
import asyncio
import json
import os
import re
import tempfile

CODE_TOOL_HINTS = ("execute_blender_code", "execute_code", "run_python", "execute_python", "python")
CODE_ARG_HINTS = ("code", "script", "python", "source")


def _pick_tool(tools):
    names = [t.name for t in tools]
    for hint in CODE_TOOL_HINTS:
        for t in tools:
            if t.name == hint:
                return t
    for hint in CODE_TOOL_HINTS:
        for t in tools:
            if hint in t.name.lower() and "cli" not in t.name.lower():
                return t
    raise RuntimeError("No tool that runs Python was found. Tools offered: %s" % ", ".join(names))


def _schema(tool):
    """mcp 1.x calls it inputSchema, mcp 2.x input_schema."""
    return getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}


def _pick_arg(tool):
    props = (_schema(tool).get("properties") or {})
    for hint in CODE_ARG_HINTS:
        if hint in props:
            return hint
    for name in props:
        if any(h in name.lower() for h in CODE_ARG_HINTS):
            return name
    if len(props) == 1:
        return next(iter(props))
    raise RuntimeError("Could not tell which argument takes the code. Schema: %s" % json.dumps(props)[:300])


def _text(result):
    parts = []
    for c in getattr(result, "content", []) or []:
        parts.append(getattr(c, "text", None) or "[%s]" % getattr(c, "type", "data"))
    return "\n".join(parts)


async def _session(server, fn):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=server["command"], args=list(server.get("args", [])),
                                   env=server.get("env") or None)
    # Jupyter replaces sys.stderr with an object that has no fileno(), which breaks the subprocess start
    # ("fileno" error). Give the server a real file for its error output instead.
    log_path = os.path.join(tempfile.gettempdir(), "stage_atlas_mcp_server.log")
    with open(log_path, "w") as errlog:
        return await _open(params, errlog, fn)


async def _open(params, errlog, fn):
    from mcp import ClientSession
    from mcp.client.stdio import stdio_client
    async with stdio_client(params, errlog=errlog) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await fn(session)


def _root_message(exc):
    """Dig the real error out of nested ExceptionGroups (the mcp client wraps everything in them)."""
    subs = getattr(exc, "exceptions", None)
    while subs:
        exc = subs[0]
        subs = getattr(exc, "exceptions", None)
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return TIMEOUT_HINT
    return "%s: %s" % (type(exc).__name__, str(exc)[:300])


TIMEOUT_HINT = ("Blender did not answer in time. Usual causes: a dialog or menu is open in Blender, Blender is busy or in the "
                "middle of rendering, the MCP add-on server was stopped, or this MCP server is attached to a different Blender window. "
                "Click once inside the Blender window, make sure nothing is open, restart the add-on server, then try Add test cube first.")


def _run(coro):
    try:
        return _run_inner(coro)
    except (asyncio.TimeoutError, TimeoutError):
        raise RuntimeError(TIMEOUT_HINT) from None


def _run_inner(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            return asyncio.run(coro)
        except BaseException as exc:
            if getattr(exc, "exceptions", None):
                raise RuntimeError(_root_message(exc)) from None
            raise
    # Inside Jupyter an event loop is already running: use a worker thread.
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        try:
            return pool.submit(asyncio.run, coro).result()
        except BaseException as exc:
            if getattr(exc, "exceptions", None):
                raise RuntimeError(_root_message(exc)) from None
            raise


def list_tools(server):
    async def go(session):
        res = await session.list_tools()
        return [{"name": t.name, "description": (t.description or "")[:160],
                 "args": list((_schema(t).get("properties") or {}).keys())} for t in res.tools]
    return _run(_session(server, go))


def run_blender_code(server, code, timeout=300):
    async def go(session):
        res = await session.list_tools()
        tool = _pick_tool(res.tools)
        arg = _pick_arg(tool)
        out = await asyncio.wait_for(session.call_tool(tool.name, {arg: code}), timeout=timeout)
        text = _text(out)
        if getattr(out, "isError", False) or getattr(out, "is_error", False):
            raise RuntimeError("Blender reported an error: " + text[:800])
        return {"tool": tool.name, "arg": arg, "output": text}
    return _run(_session(server, go))


ERROR_WORDS = ("STAGEATLAS_ERROR", "traceback (most recent call last)", "error executing code", "\"status\": \"error\"", "'status': 'error'")


def _looks_failed(text):
    low = (text or "").lower()
    return any(w.lower() in low for w in ERROR_WORDS) or low.strip().startswith("error")


def _part_label(code):
    first = (code or "").split("\n", 1)[0]
    return first.replace("# StageAtlas part:", "").strip() if first.startswith("# StageAtlas part:") else "unlabelled"


def run_blender_codes(server, codes, timeout=180, progress=None):
    """Run several scripts one after another in ONE MCP session. Stops at the first one that reports an error."""
    async def go(session):
        res = await session.list_tools()
        tool = _pick_tool(res.tools)
        arg = _pick_arg(tool)
        outputs, confirmed = [], False
        for n, code in enumerate(codes):
            try:
                out = await asyncio.wait_for(session.call_tool(tool.name, {arg: code}), timeout=timeout)
            except Exception as exc:
                raise RuntimeError("Blender stopped answering in part %d of %d (%s): %s\nIf Blender closed, it probably crashed on this part. "
                                   "Its crash report is in the Windows temp folder (blender.crash.txt)." % (n + 1, len(codes), _part_label(code), exc))
            text = _text(out)
            outputs.append(text)
            if progress:
                progress(n + 1, len(codes))
            if getattr(out, "isError", False) or getattr(out, "is_error", False) or _looks_failed(text):
                raise RuntimeError("Blender reported an error in part %d of %d (%s):\n%s" % (n + 1, len(codes), _part_label(code), text[-1200:]))
            confirmed = confirmed or "STAGEATLAS_OK" in text
        # Read back: ask Blender to count what is in the StageAtlas collection.
        verify_text = ""
        try:
            vcode = ("import bpy\n"
                     "c = bpy.data.collections.get('StageAtlas')\n"
                     "print('VERIFY: no collection StageAtlas' if c is None else "
                     "'VERIFY: collection StageAtlas has %d objects, %d lights' % (len(c.objects), len([o for o in c.objects if o.type == 'LIGHT'])))\n")
            vout = await asyncio.wait_for(session.call_tool(tool.name, {arg: vcode}), timeout=60)
            verify_text = _text(vout)
        except Exception as exc:
            verify_text = "Could not read back: %s" % exc
        # Second opinion: ask Blender what is in the scene, if the server offers a scene tool.
        seen = None
        info_tool = next((t for t in res.tools if t.name == "get_scene_info"), None)
        if info_tool is not None:
            try:
                info = _text(await asyncio.wait_for(session.call_tool(info_tool.name, {}), timeout=60))
                seen = ("Spot_" in info) or ("Stage_floor" in info) or ("StageAtlas" in info)
            except Exception:
                seen = None
        return {"tool": tool.name, "arg": arg, "parts": len(codes), "confirmed_by_output": confirmed,
                "confirmed_by_scene": seen, "output": outputs[-1][-400:], "verify": verify_text[-300:]}
    return _run(_session(server, go))


PING_CODE = """
import bpy
col = bpy.data.collections.get('StageAtlas_ping')
if col is None:
    col = bpy.data.collections.new('StageAtlas_ping')
    bpy.context.scene.collection.children.link(col)
me = bpy.data.meshes.new('StageAtlas_ping_mesh')
v = [(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0),(-1,-1,2),(1,-1,2),(1,1,2),(-1,1,2)]
f = [(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)]
me.from_pydata(v, [], f)
me.update()
ob = bpy.data.objects.new('StageAtlas_ping_cube', me)
col.objects.link(ob)
print('STAGEATLAS_OK test cube added')
"""


def ping(server):
    return run_blender_codes(server, [PING_CODE])


def check(server):
    """Connection test: lists the tools and, if the server offers it, asks the Blender add-on for its status."""
    async def go(session):
        res = await session.list_tools()
        tools = [{"name": t.name, "args": list((_schema(t).get("properties") or {}).keys())} for t in res.tools]
        status = ""
        for name in ("get_addon_status", "get_scene_info"):
            if any(t["name"] == name for t in tools):
                try:
                    out = await asyncio.wait_for(session.call_tool(name, {}), timeout=20)
                    status = "%s -> %s" % (name, _text(out)[:500])
                except Exception as exc:
                    status = "%s -> no answer (%s)" % (name, type(exc).__name__)
                break
        return tools, status
    try:
        tools, status = _run(_session(server, go))
    except Exception as exc:
        tail = ""
        try:
            with open(os.path.join(tempfile.gettempdir(), "stage_atlas_mcp_server.log")) as f:
                tail = f.read()[-400:].strip()
        except Exception:
            pass
        return {"ok": False, "error": (str(exc)[:300] or type(exc).__name__) + (("\nServer said: " + tail) if tail else "")}

    class _T:
        def __init__(self, d):
            self.name, self.inputSchema = d["name"], {"properties": {a: {} for a in d["args"]}}
    try:
        t = _pick_tool([_T(d) for d in tools])
        return {"ok": True, "tools": [d["name"] for d in tools], "code_tool": t.name, "status": status}
    except Exception as exc:
        return {"ok": False, "tools": [d["name"] for d in tools], "error": str(exc)}
