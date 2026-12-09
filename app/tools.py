"""Grokbot-style fast tools and persistent long-term memory for Mia."""

import ast
import html as html_lib
import ipaddress
import math
import operator
import re
import socket
import time
import urllib.parse
from datetime import datetime
from typing import Any, Optional

import httpx

TOOL_PROMPT = (
    " You have tools. To call one, reply with ONLY one JSON line and nothing else:\n"
    '{"tool":"web_search","query":"..."}\n'
    '{"tool":"web_news","query":"..."}\n'
    '{"tool":"web_fetch","url":"https://..."}\n'
    '{"tool":"wiki","topic":"..."}\n'
    '{"tool":"weather","city":"..."}\n'
    '{"tool":"calculate","expr":"..."}\n'
    '{"tool":"search_chats","query":"..."}\n'
    '{"tool":"remember","fact":"..."}\n'
    '{"tool":"recall","query":"..."}\n'
    '{"tool":"timer","seconds":300,"label":"..."}\n'
    '{"tool":"now"}\n'
    "After receiving the tool result, answer naturally out loud. Only use a tool when it truly helps."
)

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": lambda x, n=0: round(x, int(n)),
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": pow,
}

_SAFE_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id.lower() in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id.lower()]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _SAFE_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id.lower())
        if fn is None:
            raise ValueError(f"unsupported function: {node.func.id}")
        args = [_eval_ast(a) for a in node.args]
        return float(fn(*args))
    raise ValueError("unsupported expression")


def tool_calculate(expr: str) -> str:
    clean = (expr or "").strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not clean or len(clean) > 200:
        return "Invalid expression."
    try:
        tree = ast.parse(clean, mode="eval")
        val = _eval_ast(tree)
        if abs(val - round(val)) < 1e-9 and abs(val) < 1e15:
            return str(int(round(val)))
        return f"{val:.6g}"
    except Exception as e:  # noqa: BLE001
        return f"Calculation error: {e}"


def _strip_html(s: str) -> str:
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html_lib.unescape(s)).strip()


def _is_safe_url(url: str) -> bool:
    try:
        u = urllib.parse.urlparse(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            return False
        host = u.hostname.lower()
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or host.endswith(".local"):
            return False
        for info in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def tool_web_search(query: str, news: bool = False) -> str:
    q = (query or "").strip()
    if not q:
        return "Empty query."
    params = {"q": f"{q} news" if news else q}
    if news:
        params["df"] = "w"
    try:
        r = httpx.get(
            "https://html.duckduckgo.com/html/",
            params=params,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15"},
            follow_redirects=True,
        )
        html = r.text
    except Exception as e:  # noqa: BLE001
        return f"search failed: {e}"
    items = []
    blocks = re.split(r'<a[^>]+class="result__a"', html)
    for block in blocks[1:]:
        m = re.search(r'href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not m:
            continue
        url, title = m.group(1), _strip_html(m.group(2))
        sn = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        snippet = _strip_html(sn.group(1)) if sn else ""
        items.append(f"- {title}\n  {snippet[:220]}")
        if len(items) >= 4:
            break
    return "\n".join(items) if items else "No results."


def tool_web_fetch(url: str) -> str:
    if not _is_safe_url(url):
        return "Blocked unsafe or local URL."
    try:
        r = httpx.get(url, timeout=12, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"})
        return _strip_html(r.text)[:3500]
    except Exception as e:  # noqa: BLE001
        return f"fetch failed: {e}"


def tool_wiki(topic: str) -> str:
    t = (topic or "").strip()
    if not t:
        return "No topic given."
    slug = urllib.parse.quote(t.replace(" ", "_"))
    try:
        r = httpx.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            timeout=8,
            follow_redirects=True,
            headers={"User-Agent": "MiaLocalAssistant/1.0"},
        )
        if r.status_code == 200:
            j = r.json()
            extract = (j.get("extract") or "").strip()
            if extract:
                return f"{j.get('title', t)}: {extract[:1200]}"
    except Exception:  # noqa: BLE001
        pass
    return tool_web_search(f"wikipedia {t}")


_WMO_CODES = {
    0: "clear skies", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "icy fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 71: "light snow", 73: "snow",
    75: "heavy snow", 80: "rain showers", 81: "moderate showers", 82: "heavy showers",
    95: "thunderstorm",
}


def tool_weather(city: str) -> str:
    c = (city or "Copenhagen").strip()
    try:
        geo = httpx.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": c, "count": 1, "language": "en"},
            timeout=8,
        ).json()
        results = geo.get("results") or []
        if not results:
            return f"Could not find location: {c}"
        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        place = f"{loc['name']}, {loc.get('country', '')}".strip(", ")
        wx = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min",
                "timezone": "auto",
                "forecast_days": 1,
            },
            timeout=8,
        ).json()
        cur = wx.get("current") or {}
        daily = wx.get("daily") or {}
        cond = _WMO_CODES.get(cur.get("weather_code"), "mixed conditions")
        hi = (daily.get("temperature_2m_max") or [None])[0]
        lo = (daily.get("temperature_2m_min") or [None])[0]
        extra = f", high {hi:.0f}°C / low {lo:.0f}°C" if hi is not None and lo is not None else ""
        return (
            f"{place}: {cur.get('temperature_2m')}°C (feels like {cur.get('apparent_temperature')}°C), "
            f"{cond}, wind {cur.get('wind_speed_10m')} km/h{extra}."
        )
    except Exception as e:  # noqa: BLE001
        return f"Weather lookup failed: {e}"


def tool_search_chats(db, query: str) -> str:
    like = f"%{query}%"
    rows = db.q(
        "SELECT c.title, m.role, substr(m.content, 1, 200) AS snippet FROM messages m "
        "JOIN conversations c ON c.id = m.conversation_id WHERE m.content LIKE ? "
        "ORDER BY m.id DESC LIMIT 5",
        (like,),
    )
    return "\n".join(f"- [{r['title']}] {r['role']}: {r['snippet']}" for r in rows) or "No matching chats."


def tool_remember(db, fact: str, category: str = "general") -> str:
    clean = (fact or "").strip()[:300]
    if not clean:
        return "Nothing to remember."
    existing = db.one("SELECT id FROM memories WHERE lower(fact) = lower(?)", (clean,))
    if existing:
        db.x("UPDATE memories SET updated_at=? WHERE id=?", (time.time(), existing["id"]))
        return f"Already remembered: {clean}"
    db.x(
        "INSERT INTO memories (fact, category, created_at, updated_at) VALUES (?,?,?,?)",
        (clean, (category or "general")[:40], time.time(), time.time()),
    )
    return f"Saved to memory: {clean}"


def tool_recall(db, query: str = "") -> str:
    q = (query or "").strip()
    if q:
        rows = db.q(
            "SELECT fact, category FROM memories WHERE fact LIKE ? ORDER BY updated_at DESC LIMIT 8",
            (f"%{q}%",),
        )
    else:
        rows = db.q("SELECT fact, category FROM memories ORDER BY updated_at DESC LIMIT 8")
    return "\n".join(f"- {r['fact']}" for r in rows) or "No saved memories yet."


def memory_context(db, limit: int = 8) -> str:
    rows = db.q("SELECT fact FROM memories ORDER BY updated_at DESC LIMIT ?", (limit,))
    if not rows:
        return ""
    facts = "; ".join(r["fact"] for r in rows)
    return f" Things you remember about the user: {facts}."


def run_tool(db, call: dict) -> tuple[str, str, Optional[dict[str, Any]]]:
    """Execute a Mia tool call. Returns (status_label, result_text, optional_client_event)."""
    name = (call.get("tool") or call.get("name") or "").strip().lower()
    if name == "web_search":
        return "Searching the web", tool_web_search(str(call.get("query", ""))), None
    if name == "web_news":
        return "Checking the news", tool_web_search(str(call.get("query", "")), news=True), None
    if name == "web_fetch":
        return "Reading a web page", tool_web_fetch(str(call.get("url", ""))), None
    if name == "wiki":
        return "Checking Wikipedia", tool_wiki(str(call.get("topic") or call.get("query") or "")), None
    if name == "weather":
        return "Checking the weather", tool_weather(str(call.get("city") or call.get("location") or "")), None
    if name == "calculate":
        return "Calculating", tool_calculate(str(call.get("expr") or call.get("expression") or "")), None
    if name == "search_chats":
        return "Searching past chats", tool_search_chats(db, str(call.get("query", ""))), None
    if name == "remember":
        fact = str(call.get("fact") or call.get("text") or call.get("memory") or "")
        return "Remembering that", tool_remember(db, fact, str(call.get("category", "general"))), None
    if name == "recall":
        return "Checking memory", tool_recall(db, str(call.get("query", ""))), None
    if name == "timer":
        secs = max(5, min(86400, int(float(call.get("seconds") or call.get("duration") or 60))))
        label = str(call.get("label") or "Timer").strip()[:60]
        ev = {"type": "timer", "seconds": secs, "label": label}
        mins, rem = divmod(secs, 60)
        pretty = f"{mins}m {rem}s" if mins and rem else (f"{mins} minute{'s' if mins != 1 else ''}" if mins else f"{rem} seconds")
        return f"Setting timer ({pretty})", f"Timer set for {pretty} ({label}).", ev
    if name == "now":
        return "Checking the time", datetime.now().strftime("%A %d %B %Y, %H:%M"), None
    return "Unknown tool", f"Unknown tool: {name}", None
