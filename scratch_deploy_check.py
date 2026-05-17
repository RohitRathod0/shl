"""
scratch_deploy_check.py — Rapid deployment-readiness smoke test.
Run: python scratch_deploy_check.py
Checks: routes, turn-cap, schema, catalog filtering, conversation_context.
"""
import sys, json, urllib.request, urllib.error

BASE = "http://localhost:8000"
PASS = "[PASS]"
FAIL = "[FAIL]"

def post_chat(messages, path="/chat"):
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps({"messages": messages}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        r = urllib.request.urlopen(req, timeout=60)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except Exception as exc:
        return 0, {"error": str(exc)}

results = []

def check(label, cond, detail=""):
    icon = PASS if cond else FAIL
    msg = f"  {icon}  {label}"
    if detail:
        msg += f"\n         {detail}"
    print(msg)
    results.append(cond)
    return cond

print("\n=== ROUTE CONTRACT ===")
# GET /health
try:
    r = urllib.request.urlopen(f"{BASE}/health", timeout=5)
    h = json.loads(r.read())
    check("GET /health -> {status:ok}", h.get("status") == "ok", str(h))
except Exception as e:
    check("GET /health", False, str(e))

# GET /api/v1/health
try:
    r = urllib.request.urlopen(f"{BASE}/api/v1/health", timeout=5)
    h2 = json.loads(r.read())
    check("GET /api/v1/health -> {status:ok}", h2.get("status") == "ok", str(h2))
except Exception as e:
    check("GET /api/v1/health", False, str(e))

print("\n=== TURN-CAP ENFORCEMENT ===")
nine_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(9)]
nine_msgs[0]["role"] = "user"
status, body = post_chat(nine_msgs)
check("9 messages rejected (422)", status == 422, f"status={status}")

# 8 messages — should NOT be rejected (may time out on LLM but not 422)
eight_msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"} for i in range(8)]
eight_msgs[0]["role"] = "user"
status8, _ = post_chat(eight_msgs)
check("8 messages accepted (not 422)", status8 != 422, f"status={status8}")

# assistant-first rejected
status_af, _ = post_chat([{"role": "assistant", "content": "hello"}])
check("Assistant-first message rejected (422)", status_af == 422, f"status={status_af}")

print("\n=== SCHEMA CONTRACT — POST /chat ===")
turn1 = [{"role": "user", "content": "I need assessments for a Java developer role"}]
status_s, resp = post_chat(turn1, "/chat")
if status_s == 200:
    required = {"reply", "recommendations", "end_of_conversation"}
    check("Response has all 3 required fields", required.issubset(resp.keys()), str(set(resp.keys())))
    check("reply is non-empty string", isinstance(resp.get("reply"), str) and len(resp.get("reply", "")) > 0)
    check("recommendations is a list", isinstance(resp.get("recommendations"), list))
    check("end_of_conversation is bool", isinstance(resp.get("end_of_conversation"), bool))
    if resp.get("recommendations"):
        rec = resp["recommendations"][0]
        check("First rec has name/url/test_type", all(k in rec for k in ["name","url","test_type"]))
        check("URL starts with shl.com", rec.get("url","").startswith("https://www.shl.com/"))
else:
    check(f"POST /chat returned 200", False, f"got {status_s}: {str(resp)[:100]}")

print("\n=== /api/v1/chat ALIAS ===")
status_v, resp_v = post_chat(turn1, "/api/v1/chat")
check("POST /api/v1/chat also works", status_v == 200, f"status={status_v}")

print("\n=== CATALOG FILTERING ===")
sys.path.insert(0, ".")
from dotenv import load_dotenv; load_dotenv()
from app.config import get_settings
from catalog.loader import load_raw_catalog
from catalog.preprocessor import preprocess_catalog
settings = get_settings()
raw = load_raw_catalog(settings.catalog_path)
items = preprocess_catalog(raw)
solution_urls = [i.url for i in items if i.url.endswith("-solution/")]
check("No -solution/ URLs in filtered catalog", len(solution_urls) == 0,
      f"{len(solution_urls)} found: {solution_urls[:3]}")
check("Catalog has items", len(items) > 0, f"count={len(items)}")
print(f"         Filtered catalog size: {len(items)} items")

print("\n=== CONVERSATION CONTEXT MODULE ===")
try:
    from agent.conversation_context import requires_language_clarification, get_conversation_signals
    check("conversation_context imports OK", True)
    # Test language detection
    cc_msgs = [{"role":"user","content":"I need contact center agents for our Mumbai office"}]
    needs_lang = requires_language_clarification(cc_msgs)
    check("Contact center triggers language clarification", needs_lang, f"result={needs_lang}")
    # Technical role should not force language
    tech_msgs = [{"role":"user","content":"Hiring a senior Python backend developer"}]
    no_lang = not requires_language_clarification(tech_msgs)
    check("Generic tech role does NOT force language", no_lang, f"needs_lang={not no_lang}")
except ImportError as e:
    check("conversation_context imports OK", False, str(e))

print("\n=== SUMMARY ===")
passed = sum(results)
total = len(results)
print(f"  {passed}/{total} checks passed")
if passed == total:
    print("  READY TO DEPLOY")
else:
    print(f"  {total - passed} issues need fixing")
