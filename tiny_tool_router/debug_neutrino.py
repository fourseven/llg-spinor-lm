import json, subprocess, time, urllib.request
from pathlib import Path
from openai import OpenAI

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router")
FERMION_BIN = str(ROOT / ".venv/bin/fermion")
PORT = 8012

with open(ROOT / "results/local_agent_suite_40.jsonl") as f:
    agent_40 = [json.loads(line) for line in f]

srv = subprocess.Popen(
    [FERMION_BIN, "serve", "neutrino-2", "--port", str(PORT), "--kv", "auto", "--effort", "low", "--temperature", "0"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
)
try:
    t0 = time.time()
    while time.time() - t0 < 180:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2.0)

    client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="fermion-local")
    for idx in [0, 10, 20, 30]:
        it = agent_40[idx]
        for eff in ("none", "low"):
            ts = time.time()
            resp = client.chat.completions.create(
                model="neutrino-2",
                messages=[m for m in it["messages"] if m["role"] != "tool"][:1],
                tools=it["tools"],
                temperature=0.0,
                max_tokens=512,
                extra_body={"reasoning_effort": eff},
            )
            ms = (time.time() - ts) * 1000
            m = resp.choices[0].message
            print(f"\n--- idx={idx} ({it['bucket']}) effort={eff} ({ms:.0f}ms) ---")
            print("  gold:", it["target_calls"])
            print("  tool_calls:", m.tool_calls)
            print("  content:", repr((m.content or "")[:250]))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=10)
    except Exception:
        srv.kill()
