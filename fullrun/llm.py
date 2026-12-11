"""Local LLM (Ollama) for the run's build decisions: which items to pick up, which stat a scroll
raises, which mutation to take. The fights and the route stay with the L1 modules.

    llm = LocalLLM()                    # Ollama on 127.0.0.1:11434, model gemma4:e4b
    ans = llm.ask(system, user)         # -> dict parsed from the model's JSON answer

Every call is kept in llm.log (prompt, answer, seconds) for the run's trace.
Measured 2026-12-10 (RTX 5080, gemma4:e4b): ~4 s a call with thinking, 0.4 s without; the first
call loads the model (~1 min).
"""
import json
import time
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "gemma4:e4b"


class LocalLLM:
    def __init__(self, model=MODEL, url=OLLAMA_URL, think=True, temperature=0.2, timeout=300, num_ctx=16384):
        # num_ctx: Ollama's default context cut the mutation prompt (58 offers, ~8 k chars of
        # Chinese) and the answer came back empty
        self.model, self.url, self.think, self.num_ctx = model, url, think, num_ctx
        self.temperature, self.timeout = temperature, timeout
        self.log = []

    def ask(self, system, user):
        req = dict(model=self.model, stream=False, format="json", think=self.think,
                   options=dict(temperature=self.temperature, num_ctx=self.num_ctx),
                   messages=[dict(role="system", content=system), dict(role="user", content=user)])
        t = time.perf_counter()
        r = urllib.request.urlopen(urllib.request.Request(
            self.url, data=json.dumps(req).encode(), headers={"Content-Type": "application/json"}),
            timeout=self.timeout)
        d = json.load(r)
        text = d["message"]["content"]
        try:
            ans = json.loads(text)
        except json.JSONDecodeError:
            ans = {}
        self.log.append(dict(system=system, user=user, answer=text, s=round(time.perf_counter() - t, 1)))
        return ans
