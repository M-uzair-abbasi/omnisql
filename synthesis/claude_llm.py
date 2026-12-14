"""Claude calls for the OmniSQL data-synthesis pipeline (synthesis/pipeline.py).

The authors left an empty `llm_inference()` in each step ("implement it with your preferred LLM").
This module fills it with Claude, plus the bookkeeping a pipeline of thousands of calls needs:

- n samples per prompt. The paper samples 8 questions and 8 chain-of-thought solutions per prompt; the
  Claude API has no `n`, so a prompt is sent n times. The first copy goes alone and the other n-1 after
  it, so they read the prompt from the prompt cache (cached input costs about a tenth).
- Every reply is appended to a cache file the moment it arrives. Rerunning the same command (after a
  crash, Ctrl-C or a budget stop) reuses those replies instead of paying for them again.
- A spending cap (--budget): no new request starts once the run's total cost reaches it.
- Thinking off where the model allows it: the authors' prompts ask for the reasoning inside the reply
  ("Let's think step by step"), the way the open models they used wrote it.

Sampling: the paper samples at temperature 0.8. Current Claude models only run at their default
temperature (1.0); the API rejects other values. That is the one setting we cannot copy.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# USD per million tokens, Claude API list prices (cached 2026-10-06). Cache writes cost 1.25x input,
# cache reads the listed rate. Used to report and cap spending, not for billing.
PRICES = {
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.20},
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
}
# If a refusal fallback answers on a model not listed above, count it at Opus-4.8 rates (an upper bound).
UNKNOWN_MODEL_PRICE = {"in": 5.00, "out": 25.00, "cache_read": 0.50}
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CHUNK = 48  # prompts per round: first copies, then the remaining copies while the cache is warm


def thinking_settings(model: str) -> dict:
    """Request fields that keep each model's thinking as small as it allows."""
    if model == "claude-haiku-5-5":
        return {"thinking": {"type": "disabled"}}  # allowed at effort medium (Haiku 5.5's default)
    if model == "claude-sonnet-5-5":
        return {"thinking": {"type": "between_tools"}}  # Sonnet 5.5's "off" (allowed at effort high or below)
    if model == "claude-opus-5-5":
        return {"output_config": {"effort": "low"}}  # Opus 5.5 cannot turn thinking off; low effort keeps it short
    raise ValueError(f"no settings for {model}; choose one of {sorted(PRICES)}")


def cost_of(model: str, usage: dict) -> float:
    p = PRICES.get(model, UNKNOWN_MODEL_PRICE)
    return (usage["input"] * p["in"] + usage["cache_write"] * p["in"] * 1.25
            + usage["cache_read"] * p["cache_read"] + usage["output"] * p["out"]) / 1e6


def read_cache(path: Path) -> list[dict]:
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut short by a crash; that reply is simply requested again
    return records


class BudgetExceeded(RuntimeError):
    pass


class FatalAPIError(RuntimeError):
    pass


class ClaudeLLM:
    def __init__(self, cache_dir: Path, budget_usd: float, workers: int = 8):
        import anthropic  # only needed for real runs

        self.anthropic = anthropic
        # The SDK retries rate limits, overloads and connection errors itself, with backoff.
        self.client = anthropic.Anthropic(max_retries=8)
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.budget = budget_usd
        self.workers = workers
        self.lock = threading.Lock()
        self.spent = sum(r.get("cost_usd", 0.0) for f in cache_dir.glob("*.jsonl") for r in read_cache(f))
        self.failed = 0

    @staticmethod
    def key(model: str, prompt: str, sample: int, max_tokens: int) -> str:
        return hashlib.sha256(json.dumps([model, max_tokens, sample, prompt]).encode()).hexdigest()

    def generate(self, step: str, prompts: list, model: str, n: int = 1, max_tokens: int = 8000,
                 groups: list | None = None) -> list[list[str | None]]:
        """n replies per prompt (None where Claude declined or a call kept failing).

        A prompt is a string, or {"system": str, "content": [blocks]} with its own cache breakpoints.
        Requests in the same group share a prompt prefix: the first of each group is sent alone, the
        rest after it, so they read that prefix from the cache. Default group: the prompt itself.
        """
        thinking_settings(model)  # fail fast on an unsupported model
        cache_path = self.cache_dir / f"{step}.jsonl"
        cached = {r["key"]: r for r in read_cache(cache_path)}
        out: list[list[str | None]] = [[None] * n for _ in prompts]
        groups = groups if groups is not None else list(range(len(prompts)))
        pending: dict = defaultdict(list)  # group -> [(prompt index, sample, key)]
        for i, prompt in enumerate(prompts):
            for s in range(n):
                k = self.key(model, prompt, s, max_tokens)
                if k in cached:
                    out[i][s] = cached[k]["text"]
                else:
                    pending[groups[i]].append((i, s, k))
        todo = sum(len(v) for v in pending.values())
        print(f"[{step}] {len(prompts)} prompts x {n} = {len(prompts) * n} replies: "
              f"{len(prompts) * n - todo} saved earlier, {todo} to request from {model} "
              f"(spent so far ${self.spent:.2f} of ${self.budget:.2f})", flush=True)
        if not todo:
            return out

        done = 0
        order = list(pending)  # groups in order of first appearance
        pool = ThreadPoolExecutor(self.workers)
        try:
            for c in range(0, len(order), CHUNK):
                chunk = order[c:c + CHUNK]
                first = [pending[g][0] for g in chunk]
                rest = [job for g in chunk for job in pending[g][1:]]
                for wave in (first, rest):
                    futures = {pool.submit(self._call, model, prompts[i], max_tokens): (i, s, k) for i, s, k in wave}
                    for future in as_completed(futures):
                        i, s, k = futures[future]
                        record = future.result()  # BudgetExceeded / FatalAPIError propagate
                        done += 1
                        if record is not None:
                            record.update(key=k, sample=s, model_requested=model)
                            with self.lock, open(cache_path, "a", encoding="utf-8") as f:
                                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                            out[i][s] = record["text"]
                        if done % 25 == 0 or done == todo:
                            print(f"  [{step}] {done}/{todo} replies, spent ${self.spent:.2f}", flush=True)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return out

    def _call(self, model: str, prompt, max_tokens: int) -> dict | None:
        a = self.anthropic
        with self.lock:
            if self.spent >= self.budget:
                raise BudgetExceeded(f"spending reached the ${self.budget:.2f} budget; finished replies are "
                                     "saved. Raise --budget and rerun the same command to continue.")
        if isinstance(prompt, dict):
            request = {"system": prompt["system"], "messages": [{"role": "user", "content": prompt["content"]}]}
        else:
            request = {"messages": [{"role": "user", "content": prompt}]}
        try:
            with self.client.beta.messages.stream(
                model=model,
                max_tokens=max_tokens,
                **request,
                cache_control={"type": "ephemeral"},
                # If Claude declines for safety reasons, the API retries on a substitute model.
                betas=[FALLBACK_BETA],
                fallbacks="default",
                **thinking_settings(model),
            ) as stream:
                message = stream.get_final_message()
        except (a.AuthenticationError, a.PermissionDeniedError) as e:
            raise FatalAPIError(f"the API key was refused ({type(e).__name__}). Check ANTHROPIC_API_KEY in .env.") from e
        except (a.NotFoundError, a.BadRequestError) as e:
            raise FatalAPIError(f"{type(e).__name__}: {e.message}") from e  # includes "credit balance too low"
        except a.RateLimitError:
            self.failed += 1  # still rate-limited after the SDK's retries; rerunning retries it
            return None
        except (a.APIStatusError, a.APIConnectionError) as e:
            self.failed += 1
            print(f"  (one call failed after retries: {type(e).__name__}; rerun to retry it)", flush=True)
            return None

        usage = {
            "input": message.usage.input_tokens or 0,
            "output": message.usage.output_tokens or 0,
            "cache_write": getattr(message.usage, "cache_creation_input_tokens", 0) or 0,
            "cache_read": getattr(message.usage, "cache_read_input_tokens", 0) or 0,
        }
        served = getattr(message, "model", None) or model
        cost = cost_of(served, usage)
        with self.lock:
            self.spent += cost
        text = "".join(block.text for block in message.content if block.type == "text")
        return {
            "text": None if message.stop_reason == "refusal" else text,
            "stop_reason": message.stop_reason,
            "served_model": served,
            "usage": usage,
            "cost_usd": round(cost, 6),
        }


class MockLLM:
    """Wiring test with no API calls and no cost: replies shaped like real ones, built from each prompt."""

    spent = 0.0
    failed = 0

    def generate(self, step: str, prompts: list, model: str, n: int = 1, max_tokens: int = 0,
                 groups: list | None = None) -> list[list[str | None]]:
        print(f"[{step}] {len(prompts)} prompts x {n} (mock replies, no API calls)", flush=True)
        return [[self._reply(step, p, s) for s in range(n)] for p in prompts]

    @staticmethod
    def _reply(step: str, prompt, s: int) -> str:
        if isinstance(prompt, dict):  # a judge prompt: rate every criterion of its template "Good"
            criteria = re.findall(r'"([^"]+)": \["level", "explanation"\]', prompt["system"])
            return "Reasoning...\n```json\n" + json.dumps({c: ["Good", "mock"] for c in criteria}) + "\n```"
        tag = hashlib.sha256(prompt.encode()).hexdigest()[:6]
        if step == "1a_schema":  # reuse the schema of the prompt's own Demonstration 1
            # (the first marker pair in the prompt is inside the instructions, so match the JSON block)
            schema = re.search(r"\[START_DATABASE_SCHEMA\]\s*(\{.*?\})\s*\[END_DATABASE_SCHEMA\]", prompt, re.S).group(1)
            return (f"[START_DOMAIN]\nMock domain {tag}\n[END_DOMAIN]\n[START_SCENARIO]\nA mock scenario.\n"
                    f"[END_SCENARIO]\n[START_DATABASE_SCHEMA]{schema}[END_DATABASE_SCHEMA]")
        if step == "1b_enhance":  # hand the initial schema back unchanged
            schema = prompt.split("**Initial Database Schema:**\n```json\n", 1)[1].split("\n```", 1)[0]
            return f"Enhanced schema:\n```json\n{schema}\n```"
        if step == "2_sql":
            tables = re.findall(r'CREATE TABLE "?(\w+)"?', prompt)
            t = tables[int(tag, 16) % len(tables)]
            return f"```sql\nSELECT * FROM \"{t}\" WHERE rowid > {s} LIMIT {int(tag, 16) % 7 + 1};\n```"
        if step == "3_question":
            if "Multi-turn Dialogue Style" in prompt:
                q = '[{"User": "I need some records."}, {"Assistant": "Which ones?"}, {"User": "The first few."}]'
            else:
                q = f"Which records come first (variant {s})?"
            ek = "[EXTERNAL-KNOWLEDGE-START]\n'first' means lowest rowid.\n[EXTERNAL-KNOWLEDGE-END]"
            return (f"[EXPLANATION-START]\nThe query lists rows.\n[EXPLANATION-END]\n"
                    f"[QUESTION-START]\n{q}\n[QUESTION-END]\n" + (ek if "EXTERNAL-KNOWLEDGE" in prompt else ""))
        if step == "4_cot":
            sql = prompt.split("[Reference Solution]:\n```sql\n", 1)[1].split("\n```", 1)[0]
            return f"Step 1: find the table.\nStep 2: write the query.\n```sql\n{sql}\n```"
        raise ValueError(step)
