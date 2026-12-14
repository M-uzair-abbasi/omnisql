"""Turn OmniSQL prompts into SQL, the same way the paper's `infer.py` does.

What is copied from upstream `train_and_evaluate/infer.py`, unchanged in effect:
  * the Qwen2.5 chat template wrapped around each prompt,
  * stop token 151645 (`<|im_end|>`), bfloat16, max_model_len 8192,
    up to 2048 generated tokens,
  * greedy = temperature 0, n 1;  sampling = temperature 0.8, n 8,
  * the SQL is the LAST ```sql block in the reply (`parse_response`).

What differs, and why (none of it changes what the model is asked):
  * dtype is bfloat16 where the GPU supports it (compute capability 8.0+,
    e.g. A100, RTX 30/40/50) and float16 otherwise (e.g. Kaggle's T4). The
    authors' own README quick-start runs OmniSQL in float16, so both are
    sanctioned; float16 can flip the odd answer through rounding.
  * The model is split across GPUs automatically when one is too small
    (two 16 GB T4s hold the 15 GB model; one does not).
  * `swap_space=42` is dropped. It reserves 42 GB of pinned CPU RAM per GPU,
    which a 24 GB laptop GPU's host usually does not have.
  * `gpu_memory_utilization` and `enforce_eager` are settings, not constants.
  * Each prompt gets `max_tokens = min(2048, 8192 - prompt_len)`. The old vLLM
    upstream pinned (0.6.3) silently capped generation at the context limit;
    newer vLLM may reject such a request instead. Same outcome, no crash.
  * A prompt longer than the whole context gets empty replies (scored wrong),
    which is what vLLM 0.6.3 did by ignoring it. Newer vLLM would abort the
    entire batch. The count is reported so it is never hidden.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

STOP_TOKEN_IDS = [151645]  # <|im_end|>; OmniSQL uses the Qwen2.5 tokenizer
MAX_MODEL_LEN = 8192
MAX_OUTPUT_LEN = 2048
GREEDY = {"n": 1, "temperature": 0.0}
SAMPLING = {"n": 8, "temperature": 0.8}

_SQL_BLOCK = re.compile(r"```sql\s*(.*?)\s*```", re.DOTALL)


def parse_response(response: str) -> str:
    """Upstream `parse_response`: the last ```sql block, or "" if there is none."""
    blocks = _SQL_BLOCK.findall(response)
    return blocks[-1].strip() if blocks else ""


@dataclass
class GenerationStats:
    prompts: int = 0
    too_long: list[int] = field(default_factory=list)  # indexes given empty replies
    capped: int = 0  # prompts whose output budget was cut below 2048


def pick_dtype(requested: str = "auto") -> str:
    """bfloat16 (what the paper used) when the GPU has it, else float16."""
    if requested != "auto":
        return requested
    import torch

    major, _ = torch.cuda.get_device_capability(0)
    return "bfloat16" if major >= 8 else "float16"


def pick_tensor_parallel(requested: int = 0, min_gb_per_gpu: float = 20.0) -> int:
    """GPUs to split the model over. 0 = automatic: one GPU if it has room
    for the 15 GB weights plus working memory, otherwise all visible GPUs."""
    if requested > 0:
        return requested
    import torch

    count = torch.cuda.device_count()
    smallest = min(torch.cuda.get_device_properties(i).total_memory for i in range(count)) / 2**30
    return count if count > 1 and smallest < min_gb_per_gpu else 1


class VLLMGenerator:
    """One loaded model, reused for every benchmark (upstream reloads it 18 times)."""

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 0,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = MAX_MODEL_LEN,
        enforce_eager: bool = False,
        seed: int = 0,
        dtype: str = "auto",
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM

        self.model = model
        self.max_model_len = max_model_len
        self.dtype = pick_dtype(dtype)
        self.tensor_parallel_size = pick_tensor_parallel(tensor_parallel_size)
        print(f"dtype {self.dtype}, split over {self.tensor_parallel_size} GPU(s)", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        self.llm = LLM(
            model=model,
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enforce_eager=enforce_eager,
            disable_custom_all_reduce=True,
            trust_remote_code=True,
            seed=seed,
        )

    def chat_prompt(self, input_seq: str) -> str:
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": input_seq}],
            add_generation_prompt=True,
            tokenize=False,
        )

    def generate(self, items: list[dict], n: int, temperature: float) -> tuple[list[list[str]], GenerationStats]:
        from vllm import SamplingParams

        stats = GenerationStats(prompts=len(items))
        prompts = [self.chat_prompt(item["input_seq"]) for item in items]
        lengths = [len(ids) for ids in self.tokenizer(prompts, add_special_tokens=False)["input_ids"]]

        run_idx, run_prompts, run_params = [], [], []
        for i, (prompt, length) in enumerate(zip(prompts, lengths, strict=True)):
            budget = self.max_model_len - length
            if budget <= 0:
                stats.too_long.append(i)
                continue
            if budget < MAX_OUTPUT_LEN:
                stats.capped += 1
            run_idx.append(i)
            run_prompts.append(prompt)
            run_params.append(
                SamplingParams(
                    temperature=temperature,
                    max_tokens=min(MAX_OUTPUT_LEN, budget),
                    n=n,
                    stop_token_ids=STOP_TOKEN_IDS,
                )
            )

        replies: list[list[str]] = [[""] * n for _ in items]
        if run_prompts:
            outputs = self.llm.generate(run_prompts, run_params, use_tqdm=True)
            for i, output in zip(run_idx, outputs, strict=True):
                texts = [o.text for o in output.outputs]
                replies[i] = (texts + [""] * n)[:n]  # always exactly n, as the scorers assume
        return replies, stats


class ClaudeGenerator:
    """Claude answering the same benchmark prompts: a comparison run, not OmniSQL.

    Each benchmark item's own prompt (input_seq, the text OmniSQL was given) goes to Claude as the user
    message; the answer's last ```sql block is the prediction, as for OmniSQL. Claude has no temperature
    setting, so "greedy" here is one answer at Claude's default sampling, and majority voting uses 8 of them.
    Replies are cached in results/<run>/llm_cache and spending stops at the budget (synthesis/claude_llm.py).
    """

    def __init__(self, model: str, cache_dir, budget_usd: float, workers: int = 8) -> None:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthesis"))
        from claude_llm import ClaudeLLM
        from pipeline import load_env_file

        load_env_file()
        self.llm = ClaudeLLM(Path(cache_dir), budget_usd, workers)
        self.model = model
        self.dtype = None
        self.tensor_parallel_size = None

    def generate(self, items: list[dict], n: int, temperature: float) -> tuple[list[list[str]], GenerationStats]:
        step = "greedy" if n == 1 else f"sampling{n}"
        replies = self.llm.generate(step, [item["input_seq"] for item in items], self.model, n=n, max_tokens=8000)
        return [[r or "" for r in rs] for rs in replies], GenerationStats(prompts=len(items))


class MockGenerator:
    """Wiring tests only. NEVER a model result: run names carry the mock's name.

    gold   echoes each item's reference SQL -> the scorer must report 100%
           (except Spider2.0-SQLite, whose prompt files carry no reference SQL,
           only reference result tables: there it reports 0%, by construction).
    empty  answers without any SQL          -> the scorer must report 0%.
    """

    def __init__(self, kind: str) -> None:
        if kind not in ("gold", "empty"):
            raise ValueError(kind)
        self.kind = kind
        self.model = f"mock-{kind}"

    def generate(self, items: list[dict], n: int, temperature: float) -> tuple[list[list[str]], GenerationStats]:
        if self.kind == "gold":
            reply = lambda item: f"Reasoning omitted (mock).\n```sql\n{item['output_seq']}\n```"
        else:
            reply = lambda item: "I am a mock and wrote no SQL."
        return [[reply(item)] * n for item in items], GenerationStats(prompts=len(items))
