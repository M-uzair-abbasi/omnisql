# OmniSQL reproduction

We re-run the experiments of **"OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale"**
(Li et al., PVLDB 2025, [arXiv 2503.02240](https://arxiv.org/abs/2503.02240)) using the model and
evaluation code the authors released, and check whether we get the numbers in their Table 4.

We do **not** rebuild the 2.5M-sample dataset or retrain the model (that took the authors 6–20 days on
8 × A800 GPUs). We take the released **OmniSQL-7B**, run it on the same 9 benchmarks with the same
prompts, and score it with the authors' own scoring scripts.

**All results on one page: [`RESULTS_OVERVIEW.md`](RESULTS_OVERVIEW.md)** (rebuild with
`.venv/bin/python -I scripts/overview.py`). **Live demo:** `.venv/bin/python -I webapp/server.py`, then open
http://127.0.0.1:8765 (benchmark questions with OmniSQL's and Claude's answers run on the real databases,
your own questions answered by Claude with the paper's prompt, and our synthetic data).

**The real OmniSQL-7B, live, without a GPU:** the demo's "Ask your own question" tab can use OmniSQL-7B
itself (4-bit GGUF, `hf.co/mradermacher/OmniSQL-7B-GGUF:Q4_K_M`) through Ollama on the laptop CPU, with the
paper's prompt and greedy decoding. About 2-3 minutes per answer (4 for the first, which loads the model);
use small databases (Spider), since the prompt must fit OmniSQL's 8,192 tokens. After a reboot, open the Big
Boo drive once, then:

```bash
OLLAMA_MODELS="/media/muhammad-uzair/Big Boo/omnisql-store/ollama-models" nohup ollama serve >/dev/null 2>&1 &
.venv/bin/python -I webapp/server.py      # the OmniSQL option appears when Ollama has the model
```

**No GPU?** The authors also published every SQL query their models wrote for the nine benchmarks.
[Re-scoring those](#no-gpu-re-score-the-authors-released-predictions) with the official scorers needs only a CPU and
checks Table 4 for all three model sizes (7B, 14B, 32B).

## What's in this folder

```
omnisql/
├── setup_gpu.sh            one-time setup on the GPU machine (env, data, model, wiring test)
├── setup_cpu.sh            the same without GPU, vLLM or model (enough to re-score predictions)
├── run_all.sh              runs the whole reproduction and writes the report
├── rescore_released.sh     no GPU: re-scores the authors' released predictions, writes the reports
├── scripts/
│   ├── run_eval.py         generate SQL for every benchmark, then score it (resumable)
│   ├── import_released.py  downloads the authors' predictions (79 MB) and checks them against our prompts
│   ├── overview.py         builds RESULTS_OVERVIEW.md from every result file
│   ├── omnisql_infer.py    how the model is called (mirrors the authors' infer.py)
│   ├── benchmarks.py       the 9 benchmarks and where their files live
│   ├── paper_numbers.py    Table 4 of the paper, for comparison
│   ├── make_report.py      paper-vs-ours table (RESULTS.md) and chart (results.png)
│   ├── demo.py             live demo for the presentation
│   └── remote_zip.py       downloads only the benchmark part of the authors' 22 GB data.zip
├── docs/EXPLANATION.md     plain-language write-up for the professor
├── upstream/OmniSQL/       the authors' official code (cloned from GitHub, unmodified)
├── synthesis/              the paper's 4-step data synthesis with Claude (pipeline, judge, report)
├── synthesis_output/mini/  our synthetic dataset: databases, every step, DATASET.md, judge/QUALITY.md
├── webapp/                 the demo (server.py + index.html)
├── downloads/              the authors' released predictions zip (not committed)
└── results/                created by the runs
```

## No GPU: re-score the authors' released predictions

The authors released the output of their own evaluation runs: for OmniSQL-7B, 14B and 32B, on all nine
benchmarks, every prompt, every model reply and the SQL taken from it, for greedy decoding and for the 8
samples of majority voting ([their note](upstream/OmniSQL/OmniSQL_prediction_results/README.md); one 79 MB zip).
We feed those files to the paper's official scorers on our own machine. Nothing here runs the model, so no
GPU is needed.

What this does and doesn't show:

- **It checks** that the numbers in Table 4 come from the released predictions when scored with the
  released code, for all three sizes and both decoding modes. It also proves our scoring pipeline is right,
  so a later GPU run of ours can be trusted.
- **It doesn't check** the model generation itself: the SQL is the authors' own. Only a GPU run
  (`./run_all.sh`) re-generates it.

Before importing, `import_released.py` checks each file: right number of questions, 1 or 8 SQL queries per
question, and, where our prompt file is present, the **same prompts in the same order** (the scorer matches
answers to the answer key by position). It unpacks the files byte for byte next to the zip, records their
SHA-256, and links them into `results/` (a link, not a second copy).

**On any Linux machine with ~25 GB free disk (no GPU):**

```bash
./setup_cpu.sh                     # once: Python env, benchmark databases (5.4 GB download), Spider scorer
./rescore_released.sh              # OmniSQL-7B on all nine benchmarks
./rescore_released.sh 7B 14B 32B   # all three sizes (finished ones are skipped)
```

Results: `results/OmniSQL-<size>-released/RESULTS.md` (paper vs re-scored, per size) and
`results/SUMMARY-released.md` (all sizes side by side). `BENCHMARKS="ehrsql bird_dev" ./rescore_released.sh`
limits it to some benchmarks.

**On Kaggle without a GPU:** new notebook → *Settings*: **Accelerator: None**, **Internet: on**. Upload
`omnisql-code.zip` as a Dataset (or a new version of the one you already have) and add it to the notebook.
CPU sessions do not use up the weekly GPU hours.

```bash
%%bash
# cell 1: copy the code to /tmp and set up without a GPU (~20-40 min, mostly the 5.4 GB download)
S=$(find /kaggle/input -name setup_cpu.sh -print -quit)
if [ -n "$S" ]; then
  rm -rf /tmp/omnisql && cp -r "$(dirname "$S")" /tmp/omnisql
else
  Z=$(find /kaggle/input -name 'omnisql*.zip' -print -quit)
  [ -n "$Z" ] || { echo "No code under /kaggle/input: add the dataset with '+ Add Input'"; exit 1; }
  rm -rf /tmp/omnisql && python3 -m zipfile -e "$Z" /tmp/
fi
cd /tmp/omnisql && chmod +x *.sh && ./setup_cpu.sh
```

```bash
%%bash
# cell 2: re-score all three sizes (7B is scored first, so stopping early still leaves the 7B table)
cd /tmp/omnisql && ./rescore_released.sh 7B 14B 32B
```

```bash
%%bash
# cell 3: keep the reports and scores (only /kaggle/working survives); the big prediction copies stay behind
cd /tmp/omnisql && tar --exclude='*-mock-*' --exclude='greedy*.json' --exclude='sampling*.json' \
  --exclude='subset' -cf - results | tar -xf - -C /kaggle/working && ls /kaggle/working/results
```

For a long run, use **Save Version → Save & Run All (Commit)**: it keeps running with the browser closed.

## The data-synthesis pipeline, with Claude (`synthesis/`)

The paper's main contribution is the four-step pipeline that made SynSQL-2.5M (Section 3). `synthesis/`
runs it end to end at small scale, using the authors' prompt templates and filter functions **unchanged**
(imported from `upstream/OmniSQL/data_synthesis/`), with Claude as the language model where the authors
left an empty `llm_inference()` for "your preferred LLM":

1. **Web table → database:** domain, scenario and schema from a real web table, schema enrichment, SQLite build.
2. **Complexity-aware SQL:** 4 complexity levels, sample values, SQLite functions, geometric column count;
   keep SELECTs that run within 2 s with a new template.
3. **Stylized questions:** 9 styles, 8 candidates, keep the most central by all-mpnet-base-v2 embeddings.
4. **Chain of thought:** 8 candidate solutions, execution-based majority vote, drop pairs with < 3 runnable ones.

```bash
# once: the API key goes in .env (git-ignored), never in code or commands
nano .env                        # one line:  ANTHROPIC_API_KEY=sk-ant-...

.venv/bin/python -I synthesis/pipeline.py run --name wiring --tables 3 --backend mock    # $0 wiring test
.venv/bin/python -I synthesis/pipeline.py run --name mini --tables 30 --models mixed --budget 15 --until 1
.venv/bin/python -I synthesis/pipeline.py run --name mini --tables 30 --models mixed --budget 15
```

`--models` decides the cost: `mixed` = Claude Sonnet 5.5 builds the databases (long JSON, quality matters),
Claude Haiku 5.5 does the high-volume steps (as the paper gives smaller models the simpler sub-tasks);
`haiku`, `sonnet`, `opus` use one model everywhere. `--budget` is a hard cap in dollars. Every reply is
saved as it arrives (`synthesis_output/<name>/llm_cache/`), so rerunning the same command after a stop never
pays twice. Output: `synthesis_output/<name>/synthetic_text2sql_dataset.json` (same format as SynSQL-2.5M),
the SQLite databases, every intermediate step, and `DATASET.md` with the paper's Table 2/3 statistics next
to ours, what survived each filter, the cost, and examples.

**Quality check (paper Section 4.5.1, Figure 3):** the paper had GPT-4o rate its data and BIRD on 16 criteria
with four published prompts (`GPT_evaluation/prompts`). `synthesis/judge.py` does the same with a Claude judge,
on our samples and the same number of BIRD dev samples, and writes `synthesis_output/<name>/judge/QUALITY.md`
and `quality.png` (the paper's numbers next to ours):

```bash
.venv/bin/python -I synthesis/judge.py --run mini --model claude-sonnet-5-5 --ours 100 --bird 100 --budget 10
```

Differences from the paper are listed at the end of every `DATASET.md`: Claude instead of open models;
Claude's default temperature (1.0, the only one it accepts) instead of 0.8; a few dozen web tables instead
of 19,935; the same embedding model run through ONNX instead of PyTorch.

## Running it (on the GPU machine)

**1. Copy this folder to the GPU machine.** USB, `scp -r ~/omnisql user@gpu-machine:~/`, or push it to
GitHub and clone it there. The laptop's internet is too slow for the 20 GB of downloads, so all
downloading happens on the GPU machine.

**2. Set up (once, ~30–60 min, mostly downloads):**

```bash
cd ~/omnisql
./setup_gpu.sh
```

It checks the GPU, creates a Python environment, downloads the benchmark data (5.4 GB instead of the
full 22 GB), the Spider scorer, and the model (15 GB), then runs a **wiring test** with a fake model that
copies the answer key. Every wiring-test score should be **100**, except Spider2.0-SQLite which shows
**0** (it has no reference SQL to copy, only reference results). Anything else means a path is wrong;
stop and check before spending GPU hours.

**3. Run the reproduction:**

```bash
./run_all.sh --modes greedy     # quick pass first: all 9 benchmarks, one answer per question
./run_all.sh                    # then the full run: adds majority voting over 8 answers
```

The second command skips everything the first one already finished. If the session ends, run the
same command again and it continues where it stopped. Over SSH, use
`nohup ./run_all.sh > run.log 2>&1 &` so closing the terminal doesn't kill it.

**4. Look at the results:** `results/OmniSQL-7B/RESULTS.md` (table) and `results/OmniSQL-7B/results.png`
(chart). Each benchmark shows the paper's number, ours, and the difference.

### How long and how much space (rough estimates for one 24 GB GPU)

| Step | Time | Disk |
|---|---|---|
| Setup (downloads) | 30–60 min, depends on the network | ~45 GB total |
| Greedy pass, 8,234 questions | ~30–60 min | small |
| Majority pass, 8,234 × 8 answers | ~2–4 h | ~150 MB of predictions |
| Scoring (CPU) | ~10–20 min | — |

These are estimates; the first run will tell. `results/OmniSQL-7B/run_info.json` records the real times.

## Mini run (fast: about 1 hour of GPU time)

Instead of all 8,234 questions, take a random sample from each benchmark:

```bash
./run_all.sh --sample 100     # 100 random questions per benchmark (~900 in total), greedy + majority
```

The questions are picked with a fixed seed (42), so every run picks the same ones, and the chosen
question numbers are saved in `results/OmniSQL-7B-sample100/<benchmark>/subset/indices.json`. The report
(`results/OmniSQL-7B-sample100/RESULTS.md`) adds a **± column**: the 95% margin of error from sampling.
With 100 questions it is about ±7–9 points per benchmark; `--sample 200` brings it to about ±5–6 and
roughly doubles the time. A gap to the paper smaller than the margin means "consistent with the paper".

The mini run uses its own results folder, so a later full run starts fresh and does not mix with it.
(`--limit N` also exists, but it takes the *first* N questions, which are not representative. It is only
for wiring tests.)

## Running it on Kaggle instead (free "GPU T4 x2")

Kaggle's free **GPU T4 x2** (two 16 GB T4s) is enough for OmniSQL-7B: the code notices the small GPUs,
splits the model across both, and uses float16 because T4s have no bfloat16. The **P100** option will
not work (vLLM needs a newer GPU). Kaggle gives roughly 30 GPU-hours a week and at most 12 hours per
session, and T4s are slower than the GIKI 5090, so run the two passes as two separate sessions.

1. Kaggle account with phone verification. New notebook → *Settings*: **Accelerator: GPU T4 x2**,
   **Internet: on**.
2. Upload `omnisql-code.zip` (the code only, no data) as a private **Dataset** and add it to the notebook.
3. Notebook cells (each starts with `%%bash` so the whole cell runs as one shell script):

```bash
%%bash
# cell 1: check the machine (needs ~45 GB free) and show where Kaggle put the upload
nvidia-smi
df -h /tmp /kaggle/working
find /kaggle/input -maxdepth 5 | head -30
```

```bash
%%bash
# cell 2: copy the code to /tmp (big scratch disk, wiped when the session ends), then set up (~30 min).
# Kaggle mounts uploads at varying depths and sometimes leaves the zip unextracted; this finds it either way.
S=$(find /kaggle/input -name setup_gpu.sh -print -quit)
if [ -n "$S" ]; then
  rm -rf /tmp/omnisql && cp -r "$(dirname "$S")" /tmp/omnisql
else
  Z=$(find /kaggle/input -name 'omnisql*.zip' -print -quit)
  [ -n "$Z" ] || { echo "No code under /kaggle/input: add the dataset with '+ Add Input'"; exit 1; }
  rm -rf /tmp/omnisql && python3 -m zipfile -e "$Z" /tmp/
fi
cd /tmp/omnisql && chmod +x *.sh && HF_HOME=/tmp/hf ./setup_gpu.sh
```

```bash
%%bash
# cell 3: session 1 = greedy pass. Session 2 = same cells with --modes majority.
cd /tmp/omnisql && HF_HOME=/tmp/hf ./run_all.sh --modes greedy
```

```bash
%%bash
# cell 4: save the results (only /kaggle/working survives the session)
cp -r /tmp/omnisql/results /kaggle/working/
```

4. For a long pass, use **Save Version → Save & Run All (Commit)**: it runs in the background for up to
   12 hours without the browser open, and keeps `/kaggle/working` afterwards.
5. After both sessions, download both `results` folders, copy them into one `results/OmniSQL-7B/`
   (greedy and majority files have different names, so nothing clashes), and rebuild the table with
   `python scripts/run_eval.py score` (it only re-collects the saved scores).

Rough time on T4 x2 (my estimate, could be off by 2×): greedy pass 2–3 h, majority pass 6–8 h.
A **mini run** (`./run_all.sh --sample 100` in cell 3) is about 1–1.5 h after setup and fits in one session.

## Demo for the presentation

```bash
source .venv/bin/activate

# A real benchmark question, with the exact prompt the paper used. Shows the model's reasoning,
# its SQL, the result, the answer key's result, and whether they match.
python scripts/demo.py replay --bench bird_dev --index 12
python scripts/demo.py replay --bench spider_dev --random --show-prompt

# Ask your own questions about any SQLite database (opened read-only).
python scripts/demo.py ask --db upstream/OmniSQL/train_and_evaluate/data/spider/database/concert_singer/concert_singer.sqlite
```

Loading the model takes about a minute; after that each question takes a few seconds.

## What we changed compared with the authors' code, and why

Their scoring scripts (`evaluate_bird.py`, `evaluate_spider.py`, `evaluate_spider2.py`, the Spider test
suite) are used **unchanged**, as are their pre-built prompts. Only the runner around them is ours:

1. **GPU count chosen automatically.** Their runner assumes 2 GPUs (`visible_devices = "0,1"`). Ours
   uses one GPU when it is big enough (24 GB) and splits the model over all GPUs when they are small
   (Kaggle's 2 × 16 GB). Override with `--tp N`.
2. **float16 on GPUs without bfloat16.** The paper ran in bfloat16; T4s cannot, so there we use float16,
   which the authors' own README quick-start also uses. It can change a handful of answers.
3. **Newer vLLM.** They pin vLLM 0.6.3, which cannot run on RTX 50-series GPUs. We use 0.35.0, 0.11.0 or
   0.8.5 (setup picks based on the driver). Same model, prompts and decoding settings.
4. **No 42 GB swap reservation.** Their `infer.py` reserves 42 GB of CPU RAM per GPU (`swap_space=42`);
   we drop it so it fits normal machines. It does not change outputs.
5. **Model loaded once,** not 18 times (once per benchmark per mode), to save time.
6. **Overlong prompts handled the old way.** A prompt longer than the 8,192-token limit gets an empty
   answer (scored wrong), which is what their vLLM version did. The report counts how many.

Expect small differences from the paper (about a point): different GPU and vLLM versions round
differently, which flips a few answers, and majority voting is random sampling.

## Troubleshooting

- **Out of GPU memory:** `./run_all.sh --gpu-mem 0.85` (default 0.90). Close other GPU programs.
- **Google Drive refuses the test-suite download:** open the link setup prints, download in a browser,
  put the zip where it says, re-run `./setup_gpu.sh`.
- **"driver too old" / "driver version is insufficient":** the machine's NVIDIA driver is older than the
  CUDA version vLLM was built for. Update the driver, or on a machine you cannot update (Kaggle), use the
  vLLM built for CUDA 12.4: `rm -rf .venv && VLLM_VERSION=0.8.5 ./setup_gpu.sh` (works on T4, not on RTX 50-series).
- **A score says FAILED:** open the `score_<mode>.log` it names under `results/<run>/<benchmark>/`.

## What has been checked so far

On the laptop (no GPU), with the fake model on EHRSQL: copying the answer key scores 100% on all
1,008 questions, answering without SQL scores 0%, and the report and chart render. Also checked:
the paper's numbers were copied from the PDF text and pass a consistency check (every model's
average equals the mean of its nine scores), and the vLLM API was checked against the 0.35.0 and
0.11.0 source. **Not yet checked:** a run with the real model on a GPU.

**Re-scoring the released predictions, EHRSQL, on the laptop** (the only benchmark whose databases fit
on it). Every released prompt matched our prompt file, question by question.

| EHRSQL (EX) | 7B greedy | 7B majority | 14B greedy | 14B majority | 32B greedy | 32B majority |
|---|---:|---:|---:|---:|---:|---:|
| Paper | 34.9 | 40.0 | 39.9 | 43.6 | 42.4 | 46.8 |
| Re-scored by us | 34.9 | 39.9 | 39.5 | 43.6 | 42.1 | 46.7 |

We traced the gaps question by question. On a 4-core laptop, the official scorer's 20 parallel queries
pushed a few slow ones past its 10-second limit, so they were scored as wrong. Run alone, 3 of the 14B and
3 of the 32B greedy answers were correct, which puts 32B greedy at exactly 42.4. Two more 14B answers
compare against today's date (`date('now')`) and would have been correct when the authors scored them in
early 2025. In 7B majority voting, timeouts removed four correct votes for one question (#870), so a wrong
answer won the vote.
