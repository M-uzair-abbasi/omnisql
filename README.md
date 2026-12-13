# OmniSQL reproduction

We re-run the experiments of **"OmniSQL: Synthesizing High-quality Text-to-SQL Data at Scale"**
(Li et al., PVLDB 2025, [arXiv 2503.02240](https://arxiv.org/abs/2503.02240)) using the model and
evaluation code the authors released, and check whether we get the numbers in their Table 4.

We do **not** rebuild the 2.5M-sample dataset or retrain the model (that took the authors 6–20 days on
8 × A800 GPUs). We take the released **OmniSQL-7B**, run it on the same 9 benchmarks with the same
prompts, and score it with the authors' own scoring scripts.

## What's in this folder

```
omnisql/
├── setup_gpu.sh            one-time setup on the GPU machine (env, data, model, wiring test)
├── run_all.sh              runs the whole reproduction and writes the report
├── scripts/
│   ├── run_eval.py         generate SQL for every benchmark, then score it (resumable)
│   ├── omnisql_infer.py    how the model is called (mirrors the authors' infer.py)
│   ├── benchmarks.py       the 9 benchmarks and where their files live
│   ├── paper_numbers.py    Table 4 of the paper, for comparison
│   ├── make_report.py      paper-vs-ours table (RESULTS.md) and chart (results.png)
│   ├── demo.py             live demo for the presentation
│   └── remote_zip.py       downloads only the benchmark part of the authors' 22 GB data.zip
├── docs/EXPLANATION.md     plain-language write-up for the professor
├── upstream/OmniSQL/       the authors' official code (cloned from GitHub, unmodified)
└── results/                created by the runs
```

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
0.11.0 source. **Not yet checked:** a run with the real model on a GPU. That is the next step.
