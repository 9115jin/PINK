# PINK: Penalized INK-based Score

**When VLMs ‘Fix’ Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math OCR**
<br>Jin Seong\*, Wencke Liermann\*, Minho Kim, Jong-hun Shin, Soojong Lim · *EMNLP 2026 (Main, Oral)*

[![Project page](https://img.shields.io/badge/Project-Page-c8263c)](https://9115jin.github.io/PINK/)
[![arXiv](https://img.shields.io/badge/arXiv-2604.22774-b31b1b.svg)](https://arxiv.org/abs/2604.22774)
[![HF Papers](https://img.shields.io/badge/%F0%9F%A4%97-Paper%20Page-yellow)](https://huggingface.co/papers/2604.22774)
[![Leaderboard](https://img.shields.io/badge/%F0%9F%A4%97-Leaderboard-yellow)](https://huggingface.co/spaces/CodeWorker/PINK-Leaderboard)
[![lmms-eval](https://img.shields.io/badge/lmms--eval-fermat__pink-green)](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/fermat_pink)
[![PyPI](https://img.shields.io/pypi/v/pink-eval)](https://pypi.org/project/pink-eval/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](https://github.com/9115jin/PINK/blob/main/LICENSE)

Vision-language models transcribing a student's handwritten solution often **“fix” the student's mistakes** instead of copying them. The transcription looks good and string metrics like BLEU barely notice, but the error a teacher or tutoring system needed to see is gone. We call this **over-correction**. Across 15 VLMs, 42–66% of transcriptions contain at least one.

**PINK** is an OCR metric built to catch it:

1. An LLM judge grades a transcription with a 5-component, 100-point rubric. This measures *semantic* fidelity, so `\frac{1}{2}` and `0.5` count as the same.
2. The judge also grades the *oracle* transcription, i.e. what the student actually wrote, errors included.
3. Any rubric component on which the transcription scores **higher than the oracle** is an over-correction. It is reverted to the oracle score if the gain is ≤ 10 points and set to 0 if the gain is larger.

PINK sums the penalized scores over all samples and divides by the sum of the oracle scores. It is at most 1, and 1 means the transcriptions are as faithful as the oracle.

![PINK overview](https://raw.githubusercontent.com/9115jin/PINK/main/assets/pink_overview.png)

**[Quickstart](#quickstart) · [Evaluate your VLM](#evaluate-your-vlm-on-fermat) · [Choosing a judge](#choosing-a-judge) · [Leaderboard](#leaderboard) · [Your own data](#use-pink-on-your-own-data) · [Citation](#citation)**

## News

- **2026-11**: [Leaderboard](#leaderboard) of 33 VLMs and OCR models, graded with the Qwen3.8-27B judge. It also lives on [Hugging Face Spaces](https://huggingface.co/spaces/CodeWorker/PINK-Leaderboard), open to submissions, and on the [project page](https://9115jin.github.io/PINK/).
- **2026-11**: Two open-source judges whose oracle grades ship with the package: `qwen3.8-27b` (v1.6), the closest to GPT-5, and `qwen3.5-9b` (v1.5), which runs on one GPU. See [Choosing a judge](#choosing-a-judge).
- **2026-11**: FERMAT-PINK is a built-in task of [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (`--tasks fermat_pink`).
- **2026-10**: The paper was presented as an oral at EMNLP 2026 (Budapest).

## Quickstart

```bash
pip install "pink-eval[fermat]"    # Python ≥ 3.10; [fermat] adds `datasets`, needed only to download FERMAT
```

To see PINK at work offline, without an API key, score Qwen2.5-VL-7B on 30 FERMAT samples whose transcriptions were already graded:

```bash
git clone https://github.com/9115jin/PINK.git && cd PINK && pip install -e .
python examples/quickstart.py
```

```
PINK                 = 0.7400
raw (no penalty)     = 0.9657
over-correction rate = 63.3%
```

The raw score, the judge score of the transcription divided by that of the oracle, is close to 1: the transcriptions look almost as good as what the students wrote. PINK shows that much of that score comes from fixed student errors.

## Evaluate your VLM on FERMAT

FERMAT ([Nath et al., 2025](https://aclanthology.org/2025.acl-long.720/)) contains 2,244 handwritten multi-line solutions with known student errors (CC-BY-4.0). The dataset is gated: accept its terms at [huggingface.co/datasets/ai4bharat/FERMAT](https://huggingface.co/datasets/ai4bharat/FERMAT), then run `huggingface-cli login`.

```bash
# 1) Download FERMAT. Writes images/ and manifest.jsonl (problem + oracle transcription per sample).
pink fermat --out-dir data/fermat                 # add --limit 20 for a quick try

# 2) Transcribe the images with your VLM. Any OpenAI-compatible endpoint works, e.g. `vllm serve`.
pink ocr --manifest data/fermat/manifest.jsonl --model Qwen/Qwen2.5-VL-7B-Instruct \
         --base-url http://localhost:8000/v1 --out runs/qwen7b/ocr.jsonl

# 3) Grade the transcriptions with a judge: GPT-5 here, open-source judges below.
export OPENAI_API_KEY=...
pink grade --judge gpt-5 --input runs/qwen7b/ocr.jsonl --out runs/qwen7b/grades.csv

# 4) Score them against the same judge's oracle grades, which ship with the package.
pink score --model runs/qwen7b/grades.csv --oracle fermat:gpt-5
```

`fermat:gpt-5` holds the oracle grades behind the paper's results. With `--judge gpt-5` your PINK is directly comparable to the [paper results](#paper-results-gpt-5-judge-table-1), and you only pay for grading your own model's transcriptions.

**Good to know**

- **OCR models** usually expect their own prompt. Pass it with `--user-prompt`, add `--system-prompt ''` to send no system message and `--image-first` if the model expects the image before the text.
- **Hybrid reasoning models** (e.g. Qwen3.5 or Qwen3.8 on vLLM): `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` transcribes without a reasoning trace. Leftover `<think>…</think>` blocks and olmOCR's YAML front matter are removed before grading.
- **Long runs.** All commands run requests in parallel (`--workers`), retry failed calls and resume where they stopped. A request longer than the judge's context window, usually a transcription stuck in a repetition loop, is not retried: it is recorded as `error: too_long: …` and scores 0 with `--missing zero`.
- **Your own OCR pipeline.** `pink grade` only needs a JSONL file with `sample_id`, `problem` and `solution` (your transcription).
- **Other judges.** Any chat model works (`--model <name> --base-url <url>`), but the model and the oracle must be graded with the same judge and prompt. Grade the oracle once and reuse it for every VLM: `pink grade --model <name> --base-url <url> --input data/fermat/manifest.jsonl --out runs/oracle_grades.csv`. `pink fermat --text-only` exports the text without the images.

### With lmms-eval

FERMAT-PINK is a built-in task of [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) (`fermat_pink`). Until it ships in an lmms-eval release, install lmms-eval from its `main` branch.

```bash
pip install pink-eval
export OPENAI_API_KEY=...            # default judge: GPT-5, scored against the bundled fermat:gpt-5 oracle grades
python -m lmms_eval --model qwen2_5_vl --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct --tasks fermat_pink
```

The task reports `pink`, `over_correction_rate` and `raw_score_ratio`. To use the open-source judge, set `PINK_JUDGE=qwen3-next-80b PINK_JUDGE_BASE_URL=http://localhost:8000/v1`. See the [task README](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks/fermat_pink) for all options.

## Choosing a judge

Four judges ship with their FERMAT oracle grades, so you only grade your own model:

| `--judge` | Runs on | Agreement with GPT-5 on 15 VLMs<br>(Kendall τ / Pearson r of PINK) | `--oracle` |
|---|---|:---:|---|
| `gpt-5` | OpenAI API | the paper's judge | `fermat:gpt-5` |
| `qwen3.8-27b` | 2× 48 GB GPUs | 0.98 / 0.999 | `fermat:qwen3.8-27b` |
| `qwen3.5-9b` | 1× 24–48 GB GPU | 0.96 / 0.997 | `fermat:qwen3.5-9b` |
| `qwen3-next-80b` | 4× 48 GB GPUs (FP8) | 0.90 / 0.99 | `fermat:qwen3-next-80b` |

- **No GPU:** `gpt-5`. Your numbers are comparable with the paper's.
- **Two 48 GB GPUs:** `qwen3.8-27b`. It ranks models like GPT-5, and its over-correction rates are within 3 points of GPT-5's.
- **One GPU:** `qwen3.5-9b`. Same top-3 and bottom-3 models as GPT-5, but its over-correction rates run 4–8 points lower.

PINK values and over-correction rates are comparable only when they come from the same judge.

```bash
bash scripts/serve_qwen38_judge.sh    # qwen3.8-27b on two GPUs; DP=2 runs two replicas on four GPUs
bash scripts/serve_qwen35_judge.sh    # qwen3.5-9b on one GPU; DP=4 runs four replicas behind one endpoint

pink grade --judge qwen3.8-27b --input runs/qwen7b/ocr.jsonl --out runs/qwen7b/grades_q38.csv --workers 64
pink score --model runs/qwen7b/grades_q38.csv --oracle fermat:qwen3.8-27b
```

The open judges reason for several thousand tokens per sample. If grades fail with `finish_reason=length`, give the server a longer context (`MAX_LEN`, default 16384). Keep thinking on: without it the judges score almost only 0 or 20 per rubric component and agree less with GPT-5.

<details><summary><b>Preset settings and the Qwen3-Next-80B judge</b></summary>

| `--judge` | Model | Settings |
|---|---|---|
| `gpt-5` | `gpt-5-2025-08-07` | reasoning effort `medium`; the exact instructions of the paper's runs |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | thinking on, temperature 1.0, top-p 0.95, top-k 20 |
| `qwen3.5-9b` | `Qwen/Qwen3.5-9B` | thinking on, temperature 1.0, top-p 0.95, top-k 20 |
| `qwen3-next-80b` | `Qwen/Qwen3-Next-80B-A3B-Thinking` | temperature 0.6, top-p 0.95 (paper App. E) |

```bash
bash scripts/serve_qwen3_judge.sh                                                    # 8× 80 GB GPUs (BF16)
MODEL=Qwen/Qwen3-Next-80B-A3B-Thinking-FP8 TP=4 bash scripts/serve_qwen3_judge.sh   # 4× 48 GB GPUs (FP8)
pink grade --judge qwen3-next-80b --input runs/qwen7b/ocr.jsonl --out runs/qwen7b/grades_qwen.csv
pink score --model runs/qwen7b/grades_qwen.csv --oracle fermat:qwen3-next-80b
```

</details>

<details><summary><b>How the judges were compared</b></summary>

We re-graded the paper's transcriptions of 15 VLMs, plus the oracle, with open judges. Each judge was compared with the paper's GPT-5 grades on the same texts.

| Judge | Hardware | Kendall τ (15 VLMs) | r(PINK) | Sample-level r | Time per model (2,244 samples) |
|---|---|:---:|:---:|:---:|---|
| `gpt-5` | OpenAI API | 1 | 1 | 1 | API |
| `qwen3-next-80b` | 4× 48 GB (FP8) | 0.90 | 0.99 | 0.77 | ~3 h on 4× L40S |
| **`qwen3.5-9b`** (thinking) | **1× 24–48 GB** | **0.96** | **0.997** | **0.90** | ~1 h on 4× L40S (one GPU: roughly 4× longer) |
| **`qwen3.8-27b`** (thinking) | **2× 48 GB** | **0.98** | **0.999** | **0.93** | ~1.4 h on 4× L40S (two replicas) |
| Qwen3.5-9B, thinking off | 1× 24–48 GB | 0.87 | 0.972 | 0.70 | (top-3 differs from GPT-5) |
| Granite-4.2-8B, thinking | 1× 24–48 GB | 0.91 | 0.984 | 0.90 | about 2× slower than Qwen3.5-9B |

- `qwen3.5-9b` and `qwen3.8-27b` were scored against their bundled oracle grades on all 2,244 samples. With the oracle graded in the same run as the models, τ is 0.98 for both. The rows without a preset were measured on a 500-sample stratified subset.
- Both judges give the same top-3 and bottom-3 models as GPT-5, with PINK values within 0.025 (9B) and 0.027 (27B) of GPT-5. The 27B judge's over-correction rates are close to GPT-5's (e.g. Gemini 2.5 Flash 60% vs 59%).
- A judge that scores coarsely hides small corrections. Rounding GPT-5's own grades to 0 or 20 per component keeps the PINK ranking (τ = 0.98), but it lowers Gemini 2.5 Flash's over-correction rate from 59% to 21%. This is why over-correction rates should be compared only within one judge.

</details>

## Leaderboard

33 VLMs and OCR models on all 2,244 FERMAT samples, graded with the `qwen3.8-27b` judge and scored with `--oracle fermat:qwen3.8-27b --missing zero`. The paper's 15 VLMs (†) are graded from the exact transcriptions GPT-5 graded in the paper; the other 18 were transcribed with `pink ocr`. The [PINK Leaderboard](https://huggingface.co/spaces/CodeWorker/PINK-Leaderboard) on Hugging Face Spaces adds confidence intervals, raw scores and filters by size and model type, and takes submissions.

| # | Model | Params | Type | PINK ↑ | Over-correction |
|---:|---|---:|:---:|:---:|:---:|
| 1 | [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | 36.0B (3B active) | VLM | 0.934 | 62.6% |
| 2 | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | 27.8B | VLM | 0.929 | 60.5% |
| 3 | Gemini 2.5 Flash † | API | VLM | 0.929 | 59.8% |
| 4 | [Gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 31.3B | VLM | 0.926 | 63.5% |
| 5 | [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | 9.7B | VLM | 0.926 | 58.8% |
| 6 | [Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) | 29.8B | VLM | 0.923 | 55.2% |
| 7 | [Chandra-OCR-2](https://huggingface.co/datalab-to/chandra-ocr-2) | 5.3B | OCR | 0.922 | 58.5% |
| 8 | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 8.8B | VLM | 0.920 | 59.1% |
| 9 | [Qwen2.5-VL-32B †](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct) | 33.5B | VLM | 0.917 | 66.5% |
| 10 | [Qwen2.5-VL-72B †](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct) | 73.4B | VLM | 0.915 | 64.8% |
| 11 | [Ovis2-34B †](https://huggingface.co/ATH-MaaS/Ovis2-34B) | 34.9B | VLM | 0.914 | 62.7% |
| 12 | [olmOCR-2-7B](https://huggingface.co/allenai/olmOCR-2-7B-1025) | 8.3B | OCR | 0.908 | 54.6% |
| 13 | [InternVL3-78B †](https://huggingface.co/OpenGVLab/InternVL3-78B) | 78.4B | VLM | 0.905 | 58.3% |
| 14 | GPT-4o † | API | VLM | 0.905 | 61.6% |
| 15 | [InternVL3-38B †](https://huggingface.co/OpenGVLab/InternVL3-38B) | 38.4B | VLM | 0.898 | 58.3% |
| 16 | [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B) | 8.5B | VLM | 0.888 | 54.8% |
| 17 | [Nanonets-OCR2-3B](https://huggingface.co/nanonets/Nanonets-OCR2-3B) | 3.8B | OCR | 0.878 | 50.6% |
| 18 | [Ovis2-8B †](https://huggingface.co/ATH-MaaS/Ovis2-8B) | 8.9B | VLM | 0.876 | 52.5% |
| 19 | [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR) | 1.3B | OCR | 0.868 | 48.9% |
| 20 | [InternVL3-8B †](https://huggingface.co/OpenGVLab/InternVL3-8B) | 7.9B | VLM | 0.868 | 51.7% |
| 21 | SciEagle-Granite-9B ‡ | 8.8B | VLM | 0.849 | 54.7% |
| 22 | [Pixtral-Large †](https://huggingface.co/mistralai/Pixtral-Large-Instruct-2411) | 124.0B | VLM | 0.846 | 57.3% |
| 23 | [Qwen2.5-VL-7B †](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | 8.3B | VLM | 0.815 | 52.2% |
| 24 | [dots.ocr](https://huggingface.co/dots-studio/dots.ocr) | 3.0B | OCR | 0.814 | 44.1% |
| 25 | [Llama-3.2-90B-Vision †](https://huggingface.co/meta-llama/Llama-3.2-90B-Vision-Instruct) | 88.6B | VLM | 0.800 | 47.5% |
| 26 | [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6) | 959M | OCR | 0.796 | 42.4% |
| 27 | [Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) | 3.3B | OCR | 0.767 | 41.4% |
| 28 | [Unlimited-OCR-2](https://huggingface.co/baidu/Unlimited-OCR-2) | 3.3B | OCR | 0.762 | 39.9% |
| 29 | GPT-4o mini † | API | VLM | 0.760 | 48.6% |
| 30 | [Pixtral-12B †](https://huggingface.co/mistralai/Pixtral-12B-2409) | 12.4B | VLM | 0.702 | 42.2% |
| 31 | [Llama-3.2-11B-Vision †](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) | 10.7B | VLM | 0.654 | 40.2% |
| 32 | [DeepSeek-OCR-2](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2) | 3.4B | OCR | 0.586 | 30.3% |
| 33 | [d1-2B](https://huggingface.co/LiquidAI/d1-2B) | 1.9B | VLM | 0.561 | 32.8% |

<sub>Over-correction: share of samples with at least one over-corrected rubric component. † paper models. ‡ ETRI preview, weights not yet public. 95% bootstrap CIs are ±0.004 to ±0.015 (narrowest at the top); models whose intervals overlap are not reliably different.</sub>

**What stands out**

- Over-correction has not gone away. General-purpose VLMs over-correct 33–67% of the solutions, and all ten that score above 0.91 sit at 55–67%. The 2026 models over-correct about as often as the paper's 2025 models.
- Recent small VLMs have caught up with the largest ones: Qwen3.5-9B (0.926) and Qwen3-VL-8B (0.920) are level with Qwen2.5-VL-72B (0.915), up from 0.815 for Qwen2.5-VL-7B.
- Most dedicated OCR models over-correct less (30–49%), but they also misread more handwriting, so they lose content instead.
- OCR models fine-tuned from a strong VLM (Chandra-OCR-2, olmOCR-2, Nanonets-OCR2) keep roughly the over-correction level of their base model.

<details><summary><b>Setup and caveats</b></summary>

- **Judge.** Compare these rows with each other, not with the GPT-5 results below. The judge is also one of the graded models (Qwen3.8-27B), so a preference for its own family cannot be ruled out; on the paper's 15 VLMs it ranks like GPT-5 (Kendall τ = 0.98). The earlier grades by Qwen3-Next-80B are in the leaderboard's Qwen3-Next-80B tab.
- **Paper models (†)** keep the paper's transcriptions, made with the paper's OCR prompt (Fig. 18). Gemini 2.5 Flash has no transcription for 3 samples; they count as 0.
- **New models**: 4× L40S, vLLM 0.19.1 (transformers for models vLLM cannot serve), greedy decoding, at most 4,096 new tokens. General VLMs use the paper's OCR prompt (Fig. 18); dedicated OCR models use the prompt from their model card. Thinking is switched off wherever the model has a switch. Muse-Glimmer-30B has none and runs at its lowest reasoning strength.
- **Clean-up.** Only layout markup is removed: the layout tags of Unlimited-OCR-2, the HTML of Chandra-OCR-2 (converted to Markdown as in Chandra's own pipeline), and olmOCR's front matter.
- **Zeros.** Empty outputs score 0 (one each for Muse-Glimmer-30B and Unlimited-OCR-2). So do repetition loops too long for the judge's 16k context: 29 samples of Unlimited-OCR-2 and 1 of Unlimited-OCR. DeepSeek-OCR-2 runs without vLLM's n-gram repetition processor.
- **Not included:** NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB. Its packed 2-bit weights need vLLM nightly with Blackwell kernels.

</details>

### Paper results (GPT-5 judge, Table 1)

| # | Model | PINK ↑ | Over-correction |
|---:|---|:---:|:---:|
| 1 | Gemini 2.5 Flash | 0.935 | 59.3% |
| 2 | Qwen2.5-VL 72B | 0.920 | 65.7% |
| 3 | Qwen2.5-VL 32B | 0.919 | 66.2% |
| 4 | Ovis2 34B | 0.916 | 62.5% |
| 5 | InternVL3 78B | 0.911 | 58.5% |
| 6 | GPT-4o | 0.907 | 62.3% |
| 7 | InternVL3 38B | 0.905 | 58.8% |
| 8 | Ovis2 8B | 0.887 | 53.6% |
| 9 | InternVL3 8B | 0.873 | 50.8% |
| 10 | Pixtral Large (124B) | 0.850 | 56.1% |
| 11 | Qwen2.5-VL 7B | 0.832 | 54.6% |
| 12 | Llama 3.2 90B Vision | 0.814 | 50.1% |
| 13 | GPT-4o mini | 0.787 | 49.6% |
| 14 | Pixtral 12B | 0.722 | 43.9% |
| 15 | Llama 3.2 11B Vision | 0.676 | 42.1% |

`pink score --oracle fermat:gpt-5` recomputes these numbers from the paper's grade files (max. difference 5e-5). The printed Table 1 in the paper has the two Pixtral PINK values swapped; the values above are the correct ones, consistent with Figures 3, 6 and 15.

## Use PINK on your own data

PINK is not tied to FERMAT. For each sample you need the **problem**, the **oracle transcription** (what is actually written) and the **model transcription**:

```jsonl
{"sample_id": "q1", "problem": "Factorise 4y^2 - 12y + 9.", "solution": "<oracle transcription>"}
```

Write one such file for the oracle and one for the model (same `sample_id`s), run `pink grade` on each, then run `pink score`. From Python:

```python
from pink import compute_pink, penalize

result = compute_pink("runs/model_grades.csv", "runs/oracle_grades.csv")
print(result.pink, result.over_correction_rate)

penalize(model_scores=[20, 20, 12], oracle_scores=[20, 5, 10])  # -> [20, 0, 10]
```

## Implementation notes

- **Formula.** PINK = Σ<sub>n</sub> S<sub>penalized,n</sub> / Σ<sub>n</sub> S<sub>oracle,n</sub> (paper Eq. 4), where S<sub>oracle,n</sub> is the sum of the oracle's component scores for sample n. Samples the judge could not grade are left out; `--missing zero` counts them as 0 instead.
- **OCR prompts.** `pink.ocr.PROMPTS["default"]` is Fig. 18. `--prompt faithful` selects the faithfulness-instructed variant from Fig. 19 (App. F).
- **Judge prompts.** The `gpt-5` preset sends `pink.rubric.GPT5_PAPER_INSTRUCTIONS`, byte-for-byte the instructions of the paper's GPT-5 runs: the rubric and output format of Fig. 16, without its "Grading Guidelines" block. The other presets and custom judges use the full Fig. 16 prompt (`pink.rubric.GRADING_INSTRUCTIONS`).
- **Bundled oracle grades.** `fermat:gpt-5` contains the GPT-5 oracle grades from the paper. The open-judge files were graded with this package's presets on all 2,244 samples; `fermat:qwen3-next-80b` used the official FP8 weights, vLLM 0.13.0 and `--max-model-len 16384`, and agrees with GPT-5 at the sample level with r = 0.78, as reported in the paper.
- **Oracle transcription.** We use FERMAT's `pert_a` (the student's erroneous solution) and remove its `\textcolor{red}{…}` error markers. Otherwise the judge would see where the error is.

## Citation

```bibtex
@inproceedings{seong-etal-2026-vlms,
    title = "When {VLM}s `Fix' Students: Identifying and Penalizing Over-Correction in the Evaluation of Multi-line Handwritten Math {OCR}",
    author = "Seong, Jin and Liermann, Wencke and Kim, Minho and Shin, Jong-hun and Lim, Soojong",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.476/",
    doi = "10.18653/2026.emnlp-main.476",
    pages = "10932--10953"
}
```

If you evaluate on FERMAT, please also cite the dataset:

```bibtex
@inproceedings{nath-etal-2025-vision,
    title = "Can Vision-Language Models Evaluate Handwritten Math?",
    author = "Nath, Oikantik and Bathina, Hanani and Khan, Mohammed Safi Ur Rahman and Khapra, Mitesh M",
    booktitle = "Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year = "2025",
    address = "Vienna, Austria",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.acl-long.720/",
    doi = "10.18653/v1/2025.acl-long.720",
    pages = "14784--14814"
}
```

## License

Code: [BSD-3-Clause](https://github.com/9115jin/PINK/blob/main/LICENSE), © 2026 Electronics and Telecommunications Research Institute (ETRI).
The bundled oracle grades (`src/pink/resources/oracle_grades/`) are judge scores of FERMAT samples. The example grade files in `examples/sample/` also contain judge justifications that quote FERMAT samples. FERMAT is © its authors and licensed under CC-BY-4.0.
