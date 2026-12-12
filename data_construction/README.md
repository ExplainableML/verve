# VERVE training data construction

The pipeline that builds [VERVE-Data](https://huggingface.co/datasets/xiaorui638/VERVE-Data) from the
[ZwZ-RL](https://huggingface.co/datasets/inclusionAI/ZwZ-RL-VQA) training set (Sec. 3.1 of the paper).
Every ZwZ-RL question (a *positive*) gets a false-premise twin (a *negative*), both get an answer and a
list of golden verification Q&As, and the final set keeps the pairs that are informative for the model
being trained.

| Paper | What happens | Model | Scripts |
|---|---|---|---|
| Step 1: dense captioning | A regional and a global caption per image | Qwen3.5-27B | `step1_caption.py` |
| Step 2: propose-verify loop | The proposer edits one premise of the question; the verifier checks the edit on the image; rejected edits are re-proposed with the verifier's feedback, for up to three rounds | GPT-OSS-120B (proposer), Qwen3.5-27B (verifier) | `step2_*.py` |
| Step 3: ground-truth annotation | (a) answers, (b) golden verification Q&As | GPT-OSS-120B | `step3a_*.py`, `step3b_*.py` |
| Final training set | Difficulty filter, 2:1 positives to negatives, plain and OPSV prompts | Qwen3-VL-8B (base model) | `step4_*.py` |

All prompts are in the scripts that use them; the proposer's prompt and few-shot seeds are in
`proposer_prompt.py` and `seeds/negative_seed.json`, the verifier's prompt in `verifier_prompt.py`.

## Setup

The scripts run offline vLLM inference and otherwise need `transformers`, `pandas`, `pyarrow`, `pillow`,
`tqdm` and `mathruler`; the training environment (`EasyR1/requirements.txt`) has all of them.

Models, from the local Hugging Face cache (`HF_HOME`): `Qwen/Qwen3.5-27B`, `openai/gpt-oss-120b` and
`Qwen/Qwen3-VL-8B-Instruct`.

Input: the ZwZ-RL training parquet (73,996 questions) with its images extracted. `IMAGE_DIR` is the
directory the `images` column is relative to (the images with the red box), `ORIGINAL_IMAGE_DIR` the one
the `original_images` column is relative to (the same images without the box).

## Run

Four launchers, one per row of the table above. They are plain bash, to be run inside a GPU allocation
from this directory:

```bash
export WORK_DIR=/data/verve_work                      # intermediate files and logs
export IMAGE_DIR=/data/ZwZ-RL-VQA/images
export ORIGINAL_IMAGE_DIR=/data/ZwZ-RL-VQA/original_images
export ZWZ_TRAIN_PARQUET=/data/ZwZ-RL-VQA/train.parquet

bash scripts/run_step1_caption.sh
bash scripts/run_step2_propose_verify.sh
bash scripts/run_step3_annotate.sh
OUTPUT_PREFIX=/data/VERVE-Data/train_s57 bash scripts/run_step4_final_set.sh
```

The last one writes `train_s57_plain.parquet` and `train_s57_opsv.parquet`, the two files
`EasyR1/train_verve.sh` trains on.

| Variable | Default | Meaning |
|---|---|---|
| `TP_SIZE` | 2 | Tensor parallelism of the stages that run as one process |
| `N_SHARDS` | 4 | Workers of the two data-parallel stages (label audit, difficulty scan), one per GPU `0..N_SHARDS-1` |
| `ROUNDS` | 3 | Verification rounds of Step 2 |
| `BASE_MODEL` | `Qwen/Qwen3-VL-8B-Instruct` | Model of the difficulty scan |

Every GPU script checkpoints to its `OUTPUT_FILE` and resumes from it, so a launcher that was interrupted
can simply be started again.

### Files

| File in `WORK_DIR` | Written by | Rows in our run |
|---|---|---:|
| `questions.parquet` | `prepare_questions.py` | 73,996 |
| `captions.parquet` | `step1_caption.py` | 73,996 |
| `proposals.parquet` | `step2_propose.py`, `step2_leakage_refine.py` | 73,996 |
| `round<r>_*.parquet` | one verification round: `step2_verify_question.py`, `step2_verify_answer.py`, `step2_repropose.py` | |
| `negatives.parquet` | `step2_loop_merge.py` | 73,996 |
| `denial_options.parquet` | `step3a_denial_options.py` | 73,996 |
| `qa_pairs.parquet` | `step3a_assemble_mcq.py` | 145,592 (72,796 pairs) |
| `checks_raw.parquet`, `checks_audit.parquet` | `step3b_decompose.py`, `step3b_audit_labels.py` | |
| `checks.parquet` | `step3b_finalize_checks.py` | 559,986 (3.9 per question) |
| `pass_rates_shard*.parquet` | `step4_difficulty_scan.py` | 145,592 |
| `pool.parquet` | `step4_build_pool.py`, `step4_downscale_images.py` | 92,839 (38,298 positive, 54,541 negative) |
| `<OUTPUT_PREFIX>_{plain,opsv}.parquet` | `step4_build_training_set.py` | 57,447 (38,298 positive, 19,149 negative) |

## The steps in detail

### Step 1: dense captioning

`prepare_questions.py` first splits the ZwZ-RL `problem` into the bare question, its choices and the text
of the correct answer. `step1_caption.py` then writes two captions per sample with Qwen3.5-27B: a
*regional* caption of the boxed image (one generation for the attributes of the queried objects, one for
their relations to the rest of the scene) and a *global* caption of the image without the box. The
proposer is text-only, so these captions are all it knows about the image.

### Step 2: propose-verify loop

1. **Propose** (`step2_propose.py`). GPT-OSS-120B rewrites the question so that exactly one premise (an
   object, an attribute or a relation) contradicts the captions, and writes the answer that points out
   the false premise and the reason. `step2_leakage_refine.py` is a text-only self-check of the proposer:
   a question whose wording already gives its own answer away ("What is the color of the green tree?") is
   re-proposed before any image is consulted.
2. **Verify** (`step2_verify_question.py`, `step2_verify_answer.py`). GPT-OSS-120B writes one binary
   question that asks whether the edited premise holds, and Qwen3.5-27B answers it on the image. "No"
   accepts the negative question. "Yes" rejects it: the premise is true after all, usually because the
   captions missed something.
3. **Re-propose** (`step2_repropose.py`). For rejected rows the proposer writes a new edit, with the
   verification question and the verifier's description of what it saw appended to its context.

Steps 2 and 3 repeat for `ROUNDS` rounds; each later round only re-checks the rows that were re-proposed
in the round before (`step2_loop_prep.py`). `step2_loop_merge.py` writes the last version of every row
and the per-round counts (`negatives_stats.md`, Table 8 of the paper). Rows that are rejected in the last
round are re-proposed once more and kept without another check.

### Step 3: ground-truth annotation

**(a) Answers** (`step3a_denial_options.py`, `step3a_assemble_mcq.py`). Every question is multiple-choice.
The correct option of a negative question is the one that identifies its false premise, taken from the
proposer's answer and rephrased for variety. So that this option does not mark the negatives, every
positive question also carries one premise-denial option, which is false there. The ZwZ-RL data has two
question formats and both are kept: letter questions (`format: mcq`, four choices plus the denial
option) and relative-position questions (`format: relpos`, a list of position phrases plus the denial).
Pairs that cannot be assembled cleanly are dropped with their reason logged (1,200 in our run).

**(b) Golden verification Q&As** (`step3b_decompose.py`, `step3b_audit_labels.py`,
`step3b_finalize_checks.py`). GPT-OSS-120B decomposes every question into atomic yes/no checks of its
premises, in dependency order. For a positive question all checks are "yes". For a negative question the
checks are labeled from the proposer's reason; a second pass audits these labels under explicit scope
rules ("no" only for checks that assert or are anchored to the edited entity) and pairs whose negative
ends up without any "no" are dropped. The result is one row per check.

### Final training set

1. **Difficulty scan** (`step4_difficulty_scan.py`). The base model answers every row 8 times at
   temperature 1.0, with the image budget used in training.
2. **Pool** (`step4_build_pool.py`). A row all 8 rollouts get right carries no learning signal and is
   dropped; a positive that no rollout gets right is dropped as well. Negatives that no rollout rejects
   are kept, since they are the failure VERVE targets. The golden verification Q&As are attached here
   (`extra_info.sub_questions` / `sub_answers`).
3. **Image tail** (`step4_downscale_images.py`). Relative-position questions use the full image; those
   above 12.8 MP are re-encoded at 12.8 MP into `IMAGE_DIR/images_ds13/`.
4. **Training set** (`step4_build_training_set.py`). All positives of the pool plus half as many
   negatives (stratified over the two formats, first by `pair_id`, no random seed), written once per
   mode. The two files hold the same rows and differ only in the prompt text, to match
   `EasyR1/examples/format_prompt/perception.jinja` (plain) and `perception_opsv.jinja` (OPSV).

## Running a single script

Each script is configured by environment variables, listed in its docstring. `INPUT_FILE` and
`OUTPUT_FILE` are always explicit:

```bash
INPUT_FILE=$WORK_DIR/captions.parquet OUTPUT_FILE=$WORK_DIR/proposals_raw.parquet \
MAX_ROWS=200 TP_SIZE=2 python step2_propose.py
```

`MAX_ROWS` (where a script lists it) runs the first rows only. Model outputs that cannot be parsed are logged next to the output
(`<output>.bad_json.jsonl`) and the row keeps a failure status; `RETRY=parse_failed,invalid` redoes them
where the script supports it.
