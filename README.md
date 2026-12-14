# CrisisMMD • local coursework notebook

Open **CrisisMMD.ipynb** from this folder. Keep the Python files beside it. The default notebook only previews the plan and displays source. Nothing is trained or downloaded by default. The original project remains separate. Do not copy old checkpoints into this revision.

## Start locally

Use Python 3.12 or 3.13. From Terminal on macOS, run

```sh
cd ~/DeeplearningCoursework
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m jupyter lab CrisisMMD.ipynb
```

Tests use generated examples in temporary folders, mocked transfers and untrained forward passes. They never call the optimizer or fetch weights. Use the same Python environment for the notebook and CLI. Dependencies target the reviewed Python 3.13 environment. The original notebook's Python 3.9 kernel is too old.

## First run

1. Confirm the Moodle rules on AI use, the approved tracker, image exclusions and any supplied feature cache. Fill in settings.py **before model development** and restart the kernel after editing it. Run the controls cell with all switches off to see the plan.
2. Set PARTS to "A", PREPARE to True and ALLOW_DOWNLOAD to True. Choose one image source below. Rerun controls, measurement and preparation. Keep PREPARE enabled on a fresh kernel to reopen inputs. Turn off downloads and extraction once prepared.
3. When ready on suitable hardware, set RUN_TRAINING to True. Select MODELS = ["cnn"] and SEEDS = (0,) for one final configuration or use None and (0,1,2) for all. Re-run controls and the chosen part. Validation selects checkpoints. The preview lists majority once. Repeat for B and optionally C. Changing the part requires reopening its inputs.
4. When all choices are frozen, turn training off, restore all models and seeds, and enable FINAL_EVALUATION. Run the final cell once per chosen part. Enable BUILD_IMPACT after resolving incomplete logs. Restore switches to False before sharing the notebook.

**Image sources**

- A supplied trusted PyTorch dictionary mapping string image_id to a 512-element tensor can be used via CACHE = "data/features.pt". The notebook downloads only the agreed splits. If the supplied format differs, convert using its ID manifest first. Never assume row order. Obtain the raw images separately for qualitative review if needed.
- Otherwise leave CACHE as None and enable RUN_FEATURE_EXTRACTION for the first preparation of each task. This downloads the raw archive if authorised and torchvision may fetch ImageNet weights. ResNet18 runs in eval mode with its prescribed transforms. Shards of 64 pairs are reused after interruption. Allow at least the brief's 10 GB estimate plus extra space for archives, extraction, dependencies and multiple checkpoint generations.

The official [CrisisMMD site](https://crisisnlp.qcri.org/crisismmd) links are taken from the brief. The primary host failed DNS resolution during verification. [Pinned QCRI fallback](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708) supplies images only. Six fresh sample downloads decoded successfully. The agreed split ZIP is mandatory. The alternative JSONs each have 13,608 training pairs. Matching equal event labels yielded 9,636 and 6,156, which differ from the required 9,601 and 6,126. No automatic relabelling or trimming is performed.

Run `python check_fallback.py` to audit the separate local diagnostic files in ~/Downloads/CrisisMMD-data-check/ or use --root to point to a folder with the seven *_final_data.tsv files, six {informative,humanitarian}_{train,dev,test}.json files and matching data_image paths. Use `python check_fallback.py --download` to fetch any missing annotation files and one sample image per split in a clean installation. These files are excluded from the submission. The audit is independent of assessed preparation.

During preparation all six TSVs and required images are checked. Stale split files are repaired from the archive. A staged repair preserves verified images and attempts local archive recovery before requesting missing files. Data acquisition errors go to acquisition/ outside the energy boundary. To use manual downloads place [CrisisMMD_v2.0.tar.gz](https://crisisnlp.qcri.org/data/crisismmd/CrisisMMD_v2.0.tar.gz) and [crisismmd_datasplit_agreed_label.zip](https://crisisnlp.qcri.org/data/crisismmd/crisismmd_datasplit_agreed_label.zip) in data/downloads/ unchanged. Leave ALLOW_DOWNLOAD off. Invalid archives must be moved aside before retrying. The loader expects one train/dev/test TSV per task with tweet_id, image_id, tweet_text, image and label. It stops on mismatched counts or label sets. Put only teaching-team exclusions in data/exclude.txt, one image ID per line. Record the reasons. Keep original files unchanged.

## Command line alternative

Preview only with `python workflow.py preview --part A`. The commands below **do run** the full CPU workflow. Use only when ready. For auto-selection remove every `--device cpu` (CUDA, MPS, CPU in order). If a backend lacks a required operation, use CPU consistently for the comparison. Use the same device across restarts. With supplied features replace --extract with --cache data/features.pt and include the cache option on train and final commands too.

```sh
python workflow.py prepare --part A --download --extract --device cpu
python workflow.py prepare --part B --download --extract --device cpu
for part in A B C; do
    python workflow.py train --part "$part" --device cpu
done
# Only after freezing all model choices
for part in A B C; do
    python workflow.py final --part "$part" --device cpu
done
python workflow.py impact
```

A single run uses `python workflow.py train --part A --models cnn --seeds 0 --device cpu`. Exclude C from the loops to omit the optional extension.

## Restart after a failure

Use a single writer. Completed seeds are reused automatically. An interrupted seed must restart at epoch one. Reopen the same project with PREPARE enabled, select just the intended part, model and seed and set RETRY and RUN_TRAINING to True. Reset them after use. The CLI equivalent for one seed is `python workflow.py train --part A --models cnn --seeds 0 --device cpu --retry`. Explicit retry is also needed if this project finds an incompatible run for that seed. Input data, code, device and PyTorch changes may invalidate prior versions. Keep a backup and only load trusted project files. Training progress lives in memory until completion. Epoch log entries are for measurement only.

- cache/ contains reusable image shards, paired manifests and task inputs including vocabulary, lengths, tokens and labels.
- checkpoints/PART/MODEL/SEED/VERSION/best.pt stores the selected weights or majority class, validation score, configuration, history and identity. Preserve matching inputs and code. Select one checkpoint per compulsory task for submission.
- results/PART/current.txt identifies the most recent successful final report folder. Inspect its summary, runs, literature comparison, review examples and class metrics. Model and seed subfolders contain probabilities, matrices and learning curves. Class indices follow data.LABELS. Matrices use the median validation seed. Majority has no seed variation. Part A comparisons.csv aligns tweet/image IDs and records the comparator. review.csv selects up to six cases with differing correctness. Every final pass evaluates afresh. Keep test results out of model selection.
- Parts A and B start independently. Adam uses 0.001, batches of 64, patience 3, and 20 epochs maximum. B uses reciprocal training frequencies in weighted cross-entropy. C drops text with probability .15 or image with probability .15 during training. All C conditions use fixed masks generated with seed 2026.

## Environmental Impact of Model Development

Each attempt starts with logs/ID.json. Preserve all logs, including failures. For a team tracker, record its version and per-attempt kwh, intensity (gCO₂e/kWh), source, method and kg in the corresponding JSON. Use the tracker around each distinct run. No specific tracker was named in the brief. The built-in estimate uses effective watts = CPU rated watts × utilisation + GPU rated watts × utilisation + RAM watts. Set watts, pue, intensity, source, ram_gb and assumptions in settings.py. Enter power_low and power_high as plausible multipliers on central power, and intensity_low and intensity_high in gCO₂e/kWh. Document the hardware and rationale. No generic carbon factor is assumed.

For interrupted sessions, epoch log elapsed seconds are a lower bound. Reconstruct missing measurements explicitly. Use tracking.track as a context manager for separate debug and search work, with kind, task, part, seed, model, fraction and reported status. Capture substantial notebook re-execution and output generation. Original downloads and centrally supplied cache production are excluded. Saving the completed model counts within training. Use activity="training" for exploratory training. Provide reported=True or False for exploratory work. Missing or ambiguous legacy fields must be verified. The wasted-compute denominator is training kWh only. Failed attempts and unreported exploration count once in the numerator. Interrupted attempts keep their own status. The impact command rebuilds logs/experiments.csv from JSON. Missing measurements block totals and chart display. Read the returned report folder under results/environment. Only completed reports have a manifest. Older folders are preserved. Avoid editing generated CSVs directly.

Scaling assumes unchanged hardware, run count, epochs and intensity. Plotting is fixed and remaining stages scale linearly as a first approximation. Refine for startup, storage or changed search breadth. Energy per model includes matching training attempts and evaluation. Shared preparation is in group totals. Efficiency uses macro-F1 on a 0–1 scale. Marginal cost compares with ordinary fusion per percentage point. Use the notebook worksheet to write your actual 500–800 words.

## Submission and sources

Include code, dependencies, README, run configurations and hardware, experiment log, selected checkpoints for both compulsory tasks, predictions, charts, metrics, error analysis and environmental section. Exclude raw archives, the environment and redundant caches. Address design, comparisons, imbalance, extension, limitations and each member's contributions in the 8–10 minute group video. Complete the analysis from real outputs. Do not present synthetic checks as findings.

Credit [Alam et al. (2018)](https://arxiv.org/abs/1805.00713), [Ofli et al. (2020)](https://arxiv.org/abs/2004.04917), [torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and any additional resources used. Keep applicable licences. Document AI assistance in line with Moodle.
