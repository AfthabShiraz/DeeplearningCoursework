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

## Safe checks

Run `python workflow.py preflight` on the training computer to inspect packages, hardware, free space, output permissions and monitoring. These checks do not benchmark real training. On NVIDIA machines install `python -m pip install nvidia-ml-py` for optional NVML monitoring. The CPU sampler uses psutil. Check Moodle for the approved tracker, exclusions and AI policy.

Use `python workflow.py sample --download` to fetch at most six pinned JPEGs, one per task and split. Use `python workflow.py sample` for cached samples only. In Jupyter enable SAMPLE_CHECK and DOWNLOAD_SAMPLES and leave the full controls off. The sample path decodes images and checks two/five logits with synthetic features. It cannot train or create assessed results.

## Data preparation

The default source is [QCRI/CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708), following the lecturer’s clarification of 11 December 2026. **No agreed-label ZIP is required for this mode.** Use the existing train, dev (validation) and test JSON files with string IDs and exact image paths. No agreement filtering, resplitting or sampling in assessed mode. C1 shares A. Legacy TSV mode is available only via --source tsv. The old check_fallback.py is an optional historical comparison, never required by the new workflow.

| Class | Training | Validation | Test |
|---|---:|---:|---:|
| A informative | 8,341 | 1,407 | 1,373 |
| A not informative | 5,267 | 830 | 864 |
| B affected individuals | 692 | 117 | 132 |
| B infrastructure and utility damage | 2,039 | 273 | 338 |
| B rescue, volunteering or donation | 2,323 | 353 | 340 |
| B other relevant information | 3,294 | 605 | 578 |
| B not humanitarian | 5,260 | 889 | 849 |
| Each task before exclusions | 13,608 | 2,237 | 2,237 |

A preserves the supplied binary labels. B maps injured_or_dead_people and missing_or_found_people to affected_individuals, and vehicle_damage to infrastructure_and_utility_damage. Keep other labels. Report the retained affected count and F1. Published scores use different splits.

For a report, see results/PART/dataset/ for methods.txt, mapping.csv, counts.csv, pairs.csv, exclusions.csv and path_differences.csv. One pinned pair has a filename different from its image ID. Preserve the supplied path and verify exclusions with the team. Put any agreed exclusions in data/exclude.txt, one image ID per line, and reasons in data/exclusion_reasons.json as an ID-to-reason object. Keep these and identical manifests for each model in a task.

## Full run on the training machine

1. Fill in settings.py and check monitoring before development. Restart the kernel after edits. Select one part and switch off sample mode.
2. Enable FULL_DATA, PREPARE and ALLOW_DOWNLOAD. Either set CACHE to a trusted PyTorch dictionary keyed by string image_id with 512-element features for the **Hugging Face pairs**, or enable RUN_FEATURE_EXTRACTION. With CACHE only the split JSON files are needed. Otherwise full preparation fetches JPEGs by path, may fetch torchvision weights and caches frozen ImageNet ResNet18 features in a shared SQLite database. Budget at least 10 GB plus dependencies and output space.
3. Turn off download and extraction after preparation. Keep FULL_DATA and PREPARE on to reopen inputs. Select RUN_TRAINING only when ready. Choose MODELS and SEEDS or leave the full defaults. Repeat for each part. Training-only vocabulary and weights are fitted independently.
4. Turn training off and use FINAL_EVALUATION only once choices are frozen with all seeds and models. Enable BUILD_IMPACT after resolving incomplete logs. Restore switches before sharing.

## Command line alternative

Preview only with `python workflow.py preview --part A`. The commands below **do run** the full CPU workflow. Use only when ready. For auto-selection remove every `--device cpu` (CUDA, MPS, CPU in order). If a backend lacks a required operation, use CPU consistently for the comparison. Use the same device across restarts. With supplied features replace --extract with --cache data/features.pt and include the cache option on train and final commands too.

```sh
python workflow.py prepare --full --part A --download --extract --device cpu
python workflow.py prepare --full --part B --download --extract --device cpu
for part in A B C; do
    python workflow.py train --full --part "$part" --device cpu
done
# Only after freezing all model choices
for part in A B C; do
    python workflow.py final --full --part "$part" --device cpu
done
python workflow.py impact
```

A single run uses `python workflow.py train --full --part A --models cnn --seeds 0 --device cpu`. Exclude C from the loops to omit the optional extension.

## Restart after a failure

A and B can list the same images in different orders. Each task retains its own ordered rows, labels, vocabulary and splits. C uses A's inputs. The cache at `cache/images/shared.sqlite3` identifies each 512-vector by the SHA-256 digest of the image bytes and the encoder version. Only missing vectors are encoded. Completed batches of up to 64 survive interruptions. Compatible complete legacy task snapshots can seed the database. Keep old partial shards as backups.

On reopening, unchanged paths with matching sizes and nanosecond modification times skip JPEG validation. Set `VERIFY_ALL = True` or use `python workflow.py prepare --full --part A --verify-all` after a restore or if damage is suspected. This rechecks retained images even when file metadata matches. Enable downloads for repairs and extraction for missing vectors. Supplied features bypass JPEG checks.

Use a single writer. Completed seeds are reused automatically. An interrupted seed must restart at epoch one. Reopen the same project with PREPARE enabled, select just the intended part, model and seed and set RETRY and RUN_TRAINING to True. Reset them after use. The CLI equivalent for one seed is `python workflow.py train --full --part A --models cnn --seeds 0 --device cpu --retry`. Explicit retry is also needed if this project finds an incompatible run for that seed. Input data, code, device and PyTorch changes may invalidate prior versions. Keep a backup and only load trusted project files. Training progress lives in memory until completion. Epoch log entries are for measurement only.

- cache/ contains the shared image database, paired manifests and task inputs including vocabulary, lengths, tokens and labels.
- checkpoints/PART/MODEL/SEED/VERSION/best.pt stores the selected weights or majority class, validation score, configuration, history and identity. Preserve matching inputs and code. Select one checkpoint per compulsory task for submission.
- results/PART/current.txt identifies the most recent successful final report folder. Inspect its summary, runs, literature comparison, review examples and class metrics. Model and seed subfolders contain probabilities, matrices and learning curves. Class indices follow data.LABELS. Matrices use the median validation seed. Majority has no seed variation. Part A comparisons.csv aligns tweet/image IDs and records the comparator. review.csv selects up to six cases with differing correctness. Every final pass evaluates afresh. Keep test results out of model selection.
- Parts A and B start independently. Adam uses 0.001, batches of 64, patience 3, and 20 epochs maximum. B uses reciprocal training frequencies in weighted cross-entropy. C uses indicators (flags), dropout with indicators (drop) and dropout with zero indicator channels (no_flags), all with the same 706-wide input. The two dropout arms each drop text with probability .15 or image with probability .15 during training. All C conditions use fixed masks generated with seed 2026.

## Transfer between group members

**Sender.** Run `python workflow.py export --parts ABC` after final evaluation. Use AB for compulsory tasks only. Add --include-c for a selected C model. The ZIP in exports/ includes the latest task reports, all local attempt logs, predictions, histories, dataset manifests, selected validation-best learned weights, labels, vocabulary, preprocessing, versions and checksums. Use one project per study. Review missing entries before submission. Share privately with your group. CSVs include tweet text and IDs. No original images, Python environment, account credentials or automatic upload are required. Inspect custom log text for sensitive information.

**Recipient.** Use the same code version. Run `python workflow.py import --bundle FILE.zip` to validate and import, or `python workflow.py rebuild --bundle FILE.zip` to import and recreate tables, confusion matrices, learning curves and impact outputs. Replace FILE.zip with the actual path. Each bundle has a separate imports/ folder. Repeated import reuses verified files. Rebuilt reports have their own rebuilt/ folder and do not modify sender files or aggregate duplicate imports. Read the missing field list if environmental output is blocked. No data download, training or model inference is needed. Checksums detect corruption, not provenance. Only use trusted group bundles.

**Individual model.** For direct CPU inference, `from handoff import restore` then `model, spec = restore("imports/ID/models/A.pt")`. For a validation score on already prepared compatible inputs run `python workflow.py evaluate-model --full --part A --device cpu --model-file imports/ID/models/A.pt`. Replace ID with the actual import folder. Include --cache if used for preparation. Use --split test --final-test only for an explicitly authorised final evaluation. These single-model scores are separate from three-seed summaries. Portability checks use vocabulary, labels, source and content, independent of device or local timestamps.

## Environmental Impact of Model Development

A background sampler records system CPU and selected NVIDIA GPU activity as fractions from 0 to 1, counts and intervals. Unsupported counters, including Apple GPU utilisation, remain unavailable with a reason. These include other processes and are not electrical measurements. No retrospective wattage conversion is performed. For a shared journal record supplementary runs with tracking.track.

Local verification and preparation are timed separately. Original dataset transfers pause timing and utilisation sampling. Preparation includes any initial torchvision weight setup. Inspect `images_verified`, `verification_hits`, `images_repaired`, `features_encoded` and `features_reused` in JSON. Repairs are included in verified counts and imported vectors are included in reuse. Reusing a vector counts only the work of loading it.

Sample previews are unlogged by default. For a real development check enable RECORD_SAMPLE_DEBUG or run `python workflow.py sample --record-debug`. For independent notebook work use, for example, `with track("development", CFG, kind="debug", reason="review exclusions"):` around the relevant code. Nested operations share the outer timer. Run automated tests separately.

Environmental reports and exports record a cutoff and activity ID. Their own generation cost stays in the local log for the next snapshot. Fill in missing measurements before aggregating again. Recipient rebuilds record their own time in `rebuilt/activity/`, separately from the sender's logs. Account for these separately in the group report.

Each attempt starts with logs/ID.json. Preserve all logs, including failures. For a team tracker, record its version and per-attempt kwh, intensity (gCO₂e/kWh), source, method and kg in the corresponding JSON. Use the tracker around each distinct run. No specific tracker was named in the brief. The built-in estimate uses effective watts = CPU rated watts × utilisation + GPU rated watts × utilisation + RAM watts. Set watts, pue, intensity, source, ram_gb and assumptions in settings.py. Enter power_low and power_high as plausible multipliers on central power, and intensity_low and intensity_high in gCO₂e/kWh. Document the hardware and rationale. No generic carbon factor is assumed.

For interrupted sessions, epoch log elapsed seconds are a lower bound. Reconstruct missing measurements explicitly. Use tracking.track as a context manager for separate debug and search work, with kind, task, part, seed, model, fraction and reported status. Capture substantial notebook re-execution and output generation. Original downloads and centrally supplied cache production are excluded. Saving the completed model counts within training. Use activity="training" for exploratory training. Provide reported=True or False for exploratory work. Missing or ambiguous legacy fields must be verified. The wasted-compute denominator is training kWh only. Failed attempts and unreported exploration count once in the numerator. Interrupted attempts keep their own status. The impact command rebuilds logs/experiments.csv from JSON. Missing measurements block totals and chart display. Read the returned report folder under results/environment. Only completed reports have a manifest. Older folders are preserved. Avoid editing generated CSVs directly.

Scaling assumes unchanged hardware, run count, epochs and intensity. Plotting is fixed and remaining stages scale linearly as a first approximation. Refine for startup, storage or changed search breadth. Energy per model includes matching training attempts and evaluation. Shared preparation is in group totals. Efficiency uses macro-F1 on a 0–1 scale. Marginal cost compares with ordinary fusion per percentage point. Use the notebook worksheet to write your actual 500–800 words.

## Submission and sources

Include code, dependencies, README, run configurations and hardware, experiment log, selected checkpoints for both compulsory tasks, predictions, charts, metrics, error analysis and environmental section. Exclude raw archives, the environment and redundant caches. Address design, comparisons, imbalance, extension, limitations and each member's contributions in the 8–10 minute group video. Complete the analysis from real outputs. Do not present synthetic checks as findings.

Credit [Alam et al. (2018)](https://arxiv.org/abs/1805.00713), [Ofli et al. (2020)](https://arxiv.org/abs/2004.04917), [torchvision ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and any additional resources used. Keep applicable licences. Document AI assistance in line with Moodle.

## Local A/B development study

Use `CrisisMMD_Experiments.ipynb` from this directory or the commands below. All notebook switches start off. Keep `CrisisMMD.ipynb` and the existing Part C results unchanged. The original test scores have already been viewed. Disclose this second development round and use validation Macro-F1 for every decision. The test split is reserved for the locked evaluation.

The project expects the pinned Hugging Face JSON and image folders under data/. On a new machine use the original full preparation instructions above first, or pass --download --extract to the first paired command. If you have a trusted feature dictionary pass --cache PATH consistently. Text-only screening needs only the pinned JSON files. Keep a single experiment writer. Configure environmental assumptions in settings.py or supplement logs with measured data. Blank values mean unknown energy.

### Suggested order

Run each line separately. Select --parts A or --parts B for one task. Use --device cpu, mps or cuda to override hardware detection.

```sh
python3 study.py audit
python3 study.py standalone
python3 study.py audit training
python3 study.py text image fusion optimisation imbalance --policy
python3 study.py shortlist --policy
python3 study.py train
python3 study.py evaluate
```

- Audit alone summarises the text and split overlap. With paired stages it also measures the training image vectors. Standalone compares six TextCNN settings at seed 0. The text stage tests changes within the fusion model. Inspect `audit.json`, `comparison.csv`, individual `history.csv` files and the four plots per run.
- T1 and T2 run for 20 epochs with and without a validation scheduler. T2 halves Adam's learning rate after two unimproved validations. Choose the higher best validation score, preferring T1 on a tie. Simulate patience 3, 5 and 7 against that curve and take the shortest one retaining the best epoch, otherwise keep all 20 epochs. These single-seed simulations are diagnostic. Use --policy or USE_SAVED_POLICY for a subsequent pass. Without this flag the default is patience 3 with constant learning rate.
- M0 is the matched fusion reference. M1 normalises URLs, usernames, hashtags and punctuation. M2 and V2 retain words occurring at least twice and three times respectively. M3/E1 use embedding dropout 0.2/0.1. M4 doubles the number of filters. M5 adds masked average pooling. Both use a projection to 192. R0/M9 compare final states and pooled one-layer BiLSTM states in A. I0/I1/I2 compare the original image classifier, normalisation and a deeper head. M6 normalises each modality, M7 projects each to 128 with LayerNorm and ReLU, M8 uses a deeper head with normalisation and dropout. These are compound changes where indicated. Do not attribute an effect to just one component.
- H1 uses AdamW, H2/LR3 use lower learning rates and H3/D3 raise dropout. B also probes smoothing 0.05/0.1 and inverse frequency powers 0.5/0.75/1 using training labels only. The logged training scores use online minibatch predictions with dropout on. Validation uses evaluation mode. Validation loss is ordinary cross entropy even when training uses another objective.
- Shortlist runs any missing screens, then tries a combined fusion candidate using positive seed-0 changes, strongest first for incompatible settings. Compare the baseline and best seed-0 candidate over seeds 0, 1 and 2 by mean validation Macro-F1. Compare recurrent pooling separately in A, retaining the same fusion image branch and head. In B choose weighting on the selected fusion architecture. Review the saved shortlist before final training. The original simple baseline remains available even if projected fusion wins.
- Final training uses compatible completed seeds where available. An interrupted seed restarts from epoch one. Checkpoints and histories are validated before freezing the selection. Run evaluation as a separate command. Its folder includes per-seed predictions, probabilities, confusion matrices for median validation seeds, error examples and summary statistics. Identical completed evaluations are reused. Do not load untrusted local checkpoints.
- Outputs in tuning_results/ and tuning_checkpoints/ stay separate from original reports and are ignored by Git. Activity logs go to logs/ for the existing impact workflow. Comparison tables include attempt IDs, fitting time, parameter counts and any available energy estimates. Use JSON logs for accounting. Include the full search in your report or mark any omitted exploratory attempts reported=false in their JSON. Never count reused attempts twice. Group exports from the original notebook cover the original study only.

For a text-only check before paired preparation, run `python3 study.py standalone`. This stage and the JSON-only audit read existing local split files. In the full comparison, the same training attempt can appear under several names when inputs, version, device, seed and settings match. Count unique attempt IDs. The delta column uses only a matching M0 run. The text feature magnitudes in metrics.json describe a diagnostic sample of up to 256 validation inputs at the **last** epoch, which can differ from the checkpoint selected by Macro-F1. The text_feature_epoch column identifies this explicitly.

When several changes conflict, the combined candidate retains the one with the strongest validation result. In A, recurrent pooling is shortlisted separately. In B, the ordinary and weighted losses use the same fusion configuration and training budget. Never replace an active shortlist with an older selection before evaluation. Completed trials are local to the code version and input identity in config.json.

The experiments notebook selects a local `cache/hf-features.pt` when present. The local Mac run uses that trusted dictionary with 18,082 vectors. For equivalent CLI runs add `--cache cache/hf-features.pt` to every paired command. The local `cache/hf-features.json` records the encoder version, dictionary SHA-256 and image content hashes. The raw JPEG folder alone is incomplete because some images were processed in temporary batches. Neither file is tracked in Git. Keep the feature dictionary and its metadata together. Full 20-epoch diagnostics and early-stopped screens can take considerably longer on this machine than the initial baseline did on the teammate’s RTX laptop.
