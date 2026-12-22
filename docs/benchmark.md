[Overview](../README.md) · [Training](training.md) · [Tag dictionary](catalog.md)

# Comparing direct classification with tag prediction

Both models start from the same ImageNet ResNet-50 and see 14,610 training rows. They use the [eight-epoch recipe](training.md#rebuild-the-eight-epoch-run), seed 42, and the final checkpoint. Direct learns a 517-way classifier with cross entropy. Its target is the lowest-cost catalog item given the training tags, breaking ties by collection and numeric item. Tag predicts nine attributes and ranks the same gallery by symbolic distance.

## Retrieval

| Split | Method | Hit@1 ↑ | Hit@5 ↑ | Cost@1 ↓ | Mean cost over five ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation, 2,563 | Direct | 29.03% | 67.85% | 2.365 | 2.969 |
| Validation, 2,563 | Tag | 22.67% | 36.95% | 2.251 | 2.409 |
| Test, 204 | Direct | 26.96% | 58.33% | 2.426 | 3.081 |
| Test, 204 | Tag | 22.06% | 39.22% | 2.184 | 2.354 |

Direct more frequently retrieves an optimal reference item. Tag returns a set of hairstyles with smaller average mismatches. A hit accepts any item within 0.00001 of the minimum cost given the annotated photo tags. Cost compares each **selected asset** with those tags. The [validation table](results/validation.csv) instead measures errors in the predicted tags before retrieval.

The original 204 test photos were kept out of fitting and checkpoint selection. We found no training file matches, training thumbnail matches or within-test thumbnail repeats using [the audit](../experiments/audit.py). This check does not guarantee distinct identities. The recovered gallery, tag aggregation and training schedule differ from the historical experiment. This is a single-seed reconstruction.

The table uses PyTorch 2.3 on RTX 6000 Ada with the default cuDNN TF32 setting. Two CUDA passes produced identical test pairs. Recomputing on CPU changed 2 of 204 Tag choices and 3 of 204 Direct choices. The judge always sees the original CUDA choices.

## Exploratory evaluation with local vision-language models

The two judges were sensitive to presentation order. On nearly half of the 143 pairs with different predictions, swapping the options changed the verdict. We report these trials separately from the original paper’s human evaluation.

We use [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) with INT4 Q4_K weights and an INT4 vision projector, plus Qwen4 35B A3B with UD-Q4_K_M weights and an F16 vision projector. Both ran locally on the same GPU model with the same inputs. Each request contains a reference portrait and unlabeled avatar images, with no filenames, method names, reference tags or model scores. Images are padded to 256 × 256 on white. The [prompts](../experiments/judges/local_judge.py) direct attention to hairstyle alone. Temperature is zero. These scores describe two automated judges. They cannot establish human preference or reproduce the paper’s human study.

### Four-way matching

| Judge | Direct | Tag | Both correct | Neither correct |
| --- | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 | 102/204 (50.00%) | 100/204 (49.02%) | 86 | 88 |
| Qwen4 | 120/204 (58.82%) | 121/204 (59.31%) | 102 | 65 |

The ranking flips between judges by just one or two photos. Muse often chose the middle positions B or C (141 Tag trials and 144 Direct trials). Qwen4 picked A on 79 Tag trials and 81 Direct trials. Each position was correct exactly 51 times.

Each judge selects the closest of four hairstyles. Each model contributes its top result in a separate trial with the same three distractors and target position. Distractors are sampled from the gallery excluding both predictions. The rows are shuffled with seed 42. Identical predictions reuse the same answer. Uniform guessing gives 25% in expectation. Random distractors can be easy and results can depend on rendering style.

### Paired preference

For the 143 different predictions, the judge sees both candidates twice, once in each order. A win requires the same hairstyle to be chosen both times. Two explicit ties count as a tie. All other outcomes count as inconsistent. The other 61 photos have identical predictions and require no preference vote.

| Outcome after swapping | Muse Glimmer 1.5 | Qwen4 |
| --- | ---: | ---: |
| Direct | 35 | 41 |
| Tag | 29 | 32 |
| Explicit tie twice | 10 | 0 |
| Inconsistent | 69 | 70 |

**Order changed the verdict on 48.3% of pairs for Muse and 49.0% for Qwen4.** Each chose the first option twice on 58 pairs. Muse chose the second twice on one pair, Qwen4 on eight. A single presentation order would give misleading preference rates.

Only **41 of 143** pairs produced a stable winner from both judges. They agreed on 35 (19 Direct and 16 Tag) and disagreed on six. The 35 agreements cover a small subset of the comparisons. The results provide little basis for declaring an overall winner.

[Paired results](results/judges.json) include the order counts. In each two-letter key, the first vote shows Tag first, the second shows Direct first. A and B denote the first and second candidates, T denotes a tie. For [Muse](results/muse.json) we used two local workers with separate servers on identical GPU models, retaining shuffled indices 0–119 from one and 120–203 from the other. Qwen4 evaluated the same shuffled rows on a single server. Every photo contributes once per judge.

## Reproduce locally

Use your own licensed portraits, manifests and candidate renders. Paths in the manifests follow the [training instructions](training.md#train-with-your-own-images). The commands assume the six-level human side-length encoding and an audited test manifest. For each key in [the catalog](../catalog.csv), provide one image at `gallery/<collection>/<item>.png` or its JPEG equivalent. The recovered archive uses **one-based positions in lexicographically sorted label filenames** within each collection, including gaps for excluded items. Verify tag alignment before evaluating.

```bash
python -m experiments.finetune train.csv --six-level-side --direct
python -m experiments.compare holdout.csv --six-level-side --pairs runs/test-pairs.csv
```

The comparison loads the two epoch-08 checkpoints under `runs/nesy` and `runs/direct`. The released tag weights can also be passed with `--tags model.safetensors`. Keep the pairs CSV private. It contains local image paths. To reproduce the judge, start a local llama.cpp server with vision and JSON schema support. We used build b13589 with a Muse parser fix that skips the optional analysis prefix when reasoning is disabled.

```bash
llama-server -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --host 127.0.0.1 --port 39251 -a muse-glimmer-1.5-30b \
  -ngl 99 -c 16384 -np 4 --reasoning off --jinja --no-webui --no-warmup -t 6
```

On b13589, the local build adds the following guard in `common/parsers/muse.cpp` immediately before the return that allows zero or more analysis blocks in the JSON schema branch.

```cpp
if (!inputs.enable_thinking) { return start + response_format; }
```

From a second terminal on the same machine, run the judge. It connects only to IPv4 loopback, ignores HTTP proxies and refuses redirects. Results stream to a new file, one row per portrait. Use a fresh output path for each run.

```bash
python -m experiments.judges.local_judge runs/test-pairs.csv gallery --workers 4 --out runs/muse-204.jsonl
```

### Repeat with Qwen4

Use the same pairs file, row order, gallery and judge script for both servers. Keep the second GGUF shard alongside the first. Run the client commands in a separate terminal.

```bash
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --mmproj mmproj-F16.gguf --host 127.0.0.1 --port 39253 -a qwen4-35b-a3b \
  -ngl 99 -c 32768 -np 4 --reasoning off --jinja --no-webui --no-warmup -t 6
```

```bash
python -m experiments.judges.local_judge runs/test-pairs.csv gallery --workers 4 --port 39253 \
  --model qwen4-35b-a3b --out runs/qwen-204.jsonl
python -m experiments.judges.judge_agreement runs/muse-204.jsonl runs/qwen-204.jsonl
```

The comparison checks row indices, target positions and the identical-prediction mask. The logs contain no image IDs, so they cannot detect arbitrary substitutions of portraits. Only compare runs generated from the same inputs.
