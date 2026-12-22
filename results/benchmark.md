# Comparing direct classification with tag prediction

Both models start from the same ImageNet ResNet-50 and see 14,610 training rows. They use the [eight-epoch recipe](../README.md#rebuild-the-eight-epoch-run), seed 42, and the final checkpoint. Direct learns a 517-way classifier with cross entropy. Its target is the lowest-cost catalog item given the training tags, breaking ties by collection and numeric item. Tag predicts nine attributes and ranks the same gallery by symbolic distance.

## Retrieval

| Split | Method | Hit@1 ↑ | Hit@5 ↑ | Cost@1 ↓ | Mean cost over five ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation, 2,563 | Direct | 29.03% | 67.85% | 2.365 | 2.969 |
| Validation, 2,563 | Tag | 22.67% | 36.95% | 2.251 | 2.409 |
| Test, 204 | Direct | 26.96% | 58.33% | 2.426 | 3.081 |
| Test, 204 | Tag | 22.06% | 39.22% | 2.184 | 2.354 |

Direct more frequently retrieves an optimal reference item. Tag returns a set of hairstyles with smaller average mismatches. A hit accepts any item within 0.00001 of the minimum cost given the annotated photo tags. Cost compares each **selected asset** with those tags. The [validation table](validation.csv) instead measures errors in the predicted tags before retrieval.

The original 204 test photos were kept out of fitting and checkpoint selection. We found no training file matches, training thumbnail matches or within-test thumbnail repeats using [the audit](../audit.py). This check does not guarantee distinct identities. The recovered gallery, tag aggregation and training schedule differ from the historical experiment. This is a single-seed reconstruction.

The table uses PyTorch 2.3 on RTX 6000 Ada with the default cuDNN TF32 setting. Two CUDA passes produced identical test pairs. Recomputing on CPU changed 2 of 204 Tag choices and 3 of 204 Direct choices. The judge always sees the original CUDA choices.

## Local vision-language evaluation

We use [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) with INT4 Q4_K weights and an INT4 vision projector. Each request contains a reference portrait and unlabeled avatar images, with no filenames, method names, reference tags or model scores. Images are padded to 256 × 256 on white. The [prompts](../local_judge.py) direct attention to hairstyle alone. Temperature is zero. These scores describe one automated judge. They cannot establish human preference or reproduce the paper’s human study.

### Four-way matching

| Method | Correct | Matching rate | Only this method correct |
| --- | ---: | ---: | ---: |
| Direct | 102/204 | 50.00% | 16 |
| Tag | 100/204 | 49.02% | 14 |

The judge recovered both targets on 86 photos and neither on 88. The two-photo difference provides little evidence of a visual advantage. The judge picked the middle positions B or C on 141 Tag trials and 144 Direct trials, despite balanced target placement.

The judge selects the closest of four hairstyles. Each model contributes its top result in a separate trial with the same three distractors and target position. Distractors are sampled from the gallery excluding both predictions. The rows are shuffled with seed 42 and each position is correct on exactly 51 of the 204 trials. Identical predictions reuse the same answer. Uniform guessing gives 25% in expectation. Random distractors can be easy and results can depend on rendering style.

### Paired preference

For the 143 different predictions, the judge sees both candidates twice, once in each order. A win requires the same hairstyle to be chosen both times. Two explicit ties count as a tie. All other outcomes count as inconsistent. The other 61 photos have identical predictions and require no preference vote.

| Outcome after swapping | Photos |
| --- | ---: |
| Direct | 35 |
| Tag | 29 |
| Explicit tie twice | 10 |
| Inconsistent | 69 |

**Order changed the verdict on 69 of 143 pairs (48.3%).** Muse picked the first option twice on 58 pairs and the second twice on just one. This sensitivity makes a single-order preference rate misleading. We draw no winner from these votes.

[Aggregate results and model checksums](muse.json) include the order counts. In each two-letter key, the first vote shows Tag first, the second shows Direct first. A and B denote the first and second candidates, T denotes a tie. We used two local workers with separate servers on identical GPU models, retaining shuffled indices 0–119 from one and 120–203 from the other. Every photo contributes once.

## Reproduce locally

Use your own licensed portraits, manifests and candidate renders. Paths in the manifests follow the [training instructions](../README.md#train-with-your-own-images). The commands assume the six-level human side-length encoding and an audited test manifest. For each key in [the catalog](../catalog.csv), provide one image at `gallery/<collection>/<item>.png` or its JPEG equivalent. The recovered archive uses **one-based positions in lexicographically sorted label filenames** within each collection, including gaps for excluded items. Verify tag alignment before evaluating.

```bash
python finetune.py train.csv --six-level-side --direct
python compare.py holdout.csv --six-level-side --pairs runs/test-pairs.csv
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
python local_judge.py runs/test-pairs.csv gallery --workers 4 --out runs/muse-204.jsonl
```
