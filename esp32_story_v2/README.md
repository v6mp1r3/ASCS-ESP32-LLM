# ESP32 tiny story writer v2: a 1.6M-parameter TinyStories model trained for this board

v2 of `esp32_story`. It is a model trained from scratch for a classic ESP32 (4 MB flash, no
PSRAM), 6.2× bigger than stories260K, stored as int8 and running on both cores.

## Model
| | v1 (stories260K) | v2 (this) |
|---|---|---|
| Parameters | 260K, fp32 | **1.61M, int8** (group 32, fp32 scale per group) |
| Layers / dim / FFN | 5 / 64 / 172 | 8 / 128 / 352 |
| Heads (KV heads) | 8 (4) | 4 (2), grouped-query attention |
| Vocabulary | 512 | 1024 BPE trained on TinyStories (3.04 chars/token) |
| Weights in flash | 1016 KB | 1568 KB int8 + 196 KB scales |
| Context on board | 512 | 152 (int8 KV cache, 1104 B/token) |

## Training (Google Colab, Tesla T4)
- Data: first 1 GB of `TinyStoriesV2-GPT4-train.txt` (1.31M stories, 346M tokens). Validation
  uses the official `TinyStoriesV2-GPT4-valid.txt` (27,630 stories, 7.25M tokens).
- 10,000 steps × 128 × 256 tokens = 328M tokens (about 1 epoch, about 200 tokens per parameter),
  27.6 min at 220K tokens/s.
- AdamW (β 0.9/0.95, wd 0.1), lr 2e-3, 200-step warmup, cosine decay to 2e-4, fp16 autocast,
  grad clip 1.0. Tied embeddings, scaled init on residual projections.
- Scripts: `../esp32_story/train/prep.py`, `train.py`, `export.py`.

| Validation (official) | loss (nats/token) | perplexity |
|---|---|---|
| fp32 | 1.3591 | 3.893 |
| int8 weights + int8 activations | 1.3597 | 3.895 |
| + int8 KV cache (what runs on the board) | 1.3599 | **3.896** (Δ +0.0008 nats) |

## On the board (240 MHz)
| | v1 | v2 |
|---|---|---|
| Speed | 18.1 tok/s (1 core) | **10.0 tok/s (2 cores)**, 6.2 tok/s on 1 core |
| Characters per second | about 47 | about 30 |
| Text 1 (327 chars): nats per char | 0.299 | **0.230** (23% lower) |
| Text 2 (278 chars): nats per char | 0.470 | **0.416** (11% lower) |

The texts are in `../esp32_story/tools/eval_texts.txt`. Nats per character compares models with
different tokenizers fairly (total NLL ÷ characters). Lower is better.

Sample (temp 0.8, seed 42, prompt "Once upon a time, there was a little dog"):
> Once upon a time, there was a little dog named Spot. Spot was very enthusiastic. He loved to play
> outside with his friends. One day, Spot and his friends were playing in the park. They were
> running and jumping and having a great time. After a while, Spot's mom called out, "Spot, it's
> time for lunch!" ...

## Use
Same as v1: Board **ESP32 Dev Module**, Partition Scheme **Huge APP (3MB No OTA/1MB SPIFFS)**,
Serial Monitor 115200 baud with Newline. Commands are `/t`, `/seed` and `/ppl`. Build switches
are `CPU_MHZ` and `DUAL_CORE`.
