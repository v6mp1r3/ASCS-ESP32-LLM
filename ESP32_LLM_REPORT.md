# Final report: a tiny story-writing LLM on a classic ESP32 (ESP-WROOM-32)

## 1. Goal and what changed from the plan
**Original plan:** run the 28.9M-parameter `esp32-ai` TinyStories model on an ESP32-S3 N16R8
(16 MB flash, 8 MB PSRAM) and measure tokens per watt.

**Actual hardware** (read with `esptool flash-id`):

| | This board | Plan needed |
|---|---|---|
| Chip | ESP32-D0WD-V3 rev 3.1, 2 × Xtensa LX6 @ 240 MHz | ESP32-S3 (LX7 + SIMD) |
| Flash | 4 MB | 16 MB (that model alone is 14.9 MB) |
| PSRAM | none (about 300 KB usable heap) | 8 MB |

**Decision:** the planned model cannot fit, so the goal became "the smartest story model that
fits in 4 MB of flash and about 300 KB of RAM and still runs at a readable speed". There are two
deliverables:
- **v1:** Karpathy's `stories260K` (260K parameters, fp32), ported and optimized for this board.
- **v2:** a custom **1.61M-parameter** model, trained from scratch for this board on Google Colab,
  stored as int8 and running on both cores.

## 2. Architecture of the on-board runtime (both versions)
A C port of llama2.c `run.c` running as an Arduino sketch:
- Transformer: RMSNorm, RoPE (interleaved pairs), grouped-query attention, SwiGLU FFN, tied
  input and output embeddings, no biases.
- Tokenizer: BPE encode by merge scores, embedded in the firmware. Sampling: temperature plus
  top-p (0.9) with a xorshift RNG.
- **Weights live in flash** as `const` arrays. They are memory-mapped and read in place through
  the 32 KB flash cache, so RAM holds only activations and the KV cache.
- **Context length is chosen at boot** from free heap (minus a 32 KB reserve).
- Serial commands: a story opening, `/t <temp>`, `/seed <n>`, and `/ppl <text>` (perplexity by
  teacher forcing, also used for benchmarks).

## 3. Techniques and decisions
| Technique | Why | Effect |
|---|---|---|
| Flash-resident weights | No PSRAM. Weights cannot be copied to RAM | Models up to about 3 MB fit (Huge APP partition) |
| **int8 KV cache** (one fp32 scale per position, layer and K/V vector) | RAM is the limit on context | v1: 3.3× smaller cache, context 137 → 512, −1% speed, ±0.004 nats |
| Custom model sized to the board (8 layers, dim 128, FFN 352, 4 heads / 2 KV heads) | stories260K is small and makes many mistakes | 6.2× more parameters in 1.76 MB |
| Custom 1024-token BPE vocabulary trained on TinyStories | More characters per token means more text per second | 3.04 chars/token |
| GQA (2 KV heads) | Halves KV cache bytes per token | Longer context in the same RAM |
| **Q8_0 int8 weights** (group 32) + int8 activations, int32 dot products | A 1.6M fp32 model would be 6.4 MB, too big. int8 is 4× smaller | Quality cost +0.0008 nats (measured) |
| **Dual-core matmul** (FreeRTOS worker pinned to core 0, task notifications) | Arduino uses only one core | 6.2 → 10.0 tok/s (1.6×) |
| Training recipe: AdamW (0.9/0.95, wd 0.1), lr 2e-3, warmup 200, cosine to 2e-4, fp16 autocast, grad clip 1.0, scaled residual init, about 200 tokens per parameter | A small model needs many tokens to get good | Val ppl 3.89 |
| Training on Colab T4 instead of local CPU | The CPU run was far too slow | 10k steps in 27.6 min (220K tok/s) |
| Quantization-aware evaluation in `export.py` | Check that the board's int8 maths matches the trained model | fp32, w8a8 and w8a8+kv8 losses reported |

## 4. Final results
### v1: stories260K (single core, `/ppl` on 2 fixed texts of 123 tokens)
| Config | MHz | Context | tok/s | NLL text 1 | NLL text 2 |
|---|---|---|---|---|---|
| fp32 KV | 240 | 137 | 18.3 | 0.79989 | 1.07470 |
| **int8 KV** | 240 | **512** | 18.1 | 0.80047 | 1.07084 |
| int8 KV | 160 | 512 | 15.8 | same | same |
| int8 KV | 80 | 512 | 11.4 | same | same |

Speed falls more slowly than the clock (63% of the speed at 1/3 of the clock) because part of
the time goes to flash reads. A lower clock is therefore likely better for tokens per joule.

### v2: custom 1.61M model
| Validation (official TinyStoriesV2 valid, 7.25M tokens) | loss | perplexity |
|---|---|---|
| fp32 | 1.3591 | 3.893 |
| int8 weights + activations | 1.3597 | 3.895 |
| + int8 KV (exactly what the board runs) | 1.3599 | **3.896** |

| On the board (240 MHz) | v1 | v2 |
|---|---|---|
| Speed | 18.1 tok/s (1 core) | **10.0 tok/s (2 cores)** |
| Characters per second | about 47 | about 30 |
| Text 1: nats per char (lower is better) | 0.299 | **0.230** (−23%) |
| Text 2: nats per char | 0.470 | **0.416** (−11%) |
| Context | 512 | 152 |

### Energy (estimated, not measured)
No power meter was available, so these figures are **estimates** from typical datasheet currents
for the ESP32 (Wi-Fi and BT off), plus the rest of the dev board: CP2102 USB chip about 20 mA,
flash about 15 mA, power LED about 5 mA, and a linear regulator (input current ≈ output current).
Power = 5 V × board current.

| Config | Est. board current | Est. power | tok/s (measured) | **Est. tok/J** | Est. chars/J |
|---|---|---|---|---|---|
| v1, 1 core, 240 MHz | 90–110 mA | 0.45–0.55 W | 18.1 | **33–40** | 85–105 |
| v1, 1 core, 160 MHz | 70–85 mA | 0.35–0.43 W | 15.8 | **37–45** | 95–115 |
| v1, 1 core, 80 MHz | 60–70 mA | 0.30–0.35 W | 11.4 | **33–38** | 85–100 |
| v2, 1 core, 240 MHz | 90–110 mA | 0.45–0.55 W | 6.2 | **11–14** | 34–42 |
| v2, 2 cores, 240 MHz | 100–120 mA | 0.50–0.60 W | 10.0 | **17–20** | 50–60 |

Takeaways (they follow from the estimates and should be confirmed with a meter):
- **Dual core is the most efficient way to run v2:** 1.6× the speed for an estimated 10% more
  power.
- **The clock sweep is roughly a draw.** The fixed board overhead (USB chip, LED, flash) is
  about 40 mA at any clock, so 160 MHz is only slightly better per joule and 80 MHz is not
  better. On a bare module without the USB chip, a lower clock would help more.
- v2 spends about 2× the energy per character of v1. That is the price of the better text.

**Conclusion:** v2 is clearly smarter (more coherent stories, much lower loss per character)
while still streaming text faster than a person reads. v1 remains the faster option with a
longer context.

Sample (v2, temp 0.8, seed 42):
> Once upon a time, there was a little dog named Spot. Spot was very enthusiastic. He loved to
> play outside with his friends. One day, Spot and his friends were playing in the park...

## 5. Problems solved along the way
- No COM port: installed the CP2102 driver → COM3.
- Compile error `cc1plus: @C:\Windows\TEMP\...: Invalid argument`: Explorer had a stale `TEMP`.
  Fixed by broadcasting `WM_SETTINGCHANGE "Environment"`. A fallback launcher is on the Desktop.
- Disk C: full: cleared temp files and caches several times.

## 6. Files
| Path (under `Documents\Arduino`) | What |
|---|---|
| `esp32_story/esp32_story.ino`, `model_data.h` | v1 sketch and stories260K weights |
| `esp32_story/tools/` | `convert.py` (bin → header), `count_tokens.py`, `eval_texts.txt` |
| `esp32_story/train/` | `prep.py` (tokenizer + data), `train.py`, `export.py` (int8 header + quant eval) |
| `esp32_story_v2/esp32_story_v2.ino`, `model_data.h` | v2 sketch (int8, dual core) and weights |
| `esp32_story/README.md`, `esp32_story_v2/README.md` | Per-version details |

Credits: llama2.c, stories260K and tok512 by Andrej Karpathy (MIT). The TinyStories dataset is by
Eldan and Li. The int8 KV cache, int8 runtime, dual-core matmul, custom model, training and
measurements are this project's own work.
