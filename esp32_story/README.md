# ESP32 tiny story writer (stories260K on a classic ESP32)

A TinyStories language model running fully on an ESP-WROOM-32. It streams a story to Serial
Monitor and reports tokens/second. It is a port of Karpathy's llama2.c `run.c` (MIT) running the
`stories260K` checkpoint from `karpathy/tinyllamas`.

## Why not the 28.9M esp32-ai checkpoint
| | This board (read with `esptool flash-id`) | esp32-ai needs |
|---|---|---|
| Chip | ESP32-D0WD-V3 rev 3.1, 2 × Xtensa LX6, 240 MHz | ESP32-S3 (LX7 + PIE SIMD) |
| Flash | 4 MB | 16 MB (model alone is 14.9 MB) |
| PSRAM | none | 8 MB octal |

The 260K model fits: 1016 KB of fp32 weights are compiled into flash and read in place through
the flash cache. RAM holds only the activations and the KV cache.

## Setup
- Board: **ESP32 Dev Module**, Partition Scheme: **Huge APP (3MB No OTA/1MB SPIFFS)**
- Arduino-ESP32 core 3.3.13, Arduino IDE 2.x (bundled arduino-cli)
- Serial Monitor at 115200 baud, line ending **Newline**
- Commands: type any story opening, or use `/t <temp>` (0 = greedy), `/seed <n>` (0 = random),
  `/ppl <text>` (perplexity of a fixed text by teacher forcing)
- Build switches (`-D` or edit the top of the sketch): `KV_INT8` (1 = int8 cache, the default; 0 = fp32)
  and `CPU_MHZ` (80 / 160 / 240)

Regenerate the model header after changing the model files:
`python -I tools/convert.py model_src/stories260K.bin model_src/tok512.bin model_data.h`

## Results (on the board, single core, Wi-Fi/BT never started)
Speed and perplexity come from `/ppl` over the two texts in `tools/eval_texts.txt`
(123 tokens each, 122 scored). Each text is a fixed workload, so the rows compare directly.

| Config | CPU MHz | Context | KV bytes/token | tok/s | NLL text 1 (nats) | NLL text 2 (nats) | Δ NLL vs fp32 |
|---|---|---|---|---|---|---|---|
| fp32 KV (baseline) | 240 | 137 | 1312 | 18.3 | 0.79989 | 1.07470 | 0 |
| **int8 KV** | 240 | **512** | **392** | 18.1 | 0.80047 | 1.07084 | +0.0006 / −0.0039 |
| int8 KV | 160 | 512 | 392 | 15.8 | 0.80047 | 1.07084 | same as 240 |
| int8 KV | 80 | 512 | 392 | 11.4 | 0.80047 | 1.07084 | same as 240 |

- **int8 KV cache:** one symmetric fp32 scale per position, layer and K/V vector (32 values).
  It cuts the cache bytes 3.3×, so the context grows from 137 to the model's full 512 tokens.
  The speed cost is about 1% and the perplexity change is within ±0.004 nats.
- **Clock sweep:** speed scales sublinearly. At 1/3 of the clock the board still runs at 63% of
  the speed (11.4 / 18.1), because part of each token is spent waiting on flash reads (1 MB of
  weights per token, through a 32 KB cache). That makes a lower clock a likely tokens-per-joule win,
  which has to be checked with a power meter.
- **Long stories:** attention cost grows with position. A full 501-token greedy story averages
  12.9 tok/s at 240 MHz.
- **Greedy text:** the fp32 and int8 builds give identical text for about 20 tokens, then split.
  Both continue coherently, so the outputs are close in quality but not byte-identical.

## Not measured yet
- **Power (W, tok/J):** needs a logging USB meter between the PC and the board. Measure idle and
  generating means over at least 60 s per config, 3 runs each, then tok/J = tok/s ÷ P_gen.
- **Dual core:** splitting matmul rows across both cores.
- **Repeats:** each row is one run. The timing was identical across the two texts, but
  report 3 runs with their spread in the final table.

## Limits
- The evaluation texts are TinyStories-style stories written for this test, not the official
  held-out split. Δ NLL between builds is still valid because both builds score the same tokens.
- Power figures, once measured, would be board-level (CP2102, regulator and LED included).

## Credits
llama2.c and the stories260K checkpoint and tokenizer by Andrej Karpathy (MIT). The int8 KV
cache, flash-resident weights, perplexity command and measurements are this project's own work.
