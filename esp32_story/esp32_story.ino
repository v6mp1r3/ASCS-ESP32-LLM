// Tiny story writer for a classic ESP32 (ESP-WROOM-32, 4 MB flash, no PSRAM).
// Runs Karpathy's stories260K TinyStories model (llama2.c, MIT licence).
// Weights stay in flash (memory-mapped, read in place); only activations and the
// KV cache use RAM. Type a story opening in Serial Monitor (115200 baud, newline).
//
// Arduino IDE: Tools -> Board -> ESP32 Dev Module,
//              Tools -> Partition Scheme -> Huge APP (3MB No OTA/1MB SPIFFS)

#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_random.h>
#include <math.h>
#include <string.h>
#include "model_data.h"

// ---------------- settings ----------------
static float    TEMPERATURE = 0.8f;   // 0 = always pick the most likely token
static float    TOPP        = 0.9f;   // nucleus sampling cutoff
static uint32_t FIXED_SEED  = 0;      // 0 = new random seed per story; set e.g. 42 to repeat a story
#ifndef CPU_MHZ
#define CPU_MHZ 240           // try 80 / 160 / 240 for the energy sweep
#endif
static const char *DEFAULT_PROMPT = "Once upon a time";
// 1 = int8 KV cache (one fp32 scale per position, layer and K/V; ~3.3x less RAM per
//     token, so ~4x longer stories). 0 = original fp32 cache, for comparison.
#ifndef KV_INT8
#define KV_INT8 1
#endif

// ---------------- model ----------------
#define DIM     MODEL_DIM
#define HIDDEN  MODEL_HIDDEN
#define LAYERS  MODEL_LAYERS
#define HEADS   MODEL_HEADS
#define KVHEADS MODEL_KV_HEADS
#define VOCAB   MODEL_VOCAB
#define HS      (DIM / HEADS)
#define KVDIM   (DIM * KVHEADS / HEADS)
#define KVMUL   (HEADS / KVHEADS)

struct Weights {
  const float *tok_emb, *rms_att, *wq, *wk, *wv, *wo, *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
};
static Weights W;

static float x[DIM], xb[DIM], xb2[DIM], q[DIM], hb[HIDDEN], hb2[HIDDEN], logits[VOCAB];
static float *att = nullptr;                    // HEADS * seq_len
static int seq_len = 0;
#if KV_INT8
typedef int8_t kv_t;
static float *key_scale[LAYERS], *val_scale[LAYERS];  // each seq_len
static float kbuf[KVDIM], vbuf[KVDIM];                 // fp32 K/V of the current token
#define KV_POS_BYTES (2 * LAYERS * (KVDIM * sizeof(int8_t) + sizeof(float)))
#else
typedef float kv_t;
#define KV_POS_BYTES (2 * LAYERS * KVDIM * sizeof(float))
#endif
static kv_t *key_cache[LAYERS], *val_cache[LAYERS];   // each seq_len * KVDIM

#if KV_INT8
// Symmetric int8 over the whole KVDIM vector; returns the scale.
static float quantize_kv(int8_t *dst, const float *src) {
  float amax = 0.0f;
  for (int i = 0; i < KVDIM; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
  float scale = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / scale;
  for (int i = 0; i < KVDIM; i++) dst[i] = (int8_t)lroundf(src[i] * inv);
  return scale;
}
#endif

static void map_weights() {
  const float *p = (const float *)model_weights;
  W.tok_emb = p;   p += VOCAB * DIM;
  W.rms_att = p;   p += LAYERS * DIM;
  W.wq = p;        p += LAYERS * DIM * DIM;
  W.wk = p;        p += LAYERS * DIM * KVDIM;
  W.wv = p;        p += LAYERS * DIM * KVDIM;
  W.wo = p;        p += LAYERS * DIM * DIM;
  W.rms_ffn = p;   p += LAYERS * DIM;
  W.w1 = p;        p += LAYERS * DIM * HIDDEN;
  W.w2 = p;        p += LAYERS * HIDDEN * DIM;
  W.w3 = p;        p += LAYERS * DIM * HIDDEN;
  W.rms_final = p; p += DIM;
  W.wcls = MODEL_SHARED_CLASSIFIER ? W.tok_emb : p;
}

// Allocate the KV cache in small per-layer blocks so it fits fragmented heap.
static bool alloc_state(int n) {
  att = (float *)malloc(sizeof(float) * HEADS * n);
  if (!att) return false;
  for (int l = 0; l < LAYERS; l++) {
    key_cache[l] = (kv_t *)malloc(sizeof(kv_t) * n * KVDIM);
    val_cache[l] = (kv_t *)malloc(sizeof(kv_t) * n * KVDIM);
    if (!key_cache[l] || !val_cache[l]) return false;
#if KV_INT8
    key_scale[l] = (float *)malloc(sizeof(float) * n);
    val_scale[l] = (float *)malloc(sizeof(float) * n);
    if (!key_scale[l] || !val_scale[l]) return false;
#endif
  }
  seq_len = n;
  return true;
}

static void free_state() {
  free(att); att = nullptr;
  for (int l = 0; l < LAYERS; l++) {
    free(key_cache[l]); free(val_cache[l]); key_cache[l] = val_cache[l] = nullptr;
#if KV_INT8
    free(key_scale[l]); free(val_scale[l]); key_scale[l] = val_scale[l] = nullptr;
#endif
  }
  seq_len = 0;
}

static void rmsnorm(float *o, const float *in, const float *w, int n) {
  float ss = 0.0f;
  for (int j = 0; j < n; j++) ss += in[j] * in[j];
  ss = 1.0f / sqrtf(ss / n + 1e-5f);
  for (int j = 0; j < n; j++) o[j] = w[j] * (ss * in[j]);
}

static void softmax(float *v, int n) {
  float mx = v[0];
  for (int i = 1; i < n; i++) if (v[i] > mx) mx = v[i];
  float s = 0.0f;
  for (int i = 0; i < n; i++) { v[i] = expf(v[i] - mx); s += v[i]; }
  for (int i = 0; i < n; i++) v[i] /= s;
}

// out[d] = W[d x n] * in[n]
static void matmul(float *out, const float *in, const float *w, int n, int d) {
  for (int i = 0; i < d; i++) {
    const float *row = w + i * n;
    float v = 0.0f;
    for (int j = 0; j < n; j++) v += row[j] * in[j];
    out[i] = v;
  }
}

static float *forward(int token, int pos) {
  memcpy(x, W.tok_emb + token * DIM, sizeof(x));

  for (int l = 0; l < LAYERS; l++) {
    rmsnorm(xb, x, W.rms_att + l * DIM, DIM);

#if KV_INT8
    float *k = kbuf, *v = vbuf;
#else
    float *k = key_cache[l] + pos * KVDIM;
    float *v = val_cache[l] + pos * KVDIM;
#endif
    matmul(q, xb, W.wq + l * DIM * DIM, DIM, DIM);
    matmul(k, xb, W.wk + l * DIM * KVDIM, DIM, KVDIM);
    matmul(v, xb, W.wv + l * DIM * KVDIM, DIM, KVDIM);

    // RoPE
    for (int i = 0; i < DIM; i += 2) {
      int hd = i % HS;
      float freq = 1.0f / powf(10000.0f, hd / (float)HS);
      float val = pos * freq, fcr = cosf(val), fci = sinf(val);
      int rotn = i < KVDIM ? 2 : 1;
      for (int r = 0; r < rotn; r++) {
        float *vec = r == 0 ? q : k;
        float v0 = vec[i], v1 = vec[i + 1];
        vec[i] = v0 * fcr - v1 * fci;
        vec[i + 1] = v0 * fci + v1 * fcr;
      }
    }

#if KV_INT8
    key_scale[l][pos] = quantize_kv(key_cache[l] + pos * KVDIM, k);
    val_scale[l][pos] = quantize_kv(val_cache[l] + pos * KVDIM, v);
    const float *ks = key_scale[l], *vs = val_scale[l];
#endif

    // multi-head attention (grouped-query)
    const float inv_sqrt_hs = 1.0f / sqrtf((float)HS);
    for (int h = 0; h < HEADS; h++) {
      const float *qh = q + h * HS;
      float *ah = att + h * seq_len;
      int kvo = (h / KVMUL) * HS;
      for (int t = 0; t <= pos; t++) {
        const kv_t *kt = key_cache[l] + t * KVDIM + kvo;
        float s = 0.0f;
        for (int i = 0; i < HS; i++) s += qh[i] * kt[i];
#if KV_INT8
        s *= ks[t];
#endif
        ah[t] = s * inv_sqrt_hs;
      }
      softmax(ah, pos + 1);
      float *xo = xb + h * HS;
      memset(xo, 0, HS * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        const kv_t *vt = val_cache[l] + t * KVDIM + kvo;
#if KV_INT8
        float a = ah[t] * vs[t];
#else
        float a = ah[t];
#endif
        for (int i = 0; i < HS; i++) xo[i] += a * vt[i];
      }
    }

    matmul(xb2, xb, W.wo + l * DIM * DIM, DIM, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb2[i];

    // FFN (SwiGLU)
    rmsnorm(xb, x, W.rms_ffn + l * DIM, DIM);
    matmul(hb, xb, W.w1 + l * DIM * HIDDEN, DIM, HIDDEN);
    matmul(hb2, xb, W.w3 + l * DIM * HIDDEN, DIM, HIDDEN);
    for (int i = 0; i < HIDDEN; i++) {
      float val = hb[i];
      val *= 1.0f / (1.0f + expf(-val));
      hb[i] = val * hb2[i];
    }
    matmul(xb, hb, W.w2 + l * DIM * HIDDEN, HIDDEN, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb[i];
  }

  rmsnorm(x, x, W.rms_final, DIM);
  matmul(logits, x, W.wcls, DIM, VOCAB);
  return logits;
}

// ---------------- tokenizer ----------------
static char *vocab[VOCAB];
static float vocab_scores[VOCAB];
static int max_token_length = 0;
struct TokenIndex { const char *str; int id; };
static TokenIndex *sorted_vocab = nullptr;
static char byte_pieces[512];

static int cmp_tokens(const void *a, const void *b) {
  return strcmp(((const TokenIndex *)a)->str, ((const TokenIndex *)b)->str);
}

static void load_tokenizer() {
  const uint8_t *p = tokenizer_bin;
  memcpy(&max_token_length, p, 4); p += 4;
  for (int i = 0; i < VOCAB; i++) {
    int len;
    memcpy(&vocab_scores[i], p, 4); p += 4;
    memcpy(&len, p, 4); p += 4;
    vocab[i] = (char *)malloc(len + 1);
    memcpy(vocab[i], p, len); p += len;
    vocab[i][len] = '\0';
  }
  for (int i = 0; i < 256; i++) { byte_pieces[i * 2] = (char)i; byte_pieces[i * 2 + 1] = '\0'; }
  sorted_vocab = (TokenIndex *)malloc(sizeof(TokenIndex) * VOCAB);
  for (int i = 0; i < VOCAB; i++) { sorted_vocab[i].str = vocab[i]; sorted_vocab[i].id = i; }
  qsort(sorted_vocab, VOCAB, sizeof(TokenIndex), cmp_tokens);
}

static int str_lookup(const char *s) {
  TokenIndex key = { s, 0 };
  TokenIndex *r = (TokenIndex *)bsearch(&key, sorted_vocab, VOCAB, sizeof(TokenIndex), cmp_tokens);
  return r ? r->id : -1;
}

static const char *decode(int prev, int token) {
  const char *piece = vocab[token];
  if (prev == 1 && piece[0] == ' ') piece++;  // after BOS, drop leading space
  unsigned int b;
  if (sscanf(piece, "<0x%02X>", &b) == 1) piece = &byte_pieces[b * 2];
  return piece;
}

static void print_piece(const char *piece) {
  if (!piece || !piece[0]) return;
  if (piece[1] == '\0') {
    unsigned char c = piece[0];
    if (!(isprint(c) || isspace(c))) return;
  }
  Serial.print(piece);
}

// BPE encode (llama2.c), with BOS prepended. Returns token count.
static int encode(const char *text, int *tokens, int max_tokens) {
  char *buf = (char *)malloc(max_token_length * 2 + 3);
  int n = 0;
  tokens[n++] = 1;  // BOS
  if (text[0] != '\0') { int sp = str_lookup(" "); if (sp >= 0) tokens[n++] = sp; }

  size_t len = 0;
  for (const char *c = text; *c != '\0' && n < max_tokens; c++) {
    if ((*c & 0xC0) != 0x80) len = 0;
    buf[len++] = *c;
    buf[len] = '\0';
    if ((*(c + 1) & 0xC0) == 0x80 && len < 4) continue;
    int id = str_lookup(buf);
    if (id != -1) tokens[n++] = id;
    else for (size_t i = 0; i < len && n < max_tokens; i++) tokens[n++] = (unsigned char)buf[i] + 3;
    len = 0;
  }

  while (true) {
    float best = -1e10f; int best_id = -1, best_idx = -1;
    for (int i = 0; i < n - 1; i++) {
      snprintf(buf, max_token_length * 2 + 3, "%s%s", vocab[tokens[i]], vocab[tokens[i + 1]]);
      int id = str_lookup(buf);
      if (id != -1 && vocab_scores[id] > best) { best = vocab_scores[id]; best_id = id; best_idx = i; }
    }
    if (best_idx == -1) break;
    tokens[best_idx] = best_id;
    for (int i = best_idx + 1; i < n - 1; i++) tokens[i] = tokens[i + 1];
    n--;
  }
  free(buf);
  return n;
}

// ---------------- sampler ----------------
static uint64_t rng_state = 1;
static uint32_t rand_u32() {
  rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
  return (uint32_t)((rng_state * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rand_f32() { return (rand_u32() >> 8) / 16777216.0f; }

struct ProbIndex { float prob; int index; };
static ProbIndex probindex[VOCAB];
static int cmp_prob(const void *a, const void *b) {
  float pa = ((const ProbIndex *)a)->prob, pb = ((const ProbIndex *)b)->prob;
  return pa > pb ? -1 : (pa < pb ? 1 : 0);
}

static int sample(float *lg) {
  if (TEMPERATURE <= 0.0f) {
    int best = 0;
    for (int i = 1; i < VOCAB; i++) if (lg[i] > lg[best]) best = i;
    return best;
  }
  for (int i = 0; i < VOCAB; i++) lg[i] /= TEMPERATURE;
  softmax(lg, VOCAB);
  float coin = rand_f32();
  if (TOPP <= 0.0f || TOPP >= 1.0f) {
    float cdf = 0.0f;
    for (int i = 0; i < VOCAB; i++) { cdf += lg[i]; if (coin < cdf) return i; }
    return VOCAB - 1;
  }
  int n0 = 0;
  const float cutoff = (1.0f - TOPP) / (VOCAB - 1);
  for (int i = 0; i < VOCAB; i++) if (lg[i] >= cutoff) { probindex[n0].index = i; probindex[n0].prob = lg[i]; n0++; }
  qsort(probindex, n0, sizeof(ProbIndex), cmp_prob);
  float cum = 0.0f; int last = n0 - 1;
  for (int i = 0; i < n0; i++) { cum += probindex[i].prob; if (cum > TOPP) { last = i; break; } }
  float r = coin * cum, cdf = 0.0f;
  for (int i = 0; i <= last; i++) { cdf += probindex[i].prob; if (r < cdf) return probindex[i].index; }
  return probindex[last].index;
}

// ---------------- story loop ----------------
static void write_story(const char *prompt) {
  uint32_t seed = FIXED_SEED ? FIXED_SEED : esp_random();
  rng_state = seed ? seed : 1;

  int *ptoks = (int *)malloc(sizeof(int) * (strlen(prompt) + 3));
  int n_prompt = encode(prompt, ptoks, strlen(prompt) + 3);
  if (n_prompt >= seq_len) n_prompt = seq_len - 1;

  Serial.printf("\n[seed %u, temp %.2f, top-p %.2f, %d prompt tokens, context %d]\n\n",
                seed, TEMPERATURE, TOPP, n_prompt, seq_len);

  int token = ptoks[0], pos = 0, generated = 0;
  int64_t t_gen_start = 0, us128 = 0;
  while (pos < seq_len) {
    float *lg = forward(token, pos);
    int next;
    if (pos < n_prompt - 1) {
      next = ptoks[pos + 1];               // still feeding the prompt
    } else {
      if (generated == 0) t_gen_start = esp_timer_get_time();
      next = sample(lg);
      generated++;
      if (generated == 128) us128 = esp_timer_get_time() - t_gen_start;
    }
    pos++;
    if (next == 1) break;                  // BOS = end of story
    print_piece(decode(token, next));
    token = next;
  }
  int64_t us = t_gen_start ? esp_timer_get_time() - t_gen_start : 0;
  free(ptoks);

  if (us128) Serial.printf("\n\n[first 128 tokens: %.1f tok/s]", 128e6f / us128);
  float tps = us > 0 ? generated * 1e6f / us : 0.0f;
  Serial.printf("\n\n[%d tokens in %.2f s = %.1f tok/s, %.1f ms/token @ %d MHz]\n",
                generated, us / 1e6f, tps, tps > 0 ? 1000.0f / tps : 0.0f, getCpuFrequencyMhz());
}

// Perplexity of a fixed text (teacher forcing): exp(mean -log p(next token)).
static void eval_ppl(const char *text) {
  int cap = strlen(text) + 3;
  int *toks = (int *)malloc(sizeof(int) * cap);
  int n = encode(text, toks, cap);
  if (n > seq_len) n = seq_len;
  double nll = 0.0;
  int64_t t0 = esp_timer_get_time();
  for (int pos = 0; pos < n - 1; pos++) {
    float *lg = forward(toks[pos], pos);
    softmax(lg, VOCAB);
    nll -= log((double)lg[toks[pos + 1]] + 1e-30);
  }
  int64_t us = esp_timer_get_time() - t0;
  free(toks);
  int m = n - 1;
  Serial.printf("[ppl] KV %s: %d tokens scored, mean NLL %.5f nats, perplexity %.4f, %.1f tok/s]\n",
                KV_INT8 ? "int8" : "fp32", m, nll / m, exp(nll / m), m * 1e6f / us);
}

static String input_line;

void setup() {
  Serial.setRxBufferSize(2048);
  Serial.begin(115200);
  setCpuFrequencyMhz(CPU_MHZ);
  delay(300);

  map_weights();
  load_tokenizer();

  // Use as much context as RAM allows (up to the model's 512), leaving 40 KB spare.
  size_t free_heap = heap_caps_get_free_size(MALLOC_CAP_8BIT);
  size_t per_pos = KV_POS_BYTES + sizeof(float) * HEADS;
  int n = (int)((free_heap > 32000 ? free_heap - 32000 : 0) / per_pos);
  if (n > MODEL_SEQ_LEN) n = MODEL_SEQ_LEN;
  while (n >= 32 && !alloc_state(n)) { free_state(); n -= 16; }

  Serial.printf("\n=== ESP32 tiny story writer ===\n");
  Serial.printf("model: stories260K, %d params (%.0f KB in flash), %d layers, dim %d, vocab %d\n",
                MODEL_PARAMS, MODEL_PARAMS * 4 / 1024.0f, LAYERS, DIM, VOCAB);
  Serial.printf("KV cache: %s, %u bytes/token; context: %d tokens, free heap now %u bytes, CPU %d MHz\n",
                KV_INT8 ? "int8" : "fp32", (unsigned)per_pos, seq_len,
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT), getCpuFrequencyMhz());
  if (seq_len == 0) { Serial.println("ERROR: not enough RAM for the KV cache"); return; }
  Serial.printf("Type a story opening and press Enter (empty line = \"%s\").\n", DEFAULT_PROMPT);
  Serial.println("Commands: /t <temp> (0 = greedy), /seed <n> (0 = random), /ppl <text> (perplexity)");
  Serial.print("> ");
}

void loop() {
  if (seq_len == 0) { delay(1000); return; }
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      input_line.trim();
      if (input_line.startsWith("/t ")) {
        TEMPERATURE = input_line.substring(3).toFloat();
        Serial.printf("temperature = %.2f", TEMPERATURE);
      } else if (input_line.startsWith("/seed ")) {
        FIXED_SEED = (uint32_t)input_line.substring(6).toInt();
        Serial.printf("seed = %u%s", FIXED_SEED, FIXED_SEED ? "" : " (random)");
      } else if (input_line.startsWith("/ppl ")) {
        eval_ppl(input_line.substring(5).c_str());
      } else {
        write_story(input_line.length() ? input_line.c_str() : DEFAULT_PROMPT);
      }
      input_line = "";
      Serial.print("\n> ");
    } else if (input_line.length() < 2000) {
      input_line += c;
    }
  }
}
