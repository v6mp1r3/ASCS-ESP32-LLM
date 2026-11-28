// Tiny story writer v2 for a classic ESP32 (ESP-WROOM-32, 4 MB flash, no PSRAM).
// Runs a 1.6M-parameter TinyStories model trained for this board (train/ in esp32_story):
// 8 layers, dim 128, 4 heads / 2 KV heads, SwiGLU 352, 1024-token BPE vocabulary.
// Weights are int8 (groups of 32, fp32 scale per group) and stay in flash; activations are
// quantized to int8 before each matmul so the inner loops are integer multiply-adds.
// Serial Monitor: 115200 baud, Newline.
//
// Arduino IDE: Tools -> Board -> ESP32 Dev Module,
//              Tools -> Partition Scheme -> Huge APP (3MB No OTA/1MB SPIFFS)

#pragma GCC optimize("O2")
#include <Arduino.h>
#include <esp_heap_caps.h>
#include <esp_random.h>
#include <math.h>
#include <string.h>
#include "model_data.h"

// ---------------- settings ----------------
static float    TEMPERATURE = 0.8f;
static float    TOPP        = 0.9f;
static uint32_t FIXED_SEED  = 0;      // 0 = random seed per story
#ifndef CPU_MHZ
#define CPU_MHZ 240
#endif
static const char *DEFAULT_PROMPT = "Once upon a time";

// ---------------- model ----------------
#define DIM     MODEL_DIM
#define HIDDEN  MODEL_HIDDEN
#define LAYERS  MODEL_LAYERS
#define HEADS   MODEL_HEADS
#define KVHEADS MODEL_KV_HEADS
#define VOCAB   MODEL_VOCAB
#define GS      MODEL_GS
#define HS      (DIM / HEADS)
#define KVDIM   (DIM * KVHEADS / HEADS)
#define KVMUL   (HEADS / KVHEADS)
#define KV_POS_BYTES (2 * LAYERS * (KVDIM + sizeof(float)))

#define F32(a) ((const float *)(a))

static float x[DIM], xb[DIM], xb2[DIM], q[DIM], hb[HIDDEN], hb2[HIDDEN], logits[VOCAB];
static float kbuf[KVDIM], vbuf[KVDIM];
static int8_t aq[HIDDEN];          // int8 activations (HIDDEN >= DIM)
static float  as[HIDDEN / GS];     // their group scales
static float *att = nullptr;
static int8_t *key_cache[LAYERS], *val_cache[LAYERS];
static float  *key_scale[LAYERS], *val_scale[LAYERS];
static int seq_len = 0;

static bool alloc_state(int n) {
  att = (float *)malloc(sizeof(float) * HEADS * n);
  if (!att) return false;
  for (int l = 0; l < LAYERS; l++) {
    key_cache[l] = (int8_t *)malloc(n * KVDIM);
    val_cache[l] = (int8_t *)malloc(n * KVDIM);
    key_scale[l] = (float *)malloc(sizeof(float) * n);
    val_scale[l] = (float *)malloc(sizeof(float) * n);
    if (!key_cache[l] || !val_cache[l] || !key_scale[l] || !val_scale[l]) return false;
  }
  seq_len = n;
  return true;
}

static void free_state() {
  free(att); att = nullptr;
  for (int l = 0; l < LAYERS; l++) {
    free(key_cache[l]); free(val_cache[l]); free(key_scale[l]); free(val_scale[l]);
    key_cache[l] = val_cache[l] = nullptr; key_scale[l] = val_scale[l] = nullptr;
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

// Quantize n floats into aq/as (groups of GS).
static void quantize_act(const float *in, int n) {
  for (int g = 0; g < n / GS; g++) {
    float amax = 0.0f;
    for (int i = 0; i < GS; i++) { float a = fabsf(in[g * GS + i]); if (a > amax) amax = a; }
    float s = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / s;
    as[g] = s;
    for (int i = 0; i < GS; i++) aq[g * GS + i] = (int8_t)lroundf(in[g * GS + i] * inv);
  }
}

// Rows [r0, r1) of out = W[d x n] * act, W int8 row-major + scales (d x n/GS), act in aq/as.
static void mm_rows(float *out, const int8_t *wq, const float *ws, int n, int r0, int r1) {
  const int ng = n / GS;
  for (int i = r0; i < r1; i++) {
    const int8_t *row = wq + i * n;
    const float *rs = ws + i * ng;
    float v = 0.0f;
    for (int g = 0; g < ng; g++) {
      const int8_t *w = row + g * GS, *a = aq + g * GS;
      int32_t acc = 0;
      for (int j = 0; j < GS; j += 4)
        acc += w[j] * a[j] + w[j + 1] * a[j + 1] + w[j + 2] * a[j + 2] + w[j + 3] * a[j + 3];
      v += (float)acc * rs[g] * as[g];
    }
    out[i] = v;
  }
}

// Dual-core matmul: a worker task on core 0 computes the second half of the rows while the
// main loop (core 1) computes the first half.
#ifndef DUAL_CORE
#define DUAL_CORE 1
#endif
struct MMJob { float *out; const int8_t *wq; const float *ws; int n, r0, r1; };
static volatile MMJob mm_job;
static TaskHandle_t mm_worker = nullptr, mm_main = nullptr;

static void mm_worker_task(void *) {
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    mm_rows(mm_job.out, mm_job.wq, mm_job.ws, mm_job.n, mm_job.r0, mm_job.r1);
    xTaskNotifyGive(mm_main);
  }
}

static void start_worker() {
#if DUAL_CORE
  mm_main = xTaskGetCurrentTaskHandle();
  xTaskCreatePinnedToCore(mm_worker_task, "mm", 3072, nullptr, uxTaskPriorityGet(nullptr), &mm_worker, 0);
#endif
}

static void matmul_q8(float *out, const int8_t *wq, const float *ws, int n, int d) {
  if (!mm_worker || d < 32) { mm_rows(out, wq, ws, n, 0, d); return; }
  int half = d / 2;
  mm_job.out = out; mm_job.wq = wq; mm_job.ws = ws; mm_job.n = n; mm_job.r0 = half; mm_job.r1 = d;
  xTaskNotifyGive(mm_worker);
  mm_rows(out, wq, ws, n, 0, half);
  ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
}

static float quantize_kv(int8_t *dst, const float *src) {
  float amax = 0.0f;
  for (int i = 0; i < KVDIM; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
  float scale = amax > 0.0f ? amax / 127.0f : 1.0f, inv = 1.0f / scale;
  for (int i = 0; i < KVDIM; i++) dst[i] = (int8_t)lroundf(src[i] * inv);
  return scale;
}

static float *forward(int token, int pos) {
  const float *es = F32(w_emb_s) + token * (DIM / GS);
  for (int j = 0; j < DIM; j++) x[j] = w_emb_q[token * DIM + j] * es[j / GS];

  for (int l = 0; l < LAYERS; l++) {
    rmsnorm(xb, x, F32(w_rms_att) + l * DIM, DIM);
    quantize_act(xb, DIM);
    matmul_q8(q, w_wq_q + l * DIM * DIM, F32(w_wq_s) + l * DIM * DIM / GS, DIM, DIM);
    matmul_q8(kbuf, w_wk_q + l * KVDIM * DIM, F32(w_wk_s) + l * KVDIM * DIM / GS, DIM, KVDIM);
    matmul_q8(vbuf, w_wv_q + l * KVDIM * DIM, F32(w_wv_s) + l * KVDIM * DIM / GS, DIM, KVDIM);

    for (int i = 0; i < DIM; i += 2) {  // RoPE (interleaved pairs)
      int hd = i % HS;
      float freq = 1.0f / powf(10000.0f, hd / (float)HS);
      float val = pos * freq, fcr = cosf(val), fci = sinf(val);
      float q0 = q[i], q1 = q[i + 1];
      q[i] = q0 * fcr - q1 * fci; q[i + 1] = q0 * fci + q1 * fcr;
      if (i < KVDIM) {
        float k0 = kbuf[i], k1 = kbuf[i + 1];
        kbuf[i] = k0 * fcr - k1 * fci; kbuf[i + 1] = k0 * fci + k1 * fcr;
      }
    }
    key_scale[l][pos] = quantize_kv(key_cache[l] + pos * KVDIM, kbuf);
    val_scale[l][pos] = quantize_kv(val_cache[l] + pos * KVDIM, vbuf);
    const float *ks = key_scale[l], *vs = val_scale[l];

    const float inv_sqrt_hs = 1.0f / sqrtf((float)HS);
    for (int h = 0; h < HEADS; h++) {
      const float *qh = q + h * HS;
      float *ah = att + h * seq_len;
      int kvo = (h / KVMUL) * HS;
      for (int t = 0; t <= pos; t++) {
        const int8_t *kt = key_cache[l] + t * KVDIM + kvo;
        float s = 0.0f;
        for (int i = 0; i < HS; i++) s += qh[i] * kt[i];
        ah[t] = s * ks[t] * inv_sqrt_hs;
      }
      softmax(ah, pos + 1);
      float *xo = xb + h * HS;
      memset(xo, 0, HS * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        const int8_t *vt = val_cache[l] + t * KVDIM + kvo;
        float a = ah[t] * vs[t];
        for (int i = 0; i < HS; i++) xo[i] += a * vt[i];
      }
    }

    quantize_act(xb, DIM);
    matmul_q8(xb2, w_wo_q + l * DIM * DIM, F32(w_wo_s) + l * DIM * DIM / GS, DIM, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb2[i];

    rmsnorm(xb, x, F32(w_rms_ffn) + l * DIM, DIM);
    quantize_act(xb, DIM);
    matmul_q8(hb, w_w1_q + l * HIDDEN * DIM, F32(w_w1_s) + l * HIDDEN * DIM / GS, DIM, HIDDEN);
    matmul_q8(hb2, w_w3_q + l * HIDDEN * DIM, F32(w_w3_s) + l * HIDDEN * DIM / GS, DIM, HIDDEN);
    for (int i = 0; i < HIDDEN; i++) {
      float v = hb[i];
      hb[i] = v / (1.0f + expf(-v)) * hb2[i];
    }
    quantize_act(hb, HIDDEN);
    matmul_q8(xb, w_w2_q + l * DIM * HIDDEN, F32(w_w2_s) + l * DIM * HIDDEN / GS, HIDDEN, DIM);
    for (int i = 0; i < DIM; i++) x[i] += xb[i];
  }

  rmsnorm(x, x, F32(w_rms_final), DIM);
  quantize_act(x, DIM);
  matmul_q8(logits, w_emb_q, F32(w_emb_s), DIM, VOCAB);  // tied classifier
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

  int cap = strlen(prompt) + 3;
  int *ptoks = (int *)malloc(sizeof(int) * cap);
  int n_prompt = encode(prompt, ptoks, cap);
  if (n_prompt >= seq_len) n_prompt = seq_len - 1;

  Serial.printf("\n[seed %u, temp %.2f, top-p %.2f, %d prompt tokens, context %d]\n\n",
                seed, TEMPERATURE, TOPP, n_prompt, seq_len);

  int token = ptoks[0], pos = 0, generated = 0;
  int64_t t_gen_start = 0, us128 = 0;
  while (pos < seq_len) {
    float *lg = forward(token, pos);
    int next;
    if (pos < n_prompt - 1) {
      next = ptoks[pos + 1];
    } else {
      if (generated == 0) t_gen_start = esp_timer_get_time();
      next = sample(lg);
      generated++;
      if (generated == 128) us128 = esp_timer_get_time() - t_gen_start;
    }
    pos++;
    if (next == 1 || next == 2) break;     // BOS / EOS = end of story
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
  Serial.printf("[ppl] v2 int8: %d tokens scored, mean NLL %.5f nats, perplexity %.4f, %.1f tok/s]\n",
                m, nll / m, exp(nll / m), m * 1e6f / us);
}

static String input_line;

void setup() {
  Serial.setRxBufferSize(2048);
  Serial.begin(115200);
  setCpuFrequencyMhz(CPU_MHZ);
  delay(300);
  start_worker();
  load_tokenizer();

  size_t free_heap = heap_caps_get_free_size(MALLOC_CAP_8BIT);
  size_t per_pos = KV_POS_BYTES + sizeof(float) * HEADS;
  int n = (int)((free_heap > 32000 ? free_heap - 32000 : 0) / per_pos);
  if (n > MODEL_SEQ_LEN) n = MODEL_SEQ_LEN;
  while (n >= 32 && !alloc_state(n)) { free_state(); n -= 8; }

  Serial.printf("\n=== ESP32 tiny story writer v2 ===\n");
  Serial.printf("model: %d params int8 (%d layers, dim %d, vocab %d), val ppl %.3f (fp32 %.3f)\n",
                MODEL_PARAMS, LAYERS, DIM, VOCAB, MODEL_VAL_PPL_INT8, MODEL_VAL_PPL_FP32);
  Serial.printf("KV cache: int8, %u bytes/token; context: %d tokens, free heap now %u bytes, CPU %d MHz, %s\n",
                (unsigned)per_pos, seq_len, (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT), getCpuFrequencyMhz(),
                mm_worker ? "2 cores" : "1 core");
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
