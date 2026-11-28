"""Train a SentencePiece BPE tokenizer on TinyStories and pretokenize train/valid.

Usage: python prep.py <data_dir> <vocab_size>
Writes <data_dir>/tok<V>.model, tok<V>.bin (llama2.c format), train<V>.bin, valid<V>.bin (uint16).
"""
import os
import struct
import sys
import time

import numpy as np
import sentencepiece as spm


def stories(path):
    text = open(path, encoding="utf-8", errors="ignore").read()
    out = [s.strip() for s in text.split("<|endoftext|>")]
    return [s for s in out if len(s) > 20]


def export_llama2c(model_path, out_path):
    sp = spm.SentencePieceProcessor(model_file=model_path)
    toks, scores = [], []
    for i in range(sp.vocab_size()):
        t = sp.id_to_piece(i)
        if i == sp.bos_id():
            t = "\n<s>\n"
        elif i == sp.eos_id():
            t = "\n</s>\n"
        t = t.replace("▁", " ")
        toks.append(t.encode("utf-8"))
        scores.append(sp.get_score(i))
    with open(out_path, "wb") as f:
        f.write(struct.pack("I", max(len(t) for t in toks)))
        for b, s in zip(toks, scores):
            f.write(struct.pack("fI", s, len(b)))
            f.write(b)


def main():
    d, V = sys.argv[1], int(sys.argv[2])
    prefix = os.path.join(d, "tok%d" % V)
    train = stories(os.path.join(d, "train_part.txt"))
    train = train[:-1]  # last story may be cut by the partial download
    valid = stories(os.path.join(d, "valid.txt"))
    print("stories: train %d, valid %d" % (len(train), len(valid)))

    sample = os.path.join(d, "spm_sample.txt")
    with open(sample, "w", encoding="utf-8") as f:
        for s in train[:60000]:
            f.write(s + "\n")
    t0 = time.time()
    if not os.path.exists(prefix + ".model"):
      spm.SentencePieceTrainer.train(
        input=sample, model_prefix=prefix, model_type="bpe", vocab_size=V,
        self_test_sample_size=0, input_format="text", character_coverage=1.0,
        num_threads=os.cpu_count(), split_digits=True, allow_whitespace_only_pieces=True,
        byte_fallback=True, unk_surface=r" \342\201\207 ", normalization_rule_name="identity")
      print("tokenizer trained in %.0fs" % (time.time() - t0))
    export_llama2c(prefix + ".model", prefix + ".bin")

    sp = spm.SentencePieceProcessor(model_file=prefix + ".model")
    for name, data in (("valid", valid), ("train", train)):
        t0 = time.time()
        n_tok = 0
        with open(os.path.join(d, "%s%d.bin" % (name, V)), "wb") as fo:
            for c0 in range(0, len(data), 100000):  # chunked to keep RAM low
                ids = sp.encode(data[c0:c0 + 100000], num_threads=os.cpu_count())
                flat = np.fromiter((t for seq in ids for t in [1] + seq), dtype=np.uint16)
                flat.tofile(fo)
                n_tok += len(flat)
        chars = sum(len(s) for s in data)
        print("%s: %d tokens (%.2f chars/token) in %.0fs" % (name, n_tok, chars / n_tok, time.time() - t0))


if __name__ == "__main__":
    main()
