"""Count llama2.c BPE tokens (incl. BOS) for a text, same algorithm as the sketch.
Usage: python -I count_tokens.py <tok512.bin> "<text>" ["<text>" ...]"""
import struct
import sys


def load(path):
    b = open(path, "rb").read()
    (max_len,) = struct.unpack_from("<i", b, 0)
    off, vocab, scores = 4, [], []
    while off < len(b):
        score, n = struct.unpack_from("<fi", b, off)
        off += 8
        vocab.append(b[off:off + n])
        scores.append(score)
        off += n
    return vocab, scores


def encode(text, vocab, scores):
    idx = {v: i for i, v in enumerate(vocab)}
    toks = [1]
    if text:
        toks.append(idx[b" "])
    for ch in text:
        bs = ch.encode("utf-8")
        toks += [idx[bs]] if bs in idx else [c + 3 for c in bs]
    while True:
        best, bi, bid = -1e10, -1, -1
        for i in range(len(toks) - 1):
            m = vocab[toks[i]] + vocab[toks[i + 1]]
            if m in idx and scores[idx[m]] > best:
                best, bi, bid = scores[idx[m]], i, idx[m]
        if bi < 0:
            return toks
        toks[bi:bi + 2] = [bid]


if __name__ == "__main__":
    v, s = load(sys.argv[1])
    for t in sys.argv[2:]:
        print(len(t), "chars ->", len(encode(t, v, s)), "tokens")
