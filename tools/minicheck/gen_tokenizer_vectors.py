#!/usr/bin/env python3
"""Generate the MiniCheck tokenizer parity vectors (pkg/wasm/tokenizer/testdata/minicheck/vectors.json).

The Go Unigram tokenizer must produce byte-identical ids to the HuggingFace `tokenizers` encoding of
the pinned foundation's tokenizer.json. The inputs are (a) fixed probes of every normalization and
pre-tokenization path (whitespace kinds, NFKC-folded characters, combining marks, emoji ZWJ sequences,
special tokens inside text, literal byte pieces, long words, truncation past 512) and (b) seeded random
strings drawn from mixed Unicode blocks, so coverage is not limited to what someone thought to write.

    python tools/minicheck/gen_tokenizer_vectors.py --tokenizer pkg/wasm/tokenizer/testdata/minicheck/tokenizer.json \
        --out pkg/wasm/tokenizer/testdata/minicheck/vectors.json
"""
import argparse, hashlib, json, random

import tokenizers

PROBES = [
    "", " ", "   ", "\t\n", "Hello world", "  leading and trailing  ", "multiple    spaces   here",
    "tabs\tand\nnewlines\r\nmixed", "The quick brown fox jumps over the lazy dog.",
    "### Task:\nSummarize the report.\n\n### Answer:\nThe report finds revenue grew 12% in Q3.",
    "Numbers: 3.14159, 1,000,000 and -42; dates 2026-11-26 12:30:00Z.",
    "café naïve façade coöperate résumé", "cafe\u0301 e\u0301 a\u0308\u0308",
    "ﬁne ﬂow ＡＢＣ１２３ ｶﾀｶﾅ ①②③ ㎞ ™ ½", "日本語のテキストと中文混合", "한국어 텍스트", "Привет, мир! Ελληνικά",
    "مرحبا بالعالم", "שלום עולם", "हिन्दी पाठ", "ภาษาไทย", "emoji 👍🏽 👨‍👩‍👧‍👦 🇵🇰 ❤️",
    "zero\u200bwidth\u200cjoiner\u200d\ufeffbom", "nbsp\u00a0here\u2003em\u3000ideographic",
    "[CLS] inside [SEP] text [MASK] and [UNK] [PAD]", "[CLS][SEP][CLS]", "a[SEP]b",
    "<0x00> <0x41> <s> </s> <unk>", "▁already▁metaspace ▁▁double", "\u2581", "control\x00\x01\x1f\x7fchars",
    "supercalifragilisticexpialidocious" * 3, "x" * 300, "https://example.com/path?q=1&r=two#frag",
    "email: someone@example.org, code: `print('hi')` {json: [1, 2]}", "Ünïcödé ÀÉÎÕÜ ß ẞ İı",
    "\u00ad soft\u00adhyphen", "line\u2028sep\u2029para", "a\u0300\u0301\u0302\u0303\u0304\u0305b",
]


def random_texts(n, seed=20261126):
    rnd = random.Random(seed)
    blocks = [(0x20, 0x7E), (0xA0, 0x17F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF),
              (0x900, 0x97F), (0xE00, 0xE7F), (0x1100, 0x11FF), (0x2000, 0x206F), (0x2100, 0x22FF),
              (0x3000, 0x30FF), (0x4E00, 0x4FFF), (0xAC00, 0xAD00), (0xFB00, 0xFB4F), (0xFF00, 0xFFEF),
              (0x1F300, 0x1F6FF), (0x1F900, 0x1F9FF)]
    words = ["the", "model", "score", " ", "  ", "\n", "[SEP]", "evaluation", "answer", ",", ".", "?"]
    out = []
    for _ in range(n):
        parts = []
        for _ in range(rnd.randint(1, 40)):
            if rnd.random() < 0.35:
                parts.append(rnd.choice(words))
            else:
                lo, hi = rnd.choice(blocks)
                parts.append("".join(chr(rnd.randint(lo, hi)) for _ in range(rnd.randint(1, 8))))
        out.append("".join(parts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--random", type=int, default=3000)
    a = ap.parse_args()
    raw = open(a.tokenizer, "rb").read()
    tok = tokenizers.Tokenizer.from_str(raw.decode("utf-8"))
    tok.enable_truncation(512)
    long_text = " ".join(PROBES[3:20]) * 12  # > 512 tokens: the truncation path
    texts = PROBES + [long_text] + random_texts(a.random)
    vecs = [{"text": t, "ids": tok.encode(t, add_special_tokens=True).ids} for t in texts]
    json.dump({"tokenizer_sha256": hashlib.sha256(raw).hexdigest(), "tokenizers_version": tokenizers.__version__,
               "max_len": 512, "vocab_size": tok.get_vocab_size(with_added_tokens=True), "vectors": vecs},
              open(a.out, "w"), ensure_ascii=False)
    print(f"{len(vecs)} vectors, tokenizers {tokenizers.__version__}")


if __name__ == "__main__":
    main()
