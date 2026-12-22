"""GPU に残す語(出現回数の多い語 + 特別なトークン)を、手元の文章から選んで hot_ids.i32 に書く。

usage: python make_hot_ids.py <tokenizer.json> <out hot_ids.i32> <語数> <文章ファイル>...

自分の会話や回答に近い文章を渡すほどよく当たる。文章の半分で選び、残り半分で当たる割合を表示する。
"""
import sys

import numpy as np
from tokenizers import Tokenizer

tok, out, n, files = Tokenizer.from_file(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
vocab = tok.get_vocab_size(with_added_tokens=True)
special = np.array(sorted(i for i, t in tok.get_added_tokens_decoder().items() if t.special), dtype=np.int64)


def count(paths):
    c = np.zeros(vocab, np.int64)
    for p in paths:
        with open(p, encoding="utf-8", errors="ignore") as f:
            np.add.at(c, tok.encode(f.read(), add_special_tokens=False).ids, 1)
    return c


def pick(c):
    c = c.copy()
    c[special] = np.iinfo(np.int64).max
    return np.sort(np.argsort(-c, kind="stable")[: max(n, len(special))])


a, b = count(files[::2]), count(files[1::2])
if b.sum():
    print(f"残り半分の文章で当たる割合: {b[pick(a)].sum() / b.sum():.1%}")
hot = pick(a + b).astype(np.int32)
hot.tofile(out)
print("語数", len(hot), "うち特別なトークン", len(special))
