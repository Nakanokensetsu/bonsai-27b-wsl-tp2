"""起動直後に「書いている人数 × 読む長さ」の組み合わせをひと通り流し、使っている最中の計算部品の組み立て(数秒の停止)を防ぐ。
使い方: warmup.py [ポート] [周回]。ほかの利用があれば途中でやめる。文章は乱数のトークンなので記憶(KV)の再利用には影響しない。"""
import json, random, sys, threading, time, urllib.request as u
U = f"http://127.0.0.1:{sys.argv[1] if len(sys.argv) > 1 else 8000}"
R = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for _ in range(300):
    try:
        M = json.load(u.urlopen(U + "/v1/models", timeout=3))["data"][0]["id"]; break
    except Exception: time.sleep(1)
else: sys.exit("サーバーが応答しない")
ev, live = [], []


def go(n, out):
    b = {"model": M, "prompt": [random.randrange(2000, 150000) for _ in range(n)], "max_tokens": out, "ignore_eos": True, "stream": True, "temperature": 1.0, "top_p": 0.95, "top_k": 64}
    live.append(1)
    try:
        for l in u.urlopen(u.Request(U + "/v1/completions", json.dumps(b).encode(), {"content-type": "application/json"}), timeout=120):
            if l.startswith(b"data: {"): ev.append(time.time())
    finally: live.pop()


def others():
    t = u.urlopen(U + "/metrics", timeout=5).read().decode().splitlines()
    return sum(float(l.split()[-1]) for l in t if l.startswith(("vllm:num_requests_running{", "vllm:num_requests_waiting{"))) > len(live) + 1


for r in range(R):
    for n in (40, 200, 700, 1300):
        if others(): sys.exit("ほかの利用があるためここまで")
        ev.clear(); t0 = time.time(); T = []
        for i in range(16):  # 1人ずつ増やす = 書いている人が 0〜15 人いる所に1人読む
            x = threading.Thread(target=go, args=(n + i * 7, 60 + 14 * (16 - i))); x.start(); T.append(x); time.sleep(0.12 + n / 9000)
        [x.join() for x in T]
        e = sorted(ev); g = [b - a for a, b in zip(e, e[1:])]
        print(f"{r+1}周 長さ{n}: {time.time()-t0:.1f}秒 1秒以上の停止 {sum(x > 1 for x in g)}回 最長 {max(g):.2f}秒", flush=True)
