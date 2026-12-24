"""Run this engine and llama.cpp's server in turns on the same model file, so that both meet the same warm machine.

python3 bench/compare.py MODEL.gguf /path/to/llama-server [ROUNDS]
"""
import concurrent.futures
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

MODEL, SERVER, ROUNDS = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3
ME, TOKENS = "build/agents-on-metal", 60
CACHE = tempfile.mkdtemp() + "/"
SHARED, QUESTIONS = "examples/shared.txt", "examples/questions.txt"


def tokens(text):
    return [int(x) for x in subprocess.run([ME, MODEL, "tokens"], input=text.encode(), capture_output=True, check=True).stdout.split()]


def ask(prompt, n, slot):
    body = {"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True, "ignore_eos": True, "id_slot": slot}
    req = urllib.request.Request("http://127.0.0.1:8099/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))["timings"]


def slot(i, action):
    req = urllib.request.Request(f"http://127.0.0.1:8099/slots/{i}?action={action}", json.dumps({"filename": "shared"}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=120))


def llama():
    p = subprocess.Popen([SERVER, "-m", MODEL, "--host", "127.0.0.1", "--port", "8099", "-c", "36864", "-np", "8", "-ngl", "99", "-fa", "on", "--kv-unified", "--slot-save-path", CACHE],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen("http://127.0.0.1:8099/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        short = [1000 + (i * 7919) % 50000 for i in range(512)]
        ask(short[:64], 4, 0)
        one = ask(short, 48, 0)
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda i: ask(short + [100 + i], 2, i), range(8)))  # every slot has the text now
            eight = list(pool.map(lambda i: ask(short + [100 + i], 48, i), range(8)))
            head = tokens("<|im_start|>system\n" + open(SHARED).read() + "<|im_end|>\n")
            ends = [tokens(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n") for q in open(QUESTIONS).read().split("\n") if q]
            start = time.time()
            list(pool.map(lambda i: ask(head + ends[i], TOKENS, i), range(8)))
            job = time.time() - start
            for i in range(8):
                slot(i, "erase")
            # the same job when the client does the sharing by hand: read once, save the slot, restore it for everyone
            start = time.time()
            ask(head, 0, 0)
            slot(0, "save")
            for i in range(1, 8):
                slot(i, "restore")
            read_again = sum(t["prompt_n"] for t in pool.map(lambda i: ask(head + ends[i], TOKENS, i), range(8)))
            by_hand = time.time() - start
        return {"prompt": one["prompt_per_second"], "one": one["predicted_per_second"], "eight": sum(t["predicted_per_second"] for t in eight), "job": job, "job_restored": by_hand, "read_again": read_again}
    finally:
        p.terminate()
        p.wait()


def mine():
    out = subprocess.run([ME, MODEL, "bench", "512", "16"], capture_output=True, text=True, check=True).stdout
    err = subprocess.run([ME, MODEL, "agents", SHARED, QUESTIONS, str(TOKENS), "16"], capture_output=True, text=True, check=True).stderr
    return {"prompt": float(re.search(r"tokens: (\d+)", out)[1]), "one": float(re.search(r" 1 agents.*?([\d.]+) together", out)[1]),
            "eight": float(re.search(r" 8 agents.*?([\d.]+) together", out)[1]), "job": float(re.search(r"([\d.]+) s in all", err)[1])}


rows = {"this engine": [], "llama-server": []}
for r in range(ROUNDS):
    for name, run in (("this engine", mine), ("llama-server", llama)) if r % 2 == 0 else (("llama-server", llama), ("this engine", mine)):
        rows[name].append(run())
        print(name, {k: round(v, 1) for k, v in rows[name][-1].items()}, flush=True)
print("\nmedian of", ROUNDS)
for name, runs in rows.items():
    print(name, {k: round(statistics.median(x[k] for x in runs), 1) for k in runs[0]})
