"""Megazeka-Decision Flash v1 — Canlı yerel GGUF doğrulama (kor_test 100 + simetri_test 36).

Yerel `llama-server.exe` üzerinden F16, Q8_0 ve Q4_K_M GGUF dosyalarını tek tek ayağa kaldırır,
`training/format_decider.py` ile birebir aynı System One promptlarını göndererek A..J şık
log-olasılıklarını okur, PyTorch bf16 (`reports/flash_v1.json`) ile karşılaştırır ve
SHA-256 özetleriyle birlikte `reports/gguf_verify.json` dosyasına yazar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.format_decider import ISOLATED_TEMPLATE, LETTERS, render_state, strip_level_number


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(base_url: str, proc: subprocess.Popen[Any], log_path: Path, timeout: float = 90.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(f"llama-server erken kapandı (rc={proc.returncode}):\n{out[-1200:]}")
        try:
            r = http_json(f"{base_url}/health", timeout=2.0)
            if r.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.3)
    out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    raise TimeoutError(f"llama-server {timeout}s içinde hazır olmadı:\n{out[-1200:]}")


def prompt_for_single(state_str: str, q_text: str, opts: list[str]) -> str:
    lines = [f"Context:\n{state_str}\n\nQuestion: {q_text}\nOptions:"]
    for j, opt in enumerate(opts):
        lines.append(f"\n({LETTERS[j]}) {opt}")
    lines.append("\nAnswer: (")
    return "".join(lines)


def get_letter_logprobs(base_url: str, prompt_text: str, k: int, letter_tok_ids: list[int]) -> list[float]:
    tok_resp = http_json(f"{base_url}/tokenize", {"content": prompt_text, "add_special": False})
    ids = tok_resp["tokens"]
    comp = http_json(
        f"{base_url}/completion",
        {
            "prompt": ids,
            "n_predict": 1,
            "temperature": 0.0,
            "n_probs": 128,
            "cache_prompt": True,
        },
    )
    probs_list = comp.get("completion_probabilities") or []
    if not probs_list:
        raise RuntimeError(f"completion_probabilities boş döndü: {list(comp.keys())}")
    entry = probs_list[0]
    top = entry.get("top_logprobs") or entry.get("probs") or []
    by_id: dict[int, float] = {}
    by_tok: dict[str, float] = {}
    for item in top:
        tid = item.get("id")
        tok_str = item.get("token", item.get("tok_str", ""))
        if "logprob" in item:
            lp = float(item["logprob"])
        elif "prob" in item:
            lp = math.log(max(float(item["prob"]), 1e-30))
        else:
            continue
        if tid is not None:
            by_id[int(tid)] = lp
        if tok_str:
            by_tok[tok_str] = lp

    # Eğer bir harf top-128'de yoksa logit_bias yerine çok düşük taban (-30) koy
    floor_lp = (min(by_id.values()) - 5.0) if by_id else -30.0
    out: list[float] = []
    for j in range(k):
        tid = letter_tok_ids[j]
        ch = LETTERS[j]
        if tid in by_id:
            out.append(by_id[tid])
        elif ch in by_tok:
            out.append(by_tok[ch])
        else:
            out.append(floor_lp)
    return out


def softmax_t(logits: list[float], temp: float = 1.0) -> list[float]:
    scaled = [x / temp for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps) or 1e-12
    return [e / s for e in exps]


def compute_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"count": 0}
    acc = sum(1 for it in items if it["pred"] == it["gold"]) / n
    soft_nll = 0.0
    hard_nll = 0.0
    brier = 0.0
    tvd = 0.0
    confs = []
    corrs = []
    for it in items:
        p = it["probs"]
        t = it["target"]
        g = it["gold"]
        soft_nll += -sum(ti * math.log(max(pi, 1e-12)) for ti, pi in zip(t, p))
        hard_nll += -math.log(max(p[g], 1e-12))
        brier += sum((pi - ti) ** 2 for pi, ti in zip(p, t))
        tvd += 0.5 * sum(abs(pi - ti) for pi, ti in zip(p, t))
        confs.append(max(p))
        corrs.append(1.0 if it["pred"] == g else 0.0)

    # 10-bin ECE
    ece = 0.0
    for b in range(10):
        lo = b / 10.0
        hi = (b + 1) / 10.0
        idxs = [i for i, c in enumerate(confs) if (lo <= c <= hi if b == 9 else lo <= c < hi)]
        if idxs:
            avg_c = sum(confs[i] for i in idxs) / len(idxs)
            avg_a = sum(corrs[i] for i in idxs) / len(idxs)
            ece += (len(idxs) / n) * abs(avg_a - avg_c)

    return {
        "count": n,
        "accuracy": round(acc, 6),
        "soft_nll": round(soft_nll / n, 6),
        "hard_nll": round(hard_nll / n, 6),
        "brier": round(brier / n, 6),
        "ece": round(ece, 6),
        "tvd": round(tvd / n, 6),
    }


def eval_split(base_url: str, rows: list[dict[str, Any]], letter_tok_ids: list[int]) -> tuple[dict[str, Any], dict[str, list[float]]]:
    items: list[dict[str, Any]] = []
    by_type_items: dict[str, list[dict[str, Any]]] = {"choice": [], "noul": [], "score": []}
    probs_by_id: dict[str, list[float]] = {}

    for rec in rows:
        qtype = rec["question_type"]
        state_str = render_state(rec["state"], rec.get("state_format", "text"))
        target = [float(x) for x in rec["decider_probs"]]
        gold = max(range(len(target)), key=target.__getitem__)

        if qtype == "score":
            legend = rec.get("score_legend")
            if not legend:
                crit = rec.get("criteria")
                legend = list(crit) if isinstance(crit, list) else [strip_level_number(o) for o in rec["decider_options"]]
            fit = []
            for lvl in legend:
                q_text = ISOLATED_TEMPLATE.format(q=rec["instructions"], level=strip_level_number(str(lvl)))
                pr = prompt_for_single(state_str, q_text, ["no", "yes"])
                lps = get_letter_logprobs(base_url, pr, 2, letter_tok_ids)
                p2 = softmax_t(lps, 1.0)
                fit.append(p2[1])
            s = sum(fit) or 1e-12
            probs = [x / s for x in fit]
        else:
            opts = list(rec["decider_options"])
            pr = prompt_for_single(state_str, rec["instructions"], opts)
            lps = get_letter_logprobs(base_url, pr, len(opts), letter_tok_ids)
            probs = softmax_t(lps, 1.0)

        pred = max(range(len(probs)), key=probs.__getitem__)
        item = {"id": rec["id"], "qtype": qtype, "probs": probs, "target": target, "gold": gold, "pred": pred}
        items.append(item)
        by_type_items[qtype].append(item)
        probs_by_id[str(rec["id"])] = probs

    summary = {
        "overall": compute_metrics(items),
        "by_type": {k: compute_metrics(v) for k, v in by_type_items.items() if v},
    }
    return summary, probs_by_id


def eval_gguf(server_exe: Path, gguf_path: Path, kor_rows: list[dict[str, Any]], sim_rows: list[dict[str, Any]], port: int) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(server_exe),
        "-m", str(gguf_path),
        "-ngl", "99",
        "-c", "4096",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
    ]
    log_path = gguf_path.parent / f"llama_server_{gguf_path.stem}.log"
    t_start = time.time()
    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        wait_server(base_url, proc, log_path, timeout=90.0)
        load_sec = time.time() - t_start

        # A..J token ID'lerini sunucunun kendi tokenizer'ından doğrula
        letter_tok_ids = []
        for ch in LETTERS:
            t = http_json(f"{base_url}/tokenize", {"content": ch, "add_special": False})["tokens"]
            if len(t) != 1:
                raise RuntimeError(f"Harf {ch} tek token değil: {t}")
            letter_tok_ids.append(int(t[0]))

        t_eval = time.time()
        kor_res, kor_probs = eval_split(base_url, kor_rows, letter_tok_ids)
        sim_res, sim_probs = eval_split(base_url, sim_rows, letter_tok_ids)
        eval_sec = time.time() - t_eval

        # Simetri tutarlılığı (kor choice vs simetri _rev)
        matches = 0
        l1s = []
        for rec in sim_rows:
            sid = str(rec["id"])
            orig_id = sid[:-4] if sid.endswith("_rev") else sid
            if orig_id in kor_probs and sid in sim_probs:
                p_orig = kor_probs[orig_id]
                p_rev_aligned = list(reversed(sim_probs[sid]))
                if max(range(len(p_orig)), key=p_orig.__getitem__) == max(range(len(p_rev_aligned)), key=p_rev_aligned.__getitem__):
                    matches += 1
                l1s.append(sum(abs(a - b) for a, b in zip(p_orig, p_rev_aligned)))
        n_pairs = len(l1s)
        sym = {
            "matched_pairs": n_pairs,
            "symmetry_choice_match": round(matches / n_pairs, 6) if n_pairs else 0.0,
            "symmetry_mean_l1": round(sum(l1s) / n_pairs, 6) if n_pairs else 0.0,
            "symmetry_max_l1": round(max(l1s), 6) if n_pairs else 0.0,
        }

        return {
            "file": gguf_path.name,
            "size_bytes": gguf_path.stat().st_size,
            "load_sec": round(load_sec, 2),
            "eval_sec": round(eval_sec, 2),
            "kor_test": kor_res,
            "simetri_test": sim_res,
            "symmetry": sym,
            "sample_probs": {k: [round(x, 4) for x in kor_probs[k]] for k in list(kor_probs.keys())[:5]},
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log_fh.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Canlı yerel GGUF doğrulama (kor_test + simetri_test)")
    ap.add_argument("--server", required=True, help="llama-server.exe yolu")
    ap.add_argument("--gguf-dir", required=True, help="GGUF klasörü")
    ap.add_argument("--out", default=str(ROOT / "reports/gguf_verify.json"))
    ap.add_argument("--port", type=int, default=18491)
    ap.add_argument("--only", default="", help="Virgülle ayrılmış alt küme (ör. Q4_K_M,Q8_0,F16)")
    args = ap.parse_args()

    server_exe = Path(args.server)
    gguf_dir = Path(args.gguf_dir)
    kor_rows = load_jsonl(ROOT / "eval/kor_test.jsonl")
    sim_rows = load_jsonl(ROOT / "eval/simetri_test.jsonl")
    fl = json.loads((ROOT / "reports/flash_v1.json").read_text(encoding="utf-8"))
    pt_ref = {
        "kor_overall": fl["raw"]["kor"]["overall"],
        "simetri_overall": fl["raw"]["simetri"]["overall"],
        "symmetry": fl["raw"]["symmetry"],
    }

    quants = [q.strip() for q in args.only.split(",") if q.strip()] or ["Q4_K_M", "Q8_0", "F16"]
    results: dict[str, Any] = {
        "server": str(server_exe),
        "pytorch_bf16_raw_reference": pt_ref,
        "quants": {},
    }

    for q in quants:
        gp = gguf_dir / f"megazeka-decision-flash-v1-{q}.gguf"
        if not gp.exists():
            raise FileNotFoundError(gp)
        print(f"[dogrula] {q} ({gp.name}) test ediliyor...", flush=True)
        res = eval_gguf(server_exe, gp, kor_rows, sim_rows, args.port)
        print(f"[dogrula] {q} SHA-256 hesaplanıyor...", flush=True)
        res["sha256"] = sha256_file(gp)
        results["quants"][q] = res
        ko = res["kor_test"]["overall"]
        so = res["simetri_test"]["overall"]
        sy = res["symmetry"]
        print(
            f"  -> {q}: kor_acc={ko['accuracy']:.4f} (brier={ko['brier']:.4f}, ece={ko['ece']:.4f}) | "
            f"sim_acc={so['accuracy']:.4f} | sym_match={sy['symmetry_choice_match']:.4f} "
            f"(max_l1={sy['symmetry_max_l1']:.4f}) | eval={res['eval_sec']}s | sha256={res['sha256'][:12]}...",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tamam] Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()
