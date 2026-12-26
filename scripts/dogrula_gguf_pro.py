#!/usr/bin/env python3
"""Megazeka-Decision Pro v1 — Canlı yerel RTX 4060 GGUF doğrulama (native POST /v1/systemone).

Yerel `llama-server.exe` üzerinde `Q4_K_M` ve `Q8_0` GGUF dosyalarını tek tek başlatır:
1) `GET /models` üzerinden yerel `decisions` modalitesi tanımını doğrular.
2) `eval/kor_test.jsonl` (100) + `eval/simetri_test.jsonl` (36) tamamını doğrudan
   native `POST /v1/systemone` uç noktasıyla (tek ileri geçiş, non-causal attention) değerlendirir.
3) PyTorch `bf16` referansı (`reports/pro_v1.json`) ile kıyaslar, hata kayıtlarını ve SHA-256
   özetlerini `reports/gguf_verify_pro.json` dosyasına yazar.
4) Opsiyonel olarak `--mmproj` ile çok-kipli projektör yükleme duman testi yapar.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.format_tdecision import extract_tdecision_options, parse_state_value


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
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(base_url: str, proc: subprocess.Popen[Any], log_path: Path, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
            raise RuntimeError(f"llama-server erken kapandı (rc={proc.returncode}):\n{out[-1600:]}")
        try:
            r = http_json(f"{base_url}/health", timeout=2.0)
            if r.get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(0.3)
    out = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    raise TimeoutError(f"llama-server {timeout}s içinde hazır olmadı:\n{out[-1600:]}")


def build_systemone_question(rec: dict[str, Any]) -> tuple[dict[str, Any], list[str] | None]:
    """JSONL kaydını `/v1/systemone` soru nesnesine çevirir ve choice için anahtar sırasını döndürür."""
    qtype = rec["question_type"]
    opts, probs, _ = extract_tdecision_options(rec)

    if qtype == "noul":
        crit = rec.get("criteria")
        q: dict[str, Any] = {"type": "noul", "instructions": rec["instructions"]}
        if isinstance(crit, dict):
            q["criteria"] = {
                "false": crit.get("false"),
                "true": crit.get("true"),
            }
        return q, None

    if qtype == "choice":
        crit = rec.get("criteria")
        if isinstance(crit, dict) and len(crit) == len(probs):
            keys = list(crit.keys())
            q_crit = {k: crit[k] for k in keys}
        else:
            keys = [f"opt_{i}" for i in range(len(opts))]
            q_crit = {k: v for k, v in zip(keys, opts)}
        return {"type": "choice", "instructions": rec["instructions"], "criteria": q_crit}, keys

    if qtype == "score":
        return {"type": "score", "instructions": rec["instructions"], "criteria": list(opts)}, None

    raise ValueError(f"Bilinmeyen question_type: {qtype}")


def query_systemone(base_url: str, rec: dict[str, Any]) -> list[float]:
    state_val = parse_state_value(rec["state"], rec.get("state_format", "text"))
    q_obj, choice_keys = build_systemone_question(rec)
    payload = {
        "state": state_val,
        "questions": {"q": q_obj},
    }
    resp = http_json(f"{base_url}/v1/systemone", payload, timeout=60.0)
    ans = resp["answers"]["q"]
    qtype = rec["question_type"]

    if qtype == "noul":
        p_true = float(ans["noul"])
        p_true = min(1.0, max(0.0, p_true))
        return [1.0 - p_true, p_true]

    if qtype == "choice":
        pmap = ans["probabilities"]
        assert choice_keys is not None
        probs = [float(pmap[k]) for k in choice_keys]
        s = sum(probs) or 1e-12
        return [p / s for p in probs]

    if qtype == "score":
        raw_p = ans["probabilities"]
        if isinstance(raw_p, list):
            probs = [float(x) for x in raw_p]
        elif isinstance(raw_p, dict):
            keys = sorted(raw_p.keys(), key=lambda x: int(x))
            probs = [float(raw_p[k]) for k in keys]
        else:
            raise ValueError(f"Beklenmeyen score probabilities tipi: {type(raw_p)}")
        s = sum(probs) or 1e-12
        return [p / s for p in probs]

    raise ValueError(qtype)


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


def eval_split(base_url: str, rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, list[float]], list[dict[str, Any]]]:
    items: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[str, Any]]] = {"choice": [], "noul": [], "score": []}
    probs_by_id: dict[str, list[float]] = {}
    errors: list[dict[str, Any]] = []

    for rec in rows:
        qtype = rec["question_type"]
        target = [float(x) for x in rec["decider_probs"]]
        gold = max(range(len(target)), key=target.__getitem__)
        probs = query_systemone(base_url, rec)
        pred = max(range(len(probs)), key=probs.__getitem__)
        item = {
            "id": str(rec["id"]),
            "qtype": qtype,
            "skill": str(rec.get("skill", "general")),
            "probs": probs,
            "target": target,
            "gold": gold,
            "pred": pred,
        }
        items.append(item)
        by_type[qtype].append(item)
        probs_by_id[str(rec["id"])] = probs
        if pred != gold:
            errors.append(
                {
                    "id": str(rec["id"]),
                    "qtype": qtype,
                    "skill": str(rec.get("skill", "general")),
                    "gold": gold,
                    "pred": pred,
                    "target": [round(x, 4) for x in target],
                    "probs": [round(x, 4) for x in probs],
                }
            )

    summary = {
        "overall": compute_metrics(items),
        "by_type": {k: compute_metrics(v) for k, v in by_type.items() if v},
    }
    return summary, probs_by_id, errors


def eval_gguf(
    server_exe: Path,
    gguf_path: Path,
    kor_rows: list[dict[str, Any]],
    sim_rows: list[dict[str, Any]],
    port: int,
    mmproj_path: Path | None = None,
) -> dict[str, Any]:
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        str(server_exe),
        "-m", str(gguf_path),
        "-ngl", "99",
        "-c", "4096",
        "-b", "4096",
        "-ub", "4096",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-warmup",
    ]
    if mmproj_path is not None and mmproj_path.exists():
        cmd.extend(["-mm", str(mmproj_path)])

    log_path = gguf_path.parent / f"llama_server_{gguf_path.stem}.log"
    t_start = time.time()
    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
    try:
        wait_server(base_url, proc, log_path, timeout=120.0)
        load_sec = time.time() - t_start

        models_info = http_json(f"{base_url}/models", timeout=10.0)
        arch_info = (models_info.get("data") or [{}])[0].get("architecture", {})

        vram_used_mib = None
        try:
            nv = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip().splitlines()[0]
            vram_used_mib = int(nv.strip())
        except Exception:
            pass

        t_eval = time.time()
        kor_res, kor_probs, kor_errors = eval_split(base_url, kor_rows)
        sim_res, sim_probs, sim_errors = eval_split(base_url, sim_rows)
        eval_sec = time.time() - t_eval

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
            "endpoint": "/v1/systemone",
            "architecture": arch_info,
            "mmproj_loaded": bool(mmproj_path and mmproj_path.exists()),
            "vram_used_mib": vram_used_mib,
            "load_sec": round(load_sec, 2),
            "eval_sec": round(eval_sec, 2),
            "ms_per_question": round((eval_sec * 1000.0) / (len(kor_rows) + len(sim_rows)), 1),
            "kor_test": kor_res,
            "simetri_test": sim_res,
            "symmetry": sym,
            "kor_errors": kor_errors,
            "simetri_errors": sim_errors,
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
    ap = argparse.ArgumentParser(description="Megazeka-Decision Pro v1 canlı yerel GGUF doğrulama")
    ap.add_argument("--server", default=os.environ.get("LLAMA_SERVER", "llama-server"), help="llama-server çalıştırılabilir yolu")
    ap.add_argument("--gguf-dir", default=str(ROOT / "artifacts/gguf_pro"))
    ap.add_argument("--out", default=str(ROOT / "reports/gguf_verify_pro.json"))
    ap.add_argument("--port", type=int, default=18492)
    ap.add_argument("--only", default="", help="Virgülle ayrılmış alt küme (ör. Q4_K_M,Q8_0)")
    ap.add_argument("--test-mmproj", action="store_true", help="Q4_K_M üzerinde mmproj-BF16 yükleme duman testi yap")
    args = ap.parse_args()

    server_exe = Path(args.server)
    gguf_dir = Path(args.gguf_dir)
    kor_rows = load_jsonl(ROOT / "eval/kor_test.jsonl")
    sim_rows = load_jsonl(ROOT / "eval/simetri_test.jsonl")
    pro = json.loads((ROOT / "reports/pro_v1.json").read_text(encoding="utf-8"))
    pt_ref = {
        "kor_overall": {k: pro["raw"]["kor_test"][k] for k in ["n", "accuracy", "soft_nll", "hard_nll", "brier", "ece", "tvd", "mean_label_mass"]},
        "simetri_overall": {k: pro["raw"]["simetri_test"][k] for k in ["n", "accuracy", "soft_nll", "hard_nll", "brier", "ece", "tvd", "mean_label_mass"]},
        "symmetry": pro["raw"]["symmetry"],
    }

    quants = [q.strip() for q in args.only.split(",") if q.strip()] or ["Q4_K_M", "Q8_0"]
    results: dict[str, Any] = {
        "server": str(server_exe),
        "endpoint": "POST /v1/systemone (native non-causal qwen35)",
        "pytorch_bf16_raw_reference": pt_ref,
        "quants": {},
    }

    mmproj_path = gguf_dir / "mmproj-megazeka-decision-pro-v1-BF16.gguf"
    if mmproj_path.exists():
        results["mmproj"] = {
            "file": mmproj_path.name,
            "size_bytes": mmproj_path.stat().st_size,
            "sha256": sha256_file(mmproj_path),
        }

    for q in quants:
        gp = gguf_dir / f"megazeka-decision-pro-v1-{q}.gguf"
        if not gp.exists():
            raise FileNotFoundError(gp)
        print(f"[dogrula-pro] {q} ({gp.name}) test ediliyor...", flush=True)
        use_mm = mmproj_path if (args.test_mmproj and q == "Q4_K_M" and mmproj_path.exists()) else None
        res = eval_gguf(server_exe, gp, kor_rows, sim_rows, args.port, mmproj_path=use_mm)
        print(f"[dogrula-pro] {q} SHA-256 hesaplanıyor...", flush=True)
        res["sha256"] = sha256_file(gp)
        results["quants"][q] = res
        ko = res["kor_test"]["overall"]
        so = res["simetri_test"]["overall"]
        sy = res["symmetry"]
        print(
            f"  -> {q}: arch={res['architecture']} | kor_acc={ko['accuracy']*100:.2f}% "
            f"(brier={ko['brier']:.4f}, ece={ko['ece']:.4f}) | sim_acc={so['accuracy']*100:.2f}% | "
            f"sym_match={sy['symmetry_choice_match']*100:.2f}% (max_l1={sy['symmetry_max_l1']:.4f}) | "
            f"eval={res['eval_sec']}s ({res['ms_per_question']}ms/q) | sha256={res['sha256'][:12]}...",
            flush=True,
        )
        if res["kor_errors"]:
            print(f"     kor_errors ({len(res['kor_errors'])}): {res['kor_errors']}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[tamam] Rapor yazıldı: {out_path}", flush=True)


if __name__ == "__main__":
    main()
