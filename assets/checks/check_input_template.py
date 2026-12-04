#!/usr/bin/env python3
"""Check 1: INDEPENDENT input-template / frozen-input validation + config audit.

Reconstructs each request's input_ids from its `prompt` using the raw tokenizer.json
(NOT the reference's tokenizer wrapper), compares to the frozen ids, checks
determinism and marker order, and audits config.json claims vs the safetensors header.

Usage:
  python3 checks/check_input_template.py \
      --requests checks/inputs/requests.json \
      --model /model \
      --result checks/results/input_template_results.json

Exit codes: see contract.md section 4.
"""
from __future__ import annotations
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.common import (Verdict, PASSED, FAILED, BLOCKED, UNMEASURED, load_json,
                        dump_json, utcnow, existing, sha256_file)
from lib import template

# literal ids used by template.reconstruct, audited against tokenizer_config below
LITERAL_IDS = {
    "bos": 120000,
    "user": 120006,
    "assistant": 120007,
    "eos": 120020,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="checks/inputs/requests.json")
    ap.add_argument("--model", default=os.environ.get("HY_MODEL_DIR", "/model"))
    ap.add_argument("--result", default="checks/results/input_template_results.json")
    ap.add_argument("--audit-config", action="store_true", default=True)
    args = ap.parse_args()

    v = Verdict("check_input_template")

    # ---- dependency / file gates -------------------------------------------
    if not existing(args.requests):
        v.add("requests_file", BLOCKED, f"missing {args.requests}")
        return v.emit(args.result)
    tok_path = os.path.join(args.model, "tokenizer.json")
    cfg_path = os.path.join(args.model, "config.json")
    st_path = os.path.join(args.model, "model.safetensors")
    for label, p in (("tokenizer.json", tok_path), ("config.json", cfg_path),
                     ("model.safetensors", st_path)):
        if not existing(p):
            v.add(label, BLOCKED, f"missing {p}")
    if any(g["status"] == BLOCKED for g in v.gates):
        return v.emit(args.result)

    cfg = load_json(cfg_path)
    reqs = load_json(args.requests)
    tok = template.load_tokenizer(args.model)
    V = cfg["vocab_size"]

    # ---- gate: literal special ids are consistent with tokenizer_config ------
    tcfg = load_json(os.path.join(args.model, "tokenizer_config.json"))
    added = tcfg.get("added_tokens_decoder", {})
    spec_ok = True
    spec_detail = []
    for name, tid in LITERAL_IDS.items():
        entry = added.get(str(tid))
        present = entry is not None
        spec_ok &= present
        content = entry.get("content") if entry else None
        spec_detail.append(f"{name}={tid} present={present} content={content!r}")
    v.gate(spec_ok, "special_id_literals_consistent_with_tokenizer_config",
           "; ".join(spec_detail), "; ".join(spec_detail))

    # ---- gate: config bos/eos/pad id consistency ----------------------------
    gen_cfg = load_json(os.path.join(args.model, "generation_config.json")) \
        if existing(os.path.join(args.model, "generation_config.json")) else {}
    id_checks = [
        ("eos", cfg.get("eos_token_id"), gen_cfg.get("eos_token_id")),
        ("bos", cfg.get("bos_token_id"), gen_cfg.get("bos_token_id")),
        ("pad", cfg.get("pad_token_id"), gen_cfg.get("pad_token_id")),
    ]
    # Note: config.json bos_token_id=1 differs from generation_config=120000; the
    # frozen inputs use 120000 (the generation bos). Record this discrepancy rather
    # than silent-pass; it is a known HY config quirk, not a checker failure.
    id_detail = "; ".join(f"{n}: config={c} generation={g}" for n, c, g in id_checks)
    frozen_bos = reqs[0]["input_ids"][0] if reqs else None
    v.gate(frozen_bos == gen_cfg.get("bos_token_id"),
           "frozen_bos_matches_generation_bos",
           f"frozen bos={frozen_bos}, generation bos={gen_cfg.get('bos_token_id')}",
           f"frozen bos={frozen_bos} != generation bos={gen_cfg.get('bos_token_id')}")

    # ---- per-request gates --------------------------------------------------
    recon_rows = []
    for r in reqs:
        name = r["name"]
        prompt = r.get("prompt", "")
        frozen = r["input_ids"]
        # determinism: reconstruct twice
        rec1 = template.reconstruct(prompt, tok)
        rec2 = template.reconstruct(prompt, tok)
        v.gate(rec1 == rec2, f"determinism[{name}]", "encode twice identical",
               "encode twice DIFFERENT")
        # reconstruction matches frozen
        v.gate(rec1 == frozen, f"reconstruct_matches_frozen[{name}]",
               f"match ({len(frozen)} ids)",
               f"MISMATCH rec={rec1} frozen={frozen}")
        # ids in vocab range
        inv = [t for t in frozen if not (isinstance(t, int) and 0 <= t < V)]
        v.gate(not inv, f"input_ids_in_vocab[{name}]", "all in range",
               f"out of range: {inv[:5]}")
        # marker order
        markers_ok = (len(frozen) >= 5 and frozen[0] == LITERAL_IDS["bos"]
                      and frozen[1] == LITERAL_IDS["user"]
                      and LITERAL_IDS["assistant"] in frozen)
        v.gate(markers_ok, f"marker_order[{name}]", "bos,user,assistant present in order",
               "marker order wrong")
        # decode round-trip of content equals prompt (content between user+1 and assistant)
        try:
            a = frozen.index(LITERAL_IDS["assistant"])
            content_ids = frozen[2:a]
            decoded = template.decode_ids(tok, content_ids)
            rt = (decoded == prompt)
            detail = f"decode(content)={decoded!r} vs prompt={prompt!r}"
        except Exception as e:
            rt, detail = False, f"decode failed: {e}"
        v.gate(rt, f"content_decode_roundtrip[{name}]", detail, detail)
        recon_rows.append({"name": name, "len": len(frozen),
                           "reconstructed": rec1, "match": rec1 == frozen})

    # ---- config <-> safetensors audit --------------------------------------
    audit = template.config_audit(args.model)
    for c in audit["checks"]:
        v.gate(c["ok"], f"config_audit.{c['name']}", c["detail"], c["detail"])
    v.add("config_audit_summary", PASSED if audit["all_ok"] else FAILED,
          f"tensors={audit['num_tensors']} layers={audit['layer_count']} "
          f"dtypes={audit['dtypes']} all_ok={audit['all_ok']}")

    extra = {
        "model_dir": args.model,
        "requests_sha256": sha256_file(args.requests),
        "config_sha256": sha256_file(cfg_path),
        "safetensors_sha256_header_note": "full-file hash would be heavy; header audited via safe_open",
        "vocab_size": V,
        "tokenizer_lib": "tokenizers.Tokenizer.from_file (raw tokenizer.json)",
        "special_id_audit": spec_detail,
        "config_generation_id_note": id_detail,
        "reconstruction": recon_rows,
        "config_audit": audit,
    }
    return v.emit(args.result, extra)


if __name__ == "__main__":
    sys.exit(main())
