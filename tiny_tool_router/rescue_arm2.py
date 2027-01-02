import json, os, sys, time
import torch

print("Inspecting sys.last_traceback for Arm 2 trained weights...")
tb = getattr(sys, "last_traceback", None)
found = {}
cur = tb
while cur is not None:
    locs = cur.tb_frame.f_locals
    for k in ("merged", "graft", "tok", "eval_data", "all_res", "train_s"):
        if k in locs and k not in found:
            found[k] = locs[k]
    cur = cur.tb_next

print("Recovered locals:", list(found.keys()))
assert "merged" in found and "graft" in found, "Could not recover merged/graft from traceback!"

merged = found["merged"]
graft = found["graft"]
tok = found["tok"]
eval_data = found["eval_data"]
all_res = found.get("all_res", {})
train_s = found.get("train_s", 6668.0)

# Save immediately to disk first!
out_dir = "ckpt_dalembert_s2_loop"
os.makedirs(out_dir, exist_ok=True)
merged.save_pretrained(out_dir)
tok.save_pretrained(out_dir)
torch.save(graft.state_dict(), os.path.join(out_dir, "dalembert_graft.pt"))
print(f"SAVED {out_dir} and dalembert_graft.pt cleanly!")

# Attach graft properly on unwrapped Qwen3ForCausalLM
def safe_attach(model, g, layer_idx=13):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    else:
        layers = model.base_model.model.model.layers
    def hook(_m, _inp, out):
        return (g(out[0]),) + out[1:] if isinstance(out, tuple) else g(out)
    return layers[layer_idx].register_forward_hook(hook)

from train_student_arms import evaluate_arm

graft.eval()
h = safe_attach(merged, graft, layer_idx=13)
try:
    res_full, recs_full = evaluate_arm(merged, tok, eval_data, label="dalembert_s2_loop_full", graft=graft, halt_eps=None)
    res_full["train_s"] = train_s
    extra_halts = {}
    for eps in (0.12, 0.06, 0.03):
        r_h, _ = evaluate_arm(merged, tok, eval_data, label=f"dalembert_s2_loop_eps{eps}", graft=graft, halt_eps=eps)
        extra_halts[f"eps_{eps}"] = r_h
        print(
            f"  [ADAPTIVE HALT eps={eps}] AST={r_h['overall_ast_acc']:.1f}% | "
            f"steps E/M/H/A = {r_h['buckets']['easy']['avg_halt_steps']}/"
            f"{r_h['buckets']['medium']['avg_halt_steps']}/"
            f"{r_h['buckets']['hard_multistep']['avg_halt_steps']}/"
            f"{r_h['buckets']['abstain']['avg_halt_steps']}"
        )
finally:
    h.remove()

with open("eval_records_dalembert_s2_loop.json", "w") as f:
    json.dump(recs_full, f)

# Load existing train_arms_summary.json so we keep sft_lora!
if os.path.exists("train_arms_summary.json"):
    with open("train_arms_summary.json") as f:
        saved_all = json.load(f)
else:
    saved_all = all_res
saved_all["dalembert_s2_loop"] = {"full": res_full, "adaptive_halts": extra_halts}
with open("train_arms_summary.json", "w") as f:
    json.dump(saved_all, f, indent=2)

print("\n=== FULL STEP 3 SUMMARY (ARM 1 vs ARM 2) ===")
print(json.dumps(saved_all, indent=2))
print("DONE RESCUE & EVAL ARM 2")
