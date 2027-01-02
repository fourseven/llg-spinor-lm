import json, os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from train_student_arms import (
    DAlembertSpinorLoopGraft,
    attach_dalembert_graft,
    evaluate_arm,
    DEVICE,
)

with open("eval_tool_400.jsonl") as f:
    eval_data = [json.loads(line) for line in f]
with open("local_agent_suite_40.jsonl") as f:
    agent_40 = [json.loads(line) for line in f]
with open("train_arms_summary.json") as f:
    saved_all = json.load(f)

# 1. Also evaluate Arm 1 (sft_lora) on local_agent_suite_40
tok1 = AutoTokenizer.from_pretrained("ckpt_sft_lora")
m1 = AutoModelForCausalLM.from_pretrained("ckpt_sft_lora", torch_dtype=torch.float16).to(DEVICE).eval()
res1_ag, _ = evaluate_arm(m1, tok1, agent_40, label="sft_lora_agent40")
saved_all["sft_lora"]["agent40"] = res1_ag
print(f"  [Arm 1 sft_lora agent40] AST={res1_ag['overall_ast_acc']:.1f}% | Name={res1_ag['overall_name_acc']:.1f}%")
del m1
torch.cuda.empty_cache()

# 2. Evaluate Arm 2 (dalembert_s2_loop) full + adaptive halting + agent40
tok2 = AutoTokenizer.from_pretrained("ckpt_dalembert_s2_loop")
m2 = AutoModelForCausalLM.from_pretrained("ckpt_dalembert_s2_loop", torch_dtype=torch.float16).to(DEVICE).eval()
graft = DAlembertSpinorLoopGraft(d_model=m2.config.hidden_size, n_heads=48, n_ticks=6, hidden_mlp=256).to(DEVICE)
graft.load_state_dict(torch.load("ckpt_dalembert_s2_loop/dalembert_graft.pt", map_location=DEVICE))
graft.eval()

h = attach_dalembert_graft(m2, graft, layer_idx=13)
try:
    res_full, recs_full = evaluate_arm(m2, tok2, eval_data, label="dalembert_s2_loop_full", graft=graft, halt_eps=None)
    res_full["train_s"] = 6668.0
    res2_ag, _ = evaluate_arm(m2, tok2, agent_40, label="dalembert_s2_loop_agent40", graft=graft, halt_eps=None)
    print(f"  [Arm 2 dalembert agent40] AST={res2_ag['overall_ast_acc']:.1f}% | Name={res2_ag['overall_name_acc']:.1f}%")

    extra_halts = {}
    for eps in (0.12, 0.06, 0.03):
        r_h, _ = evaluate_arm(m2, tok2, eval_data, label=f"dalembert_s2_loop_eps{eps}", graft=graft, halt_eps=eps)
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

saved_all["dalembert_s2_loop"] = {"full": res_full, "adaptive_halts": extra_halts, "agent40": res2_ag}
with open("train_arms_summary.json", "w") as f:
    json.dump(saved_all, f, indent=2)

print("\n=== FULL STEP 3 SUMMARY ===")
print(json.dumps(saved_all, indent=2))
print("DONE STEP 3 EVAL ARM 2 & AGENT40")
