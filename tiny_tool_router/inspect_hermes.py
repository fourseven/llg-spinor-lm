from collections import Counter
from datasets import load_dataset

ds = load_dataset("interstellarninja/hermes_reasoning_tool_use", split="train")
print("Total hermes_reasoning_tool_use:", len(ds))
print("scenario_category:", Counter(ds["scenario_category"]).most_common(20))
print("source:", Counter(ds["source"]).most_common(15))
print("task:", Counter(ds["task"]).most_common(15))

# Show one multi-turn sample if present
for row in ds:
    if len(row["conversations"]) >= 5:
        print("\n=== MULTI-TURN SAMPLE ===")
        print("scenario:", row["scenario_category"], "| task:", row["task"])
        for m in row["conversations"]:
            print(" ", m["from"], "->", str(m["value"])[:260].replace("\n", "\\n"))
        break
