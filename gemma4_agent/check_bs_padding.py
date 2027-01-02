import json, time, torch
from transformers import AutoProcessor, BitsAndBytesConfig, Gemma4ForConditionalGeneration
from gemma4_utils import prepare_gemma4_messages, score_gemma4_prediction, parse_gemma4_tool_calls

MID = "google/gemma-4-E2B-it"
proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
m = Gemma4ForConditionalGeneration.from_pretrained(MID, quantization_config=bnb, device_map="auto").eval()
eos_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), tok.convert_tokens_to_ids("<|tool_response>")]

with open("exa_ios_mcp_40.jsonl") as f:
    exa = [json.loads(l) for l in f]

# Test bs=1 vs bs=4 on first 8 items of exa_ios_40
print("=== BS=1 (NO PADDING) ===")
ok1 = 0
for i in range(8):
    it = exa[i]
    p = tok.apply_chat_template(prepare_gemma4_messages(it["messages"]), tools=it["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(p, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=100, do_sample=False, eos_token_id=eos_ids)
    txt = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=False)
    sc = score_gemma4_prediction(txt, it)
    ok1 += int(sc["ast_ok"])
    print(f"  [{i}] ok={sc['ast_ok']} name={sc['name_ok']} | raw={txt[:140]}")
print(f"BS=1 AST: {ok1}/8")

print("\n=== BS=4 (LEFT PADDED) ===")
tok.padding_side = "left"
ok4 = 0
for s in (0, 4):
    chunk = exa[s:s+4]
    ps = [tok.apply_chat_template(prepare_gemma4_messages(it["messages"]), tools=it["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False) for it in chunk]
    inp = tok(ps, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=100, do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.pad_token_id)
    for j, it in enumerate(chunk):
        txt = tok.decode(out[j, inp.input_ids.shape[1]:], skip_special_tokens=False)
        sc = score_gemma4_prediction(txt, it)
        ok4 += int(sc["ast_ok"])
        print(f"  [{s+j}] ok={sc['ast_ok']} name={sc['name_ok']} | raw={txt[:140]}")
print(f"BS=4 AST: {ok4}/8")
