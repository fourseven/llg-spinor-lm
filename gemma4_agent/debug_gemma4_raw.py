import json, torch
from transformers import AutoProcessor, BitsAndBytesConfig
from transformers import Gemma4ForConditionalGeneration
from gemma4_utils import prepare_gemma4_messages, parse_gemma4_tool_calls

MID = "google/gemma-4-E2B-it"
proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer
with open("exa_ios_mcp_40.jsonl") as f:
    exa = [json.loads(l) for l in f]
with open("eval_tool_400.jsonl") as f:
    ev = [json.loads(l) for l in f]

for dt_name, dt in [("float16", torch.float16), ("bfloat16", torch.bfloat16)]:
    print(f"\n================ COMPUTE DTYPE: {dt_name} ================")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
    m = Gemma4ForConditionalGeneration.from_pretrained(MID, quantization_config=bnb, device_map="auto").eval()
    eos_ids = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
    for name, item in [("exa0", exa[0]), ("exa10", exa[10]), ("ev0", ev[0]), ("ev1", ev[1])]:
        prompt = tok.apply_chat_template(prepare_gemma4_messages(item["messages"]), tools=item["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = m.generate(**inp, max_new_tokens=120, do_sample=False, eos_token_id=eos_ids)
        txt = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=False)
        print(f"  [{name}] gold={item['target_calls']}")
        print(f"       raw ={repr(txt[:260])}")
        print(f"       pars={parse_gemma4_tool_calls(txt)}")
    del m
    torch.cuda.empty_cache()
