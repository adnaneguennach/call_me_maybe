import heapq
import json
import os
from llm_sdk import Small_LLM_Model
import time

def load_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except BaseException:
        exit()


def valid_token_ids(so_far, valid_list, inv_vocab):
    valid_tokens = []
    for token_id, token_str in inv_vocab.items():
        for name in valid_list:
            if name.startswith(so_far + token_str):
                valid_tokens.append(token_id)
                break
    return valid_tokens


def mask_logits(logits, valid_ids):
    masked = [-float("inf")] * len(logits)
    for i in valid_ids:
        masked[i] = logits[i]
    return masked


def stream(text):
    print(text, end="", flush=True)


class state:
    START = "START"
    NAME = "NAME"
    ARG_KEY = "ARG_KEY"
    ARG_VAL = "ARG_VAL"
    END = "END"


class fsm:
    def __init__(self, schemas, fncs, inv_vocab):
        self.functions = fncs
        self.inv_vocab = inv_vocab
        self.schemas = schemas
        self.schema = {}
        self.state = state.START
        self.current_arg = ""
        self.result = {
            "name": "",
            "prompt": "",
            "parameters": {},
        }

    def get_valid_ids(self, so_far=""):
        if self.state == state.NAME:
            return valid_token_ids(so_far, self.functions, self.inv_vocab)

        elif self.state == state.ARG_KEY:
            rem = [k for k in self.schema.keys()
                   if k not in self.result["parameters"]]
            return valid_token_ids(so_far, rem, self.inv_vocab)

        elif self.state == state.ARG_VAL:
            arg_type = self.schema[self.current_arg]
            if arg_type in ("number", "integer"):
                valid_tokens = []
                for token_id, token_str in self.inv_vocab.items():
                    stripped = token_str.strip().replace("Ġ", "")
                    if stripped.isdigit():
                        valid_tokens.append(token_id)
                    elif (
                        arg_type == "number"
                        and stripped == "."
                        and so_far
                        and "." not in so_far
                    ):
                        valid_tokens.append(token_id)
                return valid_tokens
            elif arg_type == "string":
                prompt_lower = self.result["prompt"].lower()
                valid_tokens = []
                for token_id, token_str in self.inv_vocab.items():
                    if "Ċ" in token_str:
                        continue
                    if not so_far:
                        cleaned = token_str.replace("Ġ", "").strip()
                        if cleaned in ["", ",", "=", '"', "'"]:
                            continue
                        if cleaned and self.current_arg.lower().startswith(cleaned.lower()):
                            continue
                    candidate = (so_far + token_str).replace("Ġ", " ").strip().lower()
                    if candidate and candidate in prompt_lower:
                        valid_tokens.append(token_id)
                return valid_tokens
            elif arg_type == "boolean":
                valid_tokens = []
                for token_id, token_str in self.inv_vocab.items():
                    if token_str.strip() in ["true", "false"]:
                        valid_tokens.append(token_id)
                return valid_tokens

    def transition(self):
        if self.state == state.START:
            self.state = state.NAME
        elif self.state == state.NAME:
            self.state = state.ARG_KEY
        elif self.state == state.ARG_KEY:
            self.state = state.ARG_VAL
        elif self.state == state.ARG_VAL:
            if len(self.result["parameters"]) == len(self.schema):
                self.state = state.END
            else:
                self.state = state.ARG_KEY

    def run(self, model, ids, prompt):
        logits_fn = model.get_logits_from_input_ids

        def inject(text):
            for tok in model.encode(text).tolist()[0]:
                ids.append(tok)

        def next_key_or_close():
            if self.state == state.ARG_KEY:
                stream(', "')
                inject(", ")
            else:
                stream('}}\n')

        self.transition()
        self.result["prompt"] = prompt
        so_far = ""

        stream('{"prompt": ' + json.dumps(prompt) + ', "name": "')

        while self.state != state.END:
            valid_ids = self.get_valid_ids(so_far)
            if not valid_ids:
                break

            logits = logits_fn(ids)
            masked = mask_logits(logits, valid_ids)
            next_id = masked.index(max(masked))
            token_str = self.inv_vocab[next_id]
            so_far += token_str
            ids.append(next_id)

            if self.state == state.NAME:
                stream(token_str)

            if self.state == state.NAME and so_far in self.functions:
                self.result["name"] = so_far
                self.schema = self.schemas[so_far]
                self.transition()
                if self.schema:
                    stream('", "parameters": {"')
                else:
                    stream('", "parameters": {}}\n')
                inject(", ")
                so_far = ""

            elif self.state == state.ARG_KEY:
                stream(token_str.replace("Ġ", ""))
                if so_far in self.schema.keys():
                    self.current_arg = so_far
                    self.transition()
                    stream('": ')
                    arg_type = self.schema[self.current_arg]
                    if arg_type == "string":
                        stream('"')
                    inject("=")
                    so_far = ""

            elif self.state == state.ARG_VAL:
                arg_type = self.schema[self.current_arg]

                if arg_type in ("number", "integer") and so_far:
                    stream(token_str.replace("Ġ", ""))
                    peek = logits_fn(ids)
                    best_str = self.inv_vocab[peek.index(max(peek))].strip().replace("Ġ", "")
                    is_digit_continue = best_str.isdigit() or (
                        arg_type == "number"
                        and best_str == "."
                        and "." not in so_far
                    )
                    if not is_digit_continue:
                        try:
                            value = (
                                int(so_far) if arg_type == "integer"
                                else float(so_far)
                            )
                        except ValueError:
                            value = 0 if arg_type == "integer" else 0.0
                        self.result["parameters"][self.current_arg] = value
                        if arg_type == "number" and "." not in so_far:
                            stream(".0")
                        self.transition()
                        next_key_or_close()
                        so_far = ""

                elif arg_type == "string" and so_far:
                    display = token_str.replace("Ġ", " ")
                    if so_far == token_str:
                        display = display.lstrip()
                    stream(display)

                    prompt_lower = self.result["prompt"].lower()
                    peek = logits_fn(ids)
                    top_peek_ids = heapq.nlargest(
                        5, range(len(peek)), key=lambda i: peek[i]
                    )
                    still_valid = False
                    for tid in top_peek_ids:
                        peek_str = self.inv_vocab[tid]
                        candidate = (so_far + peek_str).replace("Ġ", " ").strip().lower()
                        if candidate and candidate in prompt_lower:
                            still_valid = True
                            break
                    if not still_valid or len(so_far) > 60:
                        final = so_far.replace("Ġ", " ").strip()
                        final = final.strip('"').strip("'").strip()
                        self.result["parameters"][self.current_arg] = final
                        self.transition()
                        stream('"')
                        next_key_or_close()
                        so_far = ""

                elif arg_type == "boolean" and so_far.strip() in ["true", "false"]:
                    stream(token_str)
                    self.result["parameters"][self.current_arg] = so_far.strip() == "true"
                    self.transition()
                    next_key_or_close()
                    so_far = ""

        return self.result


model = Small_LLM_Model()
prompts = load_json("../../data/input/function_calling_tests.json")
function_def = load_json("../../data/input/functions_definition.json")
vocabs = load_json(model.get_path_to_vocab_file())
inv_vocabs = {k: v for v, k in vocabs.items()}

fn_names = [fn["name"] for fn in function_def]
fn_descriptions = "\n".join([
    f"- {fn['name']}: {fn['description']}"
    for fn in function_def
])

schemas = {}
for fn in function_def:
    schemas[fn["name"]] = {
        arg_name: arg_info["type"]
        for arg_name, arg_info in fn["parameters"].items()
    }

start = time.time()

results = []

for p in prompts:
    prompt = p["prompt"]
    full_prompt = (
        "You are a function calling system. Your job is to read a user request "
        "and determine which function should be called, then extract the exact "
        "argument values from the request.\n\n"
        "Rules:\n"
        "1. Pick the single function whose description best matches the request.\n"
        "2. Extract argument values exactly as they appear in the request.\n"
        "3. Do not compute, solve, or answer the request yourself.\n"
        "4. Do not repeat the parameter name as its value.\n"
        "5. For numbers, take each number separately in the order it appears.\n"
        "6. For strings, copy the text verbatim without quotes.\n\n"
        "Available functions:\n"
        f"{fn_descriptions}\n\n"
        "Examples:\n"
        "Request: What is the sum of 7 and 12?\n"
        "Function: fn_add_numbers, a=7, b=12\n\n"
        "Request: Greet maria\n"
        "Function: fn_greet, name=maria\n\n"
        "Request: Reverse the string 'apple'\n"
        "Function: fn_reverse_string, s=apple\n\n"
        f"Request: {prompt}\n"
        "Function: fn_"
    )
    ids = model.encode(full_prompt).tolist()[0]
    fsm_obj = fsm(schemas, fn_names, inv_vocabs)
    result = fsm_obj.run(model, ids, prompt)
    results.append(result)
    
end = time.time()
print(f"\nTotal time: {end - start:.2f}s")
print(f"Per prompt: {(end - start) / len(prompts):.2f}s")
os.makedirs("../../data/output", exist_ok=True)
with open("../../data/output/function_calling_results.json", "w") as f:
    json.dump(results, f, indent=2)
    