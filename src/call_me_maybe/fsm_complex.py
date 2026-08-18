import argparse
import heapq
import json
import os
import time
from typing import Any
from pydantic import BaseModel, ValidationError
from llm_sdk import Small_LLM_Model


class parameter_info(BaseModel):
    """type info for a single function parameter."""

    type: str


class function_def(BaseModel):
    """function definition loaded from functions_definition.json."""

    name: str
    description: str
    parameters: dict[str, parameter_info]


class function_call(BaseModel):
    """one decoded function call written to the output file."""

    prompt: str
    fn_name: str
    args: dict[str, Any]


def load_json(path: str) -> Any:
    """load and parse a json file, exiting on any failure."""
    try:
        with open(path, "r") as f:
            return json.load(f)
    except BaseException as e:
        print(f"failed to load {path}: {e}")
        exit()


def valid_token_ids(
    so_far: str,
    valid_list: list[str],
    inv_vocab: dict[int, str],
) -> list[int]:
    """return token ids that continue so_far toward any name in valid_list."""
    valid_tokens = []
    for token_id, token_str in inv_vocab.items():
        for name in valid_list:
            if name.startswith(so_far + token_str):
                valid_tokens.append(token_id)
                break
    return valid_tokens


def mask_logits(logits: list[float], valid_ids: list[int]) -> list[float]:
    """set every logit to -inf except the ones at valid_ids."""
    masked = [-float("inf")] * len(logits)
    for i in valid_ids:
        masked[i] = logits[i]
    return masked


def stream(text: str) -> None:
    """print text without a newline, flushed immediately."""
    print(text, end="", flush=True)


class state:
    """decoding states."""

    START = "START"
    NAME = "NAME"
    ARG_KEY = "ARG_KEY"
    ARG_VAL = "ARG_VAL"
    END = "END"


class fsm(BaseModel):
    """finite state machine driving constrained decoding."""

    schemas: dict[str, dict[str, str]]
    functions: list[str]
    inv_vocab: dict[int, str]
    current_schema: dict[str, str] = {}
    state: str = state.START
    current_arg: str = ""
    result: function_call = function_call(prompt="", fn_name="", args={})

    model_config = {"arbitrary_types_allowed": True}

    def get_valid_ids(self, so_far: str = "") -> list[int]:
        """return the token ids allowed in the current state."""
        if self.state == state.NAME:
            return valid_token_ids(so_far, self.functions, self.inv_vocab)

        elif self.state == state.ARG_KEY:
            rem = [k for k in self.current_schema.keys()
                   if k not in self.result.args]
            return valid_token_ids(so_far, rem, self.inv_vocab)

        elif self.state == state.ARG_VAL:
            arg_type = self.current_schema[self.current_arg]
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
                prompt_lower = self.result.prompt.lower()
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

        return []

    def transition(self) -> None:
        """advance to the next state."""
        if self.state == state.START:
            self.state = state.NAME
        elif self.state == state.NAME:
            self.state = state.ARG_KEY
        elif self.state == state.ARG_KEY:
            self.state = state.ARG_VAL
        elif self.state == state.ARG_VAL:
            if len(self.result.args) == len(self.current_schema):
                self.state = state.END
            else:
                self.state = state.ARG_KEY

    def run(self, model: Small_LLM_Model, ids: list[int], prompt: str) -> function_call:
        """decode one function call, streaming the json as it is built."""
        logits_fn = model.get_logits_from_input_ids

        def inject(text: str) -> None:
            """append encoded text to the running context."""
            for tok in model.encode(text).tolist()[0]:
                ids.append(tok)

        def nxt_stp() -> None:
            """stream the separator for the next key, or close the object."""
            if self.state == state.ARG_KEY:
                stream(', "')
                inject(", ")
            else:
                stream("}}\n")

        self.transition()
        self.result.prompt = prompt
        so_far = ""

        stream('{"prompt": ' + json.dumps(prompt) + ', "fn_name": "')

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
                self.result.fn_name = so_far
                self.current_schema = self.schemas[so_far]
                self.transition()
                if self.current_schema:
                    stream('", "args": {"')
                else:
                    stream('", "args": {}}\n')
                inject(", ")
                so_far = ""

            elif self.state == state.ARG_KEY:
                stream(token_str.replace("Ġ", ""))
                if so_far in self.current_schema.keys():
                    self.current_arg = so_far
                    self.transition()
                    stream('": ')
                    arg_type = self.current_schema[self.current_arg]
                    if arg_type == "string":
                        stream('"')
                    inject("=")
                    so_far = ""

            elif self.state == state.ARG_VAL:
                arg_type = self.current_schema[self.current_arg]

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
                            value: Any = (
                                int(so_far) if arg_type == "integer"
                                else float(so_far)
                            )
                        except ValueError:
                            value = 0 if arg_type == "integer" else 0.0
                        self.result.args[self.current_arg] = value
                        if arg_type == "number" and "." not in so_far:
                            stream(".0")
                        self.transition()
                        nxt_stp()
                        so_far = ""

                elif arg_type == "string" and so_far:
                    display = token_str.replace("Ġ", " ")
                    if so_far == token_str:
                        display = display.lstrip()
                    stream(display)

                    prompt_lower = self.result.prompt.lower()
                    pk = logits_fn(ids)
                    top5_ids = heapq.nlargest(
                        5, range(len(pk)), key=lambda i: pk[i]
                    )
                    vld = False
                    for tid in top5_ids:
                        peek_str = self.inv_vocab[tid]
                        candidate = (so_far + peek_str).replace("Ġ", " ").strip().lower()
                        if candidate and candidate in prompt_lower:
                            vld = True
                            break
                    if not vld or len(so_far) > 60:
                        final = so_far.replace("Ġ", " ").strip()
                        final = final.strip('"').strip("'").strip()
                        self.result.args[self.current_arg] = final
                        self.transition()
                        stream('"')
                        nxt_stp()
                        so_far = ""

                elif arg_type == "boolean" and so_far.strip() in ["true", "false"]:
                    stream(token_str)
                    self.result.args[self.current_arg] = so_far.strip() == "true"
                    self.transition()
                    nxt_stp()
                    so_far = ""

        return self.result


def build_prompt(prompt: str, fn_descriptions: str) -> str:
    """build the system prompt for one request."""
    return (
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
        "Request: replace vowels in \"this is me\" with plus symbol\n"
        "Function: fn_substitute_string_with_regex, source_string=this is me, "
        "regex=[aeiouAEIOU], replacement=+\n\n"
        f"Request: {prompt}\n"
        "Function: fn_"
    )


def parse_args() -> argparse.Namespace:
    """parse cli arguments."""
    parser = argparse.ArgumentParser(
        description="function calling via constrained decoding."
    )
    parser.add_argument(
        "--input", type=str,
        default="data/input/function_calling_tests.json",
    )
    parser.add_argument(
        "--output", type=str,
        default="data/output/function_calling_results.json",
    )
    parser.add_argument(
        "--functions_definition", type=str,
        default="data/input/functions_definition.json",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    return parser.parse_args()


def main() -> None:
    """load inputs, decode every prompt, write the results file."""
    args = parse_args()
    model = Small_LLM_Model(args.model)

    prompts = load_json(args.input)
    raw_functions = load_json(args.functions_definition)
    vocabs = load_json(model.get_path_to_vocab_file())
    inv_vocabs: dict[int, str] = {k: v for v, k in vocabs.items()}

    function_defs = [function_def(**fn) for fn in raw_functions]
    fn_names = [fn.name for fn in function_defs]
    fn_descriptions = "\n".join(
        f"- {fn.name}: {fn.description}" for fn in function_defs
    )

    schemas: dict[str, dict[str, str]] = {
        fn["name"]: {k: v["type"] for k, v in fn["parameters"].items()}
        for fn in raw_functions
    }

    start = time.time()
    results = []

    for p in prompts:
        prompt = p["prompt"]
        ids = model.encode(build_prompt(prompt, fn_descriptions)).tolist()[0]
        fsm_obj = fsm(
            schemas=schemas,
            functions=fn_names,
            inv_vocab=inv_vocabs,
        ) 
        results.append(fsm_obj.run(model, ids, prompt).model_dump())

    end = time.time()
    print(f"\nTotal time: {end - start:.2f}s")
    print(f"Per prompt: {(end - start) / len(prompts):.2f}s")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print(f"file not found: {e}")
    except json.JSONDecodeError as e:
        print(f"invalid json: {e}")
    except ValidationError as e:
        print(f"validation error:\n{e}")
    except KeyboardInterrupt:
        print("\ninterrupted.")
    except Exception as e:
        print(f"unexpected error: {e}")