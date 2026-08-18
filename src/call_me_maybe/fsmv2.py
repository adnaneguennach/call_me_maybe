import json
import os
import argparse
from typing import Any
from enum import Enum
from pydantic import BaseModel, ValidationError
from llm_sdk import Small_LLM_Model


def stream(text: str) -> None:
    """print text token by token without newline."""
    print(text, end="", flush=True)


class parameter_info(BaseModel):
    """parameter type info."""

    type: str


class function_def(BaseModel):
    """function definition from json."""

    name: str
    description: str
    parameters: dict[str, parameter_info]


class function_call(BaseModel):
    """output result for one prompt."""

    prompt: str
    name: str
    parameters: dict[str, Any]


class fsm_state(str, Enum):
    """fsm states."""

    START = "START"
    NAME = "NAME"
    ARG_KEY = "ARG_KEY"
    ARG_VAL = "ARG_VAL"
    END = "END"


def load_json(path: str) -> Any:
    """load json file from path."""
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
    """return token ids that continue toward any name in valid_list."""
    valid_tokens = []
    for token_id, token_str in inv_vocab.items():
        for name in valid_list:
            if name.startswith(so_far + token_str):
                valid_tokens.append(token_id)
                break
    return valid_tokens


def mask_logits(logits: list[float], valid_ids: list[int]) -> list[float]:
    """set all logits to -inf except valid_ids."""
    masked = [-float("inf")] * len(logits)
    for i in valid_ids:
        masked[i] = logits[i]
    return masked


class fsm(BaseModel):
    """finite state machine for constrained decoding."""

    functions: list[str]
    inv_vocab: dict[int, str]
    schemas: dict[str, dict[str, str]]
    # schema: dict[str, str] = {}
    current_schema: dict[str, str] = {}
    state: fsm_state = fsm_state.START
    current_arg: str = ""
    result: function_call = function_call(prompt="", name="", parameters={})

    model_config = {"arbitrary_types_allowed": True}

    def get_valid_ids(self, so_far: str = "") -> list[int]:
        """return valid token ids for current state."""
        if self.state == fsm_state.NAME:
            return valid_token_ids(so_far, self.functions, self.inv_vocab)

        if self.state == fsm_state.ARG_KEY:
            rem = [k for k in self.current_schema if k not in self.result.parameters]
            if not rem:
                return []
            return valid_token_ids(so_far, [rem[0]], self.inv_vocab)

        if self.state == fsm_state.ARG_VAL:
            arg_type = self.current_schema[self.current_arg]

            if arg_type == "number":
                valid: list[int] = []
                for tid, ts in self.inv_vocab.items():
                    s = ts.strip().replace("Ġ", "")
                    if s.isdigit():
                        valid.append(tid)
                    elif s == "." and so_far and "." not in so_far:
                        valid.append(tid)
                return valid

            if arg_type == "integer":
                return [
                    tid for tid, ts in self.inv_vocab.items()
                    if ts.strip().replace("Ġ", "").isdigit()
                ]

            if arg_type == "string":
                valid = []
                prompt_lower = self.result.prompt.lower()
                for tid, ts in self.inv_vocab.items():
                    if "Ċ" in ts:
                        continue
                    if not so_far:
                        c = ts.replace("Ġ", "").strip()
                        if c in ["", "=", '"', "'"]:
                            continue
                        if c and self.current_arg.lower().startswith(c.lower()):
                            continue
                    candidate = (so_far + ts).replace("Ġ", " ").lower()
                    if not candidate.strip():
                        continue
                    if "'" in candidate or '"' in candidate:
                        continue
                    if so_far and ts.startswith("Ġ"):
                        words = prompt_lower.split()
                        if so_far.replace("Ġ", " ").strip().lower() in words:
                            continue
                    if candidate in prompt_lower:
                        valid.append(tid)
                return valid

            if arg_type == "boolean":
                return [
                    tid for tid, ts in self.inv_vocab.items()
                    if ts.strip() in ["true", "false"]
                ]

        return []

    def transition(self) -> None:
        """move to next state."""
        if self.state == fsm_state.START:
            self.state = fsm_state.NAME
        elif self.state == fsm_state.NAME:
            self.state = fsm_state.ARG_KEY
        elif self.state == fsm_state.ARG_KEY:
            self.state = fsm_state.ARG_VAL
        elif self.state == fsm_state.ARG_VAL:
            if len(self.result.parameters) == len(self.current_schema):
                self.state = fsm_state.END
            else:
                self.state = fsm_state.ARG_KEY

    def run(self, model: Small_LLM_Model, ids: list[int], prompt: str) -> function_call:
        """run constrained decoding and return function call result."""
        logits_fn = model.get_logits_from_input_ids

        def inject(text: str) -> None:
            for tok in model.encode(text).tolist()[0]:
                ids.append(tok)

        self.transition()
        self.result.prompt = prompt
        so_far = ""

        stream(f"\nprompt: {prompt}\n")
        stream("name: ")

        while self.state != fsm_state.END:
            valid_ids = self.get_valid_ids(so_far)
            if not valid_ids:
                if self.state == fsm_state.ARG_VAL and so_far:
                    clean = so_far.replace("Ġ", " ").strip()
                    clean = clean.strip("=").strip("'\"").strip()
                    self.result.parameters[self.current_arg] = clean
                    self.transition()
                    if self.state == fsm_state.ARG_KEY:
                        inject(", ")
                    stream("\n")
                    so_far = ""
                    continue
                break

            logits = logits_fn(ids)
            masked = mask_logits(logits, valid_ids)
            next_id = masked.index(max(masked))
            token_str = self.inv_vocab[next_id]
            so_far += token_str
            ids.append(next_id)

            if self.state == fsm_state.NAME:
                stream(token_str)
                if so_far in self.functions:
                    self.result.name = so_far
                    # self.current_schema = self.current_schemas[so_far]
                    self.current_schema = self.schemas[so_far]
                    self.transition()
                    inject(", ")
                    so_far = ""
                    stream("\nparams:\n")

            elif self.state == fsm_state.ARG_KEY:
                if so_far in self.current_schema:
                    self.current_arg = so_far
                    self.transition()
                    inject("=")
                    stream(f"  {so_far}: ")
                    so_far = ""

            elif self.state == fsm_state.ARG_VAL:
                arg_type = self.current_schema[self.current_arg]

                if arg_type == "number" and so_far:
                    peek = logits_fn(ids)
                    best = self.inv_vocab[peek.index(max(peek))].strip().replace("Ġ", "")
                    if not (best.isdigit() or (best == "." and "." not in so_far)):
                        try:
                            self.result.parameters[self.current_arg] = float(so_far)
                            stream(self.result.parameters[self.current_arg])
                        except ValueError:
                            self.result.parameters[self.current_arg] = 0.0
                            stream(self.result.parameters[self.current_arg])
                        self.transition()
                        if self.state == fsm_state.ARG_KEY:
                            inject(", ")
                        stream("\n")
                        so_far = ""

                elif arg_type == "integer" and so_far:
                    stream(token_str.replace("Ġ", ""))
                    peek = logits_fn(ids)
                    best = self.inv_vocab[peek.index(max(peek))].strip().replace("Ġ", "")
                    if not best.isdigit():
                        try:
                            self.result.parameters[self.current_arg] = int(so_far)
                        except ValueError:
                            self.result.parameters[self.current_arg] = 0
                        self.transition()
                        if self.state == fsm_state.ARG_KEY:
                            inject(", ")
                        stream("\n")
                        so_far = ""

                elif arg_type == "string" and so_far:
                    piece = token_str.replace("Ġ", " ")
                    if so_far == token_str:
                        piece = piece.lstrip()
                    if piece.strip():
                        stream(piece)
                    # stream(token_str.replace("Ġ", " "))
                    if "Ċ" in so_far or len(so_far) > 60:
                        clean = so_far.split("Ċ")[0]
                        # clean = clean.replace("Ġ", " ").strip().strip("=").strip()
                        clean = clean.replace("Ġ", " ").strip().strip("=").strip("'\"").strip()
                        self.result.parameters[self.current_arg] = clean
                        self.transition()
                        if self.state == fsm_state.ARG_KEY:
                            inject(", ")
                        stream("\n")
                        so_far = ""

                elif arg_type == "boolean" and so_far.strip() in ["true", "false"]:
                    stream(token_str)
                    self.result.parameters[self.current_arg] = so_far.strip() == "true"
                    self.transition()
                    if self.state == fsm_state.ARG_KEY:
                        inject(", ")
                    stream("\n")
                    so_far = ""

        stream("\n")
        return self.result


def build_prompt(prompt: str, fn_descriptions: str) -> str:
    """build full system prompt for function selection."""
    return (
        "you are a function calling system. read the request and pick the "
        "correct function, then extract argument values exactly as written.\n\n"
        "rules:\n"
        "1. pick the function whose description best matches the request.\n"
        "2. extract values exactly as they appear in the request.\n"
        "3. do not compute or solve the request.\n"
        "4. do not repeat the parameter name as its value.\n"
        "5. for numbers, take each number separately in order.\n"
        "6. for strings, copy verbatim without quotes.\n\n"
        "available functions:\n"
        f"{fn_descriptions}\n\n"
        "examples:\n"
        "request: what is the sum of 7 and 12?\n"
        "function: fn_add_numbers, a=7, b=12\n\n"
        "request: greet maria\n"
        "function: fn_greet, name=maria\n\n"
        "request: reverse the string 'apple'\n"
        "function: fn_reverse_string, s=apple\n\n"
        "request: execute sql query 'SELECT 1' on the staging database\n"
        "function: fn_execute_sql_query, query=SELECT 1, database=staging\n\n"
        f"request: {prompt}\n"
        "function: "
    )


def parse_args() -> argparse.Namespace:
    """parse cli arguments."""
    parser = argparse.ArgumentParser(description="function calling via constrained decoding.")
    parser.add_argument("--input", type=str, default="data/input/function_calling_tests.json")
    parser.add_argument("--output", type=str, default="data/output/function_calling_results.json")
    parser.add_argument("--functions_definition", type=str, default="data/input/functions_definition.json")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    return parser.parse_args()


def main() -> None:
    """entry point."""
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

    results = []
    for p in prompts:
        prompt = p["prompt"]
        full_prompt = build_prompt(prompt, fn_descriptions)
        ids = model.encode(full_prompt).tolist()[0]
        fsm_obj = fsm(functions=fn_names, inv_vocab=inv_vocabs, schemas=schemas)
        result = fsm_obj.run(model, ids, prompt)
        results.append(result.model_dump())

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    stream(f"\nsaved {len(results)} results to {args.output}\n")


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