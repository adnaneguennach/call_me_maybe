*This project has been created as part of the 42 curriculum by aguennac.*

# call me maybe

## Description

a function calling system that translates natural language prompts into structured function calls using constrained decoding on a small language model (Qwen/Qwen3-0.6B).

given a prompt like `"What is the sum of 2 and 3?"`, the system outputs:

```json
{
  "prompt": "What is the sum of 2 and 3?",
  "name": "fn_add_numbers",
  "parameters": {"a": 2.0, "b": 3.0}
}
```

instead of answering the question, it identifies the correct function and extracts the arguments — 100% valid JSON, every time.

## Instructions

**install:**
```bash
uv sync
```

**run:**
```bash
uv run python -m src
```

**with custom paths:**
```bash
uv run python -m src --input data/input/function_calling_tests.json \
                     --functions_definition data/input/functions_definition.json \
                     --output data/output/function_calling_results.json
```

**lint:**
```bash
make lint
```

## Algorithm Explanation

the system uses **constrained decoding** — instead of asking the model to freely generate JSON and hoping it's valid, it controls generation token by token.

at each step:

1. the model produces logits (probability scores) over all ~150k vocabulary tokens
2. the FSM determines which tokens are valid at this point in the output structure
3. all invalid tokens are set to `-inf`
4. the model picks the best remaining token
5. repeat until the output is complete

**FSM states:**

**per-type constraints:**
- `number` — only digit tokens, plus one decimal point for floats. generation stops when the model's unmasked top token is no longer a digit (lookahead)
- `string` — only tokens that keep `so_far` as a substring of the original prompt. uses `heapq.nlargest(5)` to peek at the top 5 likely next tokens and stops when none would extend a valid substring
- `boolean` — only `true` or `false` tokens
- `NAME` / `ARG_KEY` — prefix matching against the valid function/argument names

## Design Decisions

- **substring matching for strings** — instead of hoping the model stops at the right place, we constrain it to only tokens that exist in the original prompt. this guarantees values come from the request, not hallucinated
- **lookahead for numbers** — rather than stopping after a fixed number of digits, we peek at the model's unmasked preference. if it naturally wants to stop, we stop
- **schema key order** — `schemas` is built from raw JSON (`raw_functions`) not from pydantic models, preserving insertion order so arguments are filled in the correct sequence
- **`heapq.nlargest`** — used for the string stop check because checking top-5 is more robust than top-1 while still being O(n log 5) instead of O(n log n) for a full sort

## Performance Analysis

- **JSON validity**: 100% — the FSM structurally prevents invalid output
- **function selection accuracy**: ~90%+ on public test set
- **speed**: ~3-5s per prompt on GPU (RTX 5060 Ti), ~60s on CPU
- **total runtime**: well under 5 minutes on GPU for the full test set

## Challenges Faced

- **argument key order** — pydantic `dict` fields don't preserve JSON insertion order, causing arguments to be filled in the wrong sequence. fixed by building schemas from the raw `json.load` output
- **string stop condition** — strings have no natural terminator like numbers do. substring matching against the prompt solved this cleanly
- **trailing punctuation** — values like `SELECT * FROM users'` leaked closing quotes. fixed by blocking quote tokens in the string constraint
- **whitespace tokens** — BPE encodes spaces as `Ġ` prefixed tokens which kept passing the substring check after stripping. fixed by checking the unstripped candidate against the prompt

## Testing Strategy

- ran the public moulinette (`uv run python -m moulinette grade_student_answers`) after each major change
- tested edge cases: large numbers (`1234567.89`), floats (`0.0375`), multi-argument functions, SQL queries with special characters, template strings with braces and quotes
- verified 100% JSON parseability by loading the output file after every run

## Example Usage

```bash
# default paths
uv run python -m src

# custom paths
uv run python -m src --input my_prompts.json --output my_results.json

# different model
uv run python -m src --model Qwen/Qwen3-1.7B
```

## Resources

- [Qwen3 model on HuggingFace](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Constrained decoding paper](https://arxiv.org/abs/2206.06336)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [BPE tokenization](https://huggingface.co/learn/nlp-course/chapter6/5)

**AI usage:** Claude was used throughout this project for debugging, explaining concepts (BPE, constrained decoding, FSM design).