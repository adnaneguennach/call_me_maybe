from llm_sdk import Small_LLM_Model
import json

model = Small_LLM_Model()

vocab_path = model.get_path_to_vocab_file()

with open(vocab_path, "r") as f:
    vocab = json.load(f)

inv_vocab = {k:v for v, k in vocab.items()}

# prompt = "Hello world"
# ids = model.encode(prompt).tolist()[0]
# i = 0
# while i < 20:
#     logits = model.get_logits_from_input_ids(ids)
#     max_logit = max(logits)
#     ids.append(logits.index(max_logit))
#     i += 1


# data = []
# for item in ids:
#     token = inv_vocab[item]
#     data.append(token.replace("Ġ", " "))

# print("".join(data))


# print(model.decode(ids))


# FSM + constrained decoding.

# Here's the first FSM exercise. Write a function that takes logits and a list of valid strings, and returns the id of the best valid token:

# python
# valid = ["fn_add", "fn_multiply", "fn_greet"]
# loop through vocab
# keep only token ids whose string is in valid
# from those, pick the one with the highest logit
# return that token id


    

ids = model.encode("fn_add")
for i in ids[0].tolist():
    print(inv_vocab[i])