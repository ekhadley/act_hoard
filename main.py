#%%
from utils import *

#%%

model = HookedTransformer.from_pretrained(
    "gpt2-small",
    device="cuda",
    dtype=t.bfloat16
)
model.requires_grad_(False)

#%%

dataset = datasets.load_dataset("eekay/fineweb-10k", split="train")
#%%
from utils import find_similar_sequences

example_idx = 123
seq_pos = 55
act_name = "blocks.10.hook_mlp_out"

example = dataset[example_idx]['text']
example_toks = model.to_str_tokens(example)
print(" ".join(example_toks[:seq_pos] + [underline + red + example_toks[seq_pos]]), endc)
logits, cache = model.run_with_cache(example)
print(logits.shape)

target_vector = cache[act_name][0, seq_pos, :]

results = find_similar_sequences(
    model=model,
    dataset=dataset,
    target_vector=target_vector,
    activation_name=act_name,
    k=30,
    batch_size=24,
    exclude_dataset_indices=[30]
)

#%%

from utils import display_sequence_sims

display_sequence_sims(model, results[20]['text'], target_vector, act_name)

#%%