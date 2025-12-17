from IPython.display import IFrame, display, HTML
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from tabulate import tabulate
from  dataclasses import dataclass
import einops

import torch as t
from torch import Tensor

import datasets
from datasets import Dataset

from transformer_lens import HookedTransformer
from transformer_lens.hook_points import HookPoint
from tqdm import tqdm
import torch.nn.functional as F

def tec(): t.cuda.empty_cache()

try:
    IPYTHON = get_ipython()
    if IPYTHON is not None:
        IPYTHON.run_line_magic('load_ext', 'autoreload')
        IPYTHON.run_line_magic('autoreload', '2')
except NameError:
    pass

import heapq
import re

purple = '\x1b[38;2;255;0;255m'
blue = '\x1b[38;2;0;0;255m'
brown = '\x1b[38;2;128;128;0m'
cyan = '\x1b[38;2;0;255;255m'
lime = '\x1b[38;2;0;255;0m'
yellow = '\x1b[38;2;255;255;0m'
red = '\x1b[38;2;255;0;0m'
pink = '\x1b[38;2;255;51;204m'
orange = '\x1b[38;2;255;51;0m'
green = '\x1b[38;2;5;170;20m'
gray = '\x1b[38;2;127;127;127m'
magenta = '\x1b[38;2;128;0;128m'
white = '\x1b[38;2;255;255;255m'
bold = '\033[1m'
underline = '\033[4m'
endc = '\033[0m'

def find_similar_sequences(
    model: HookedTransformer,
    dataset: Dataset,
    target_vector: Tensor,
    activation_name: str,
    k: int = 10,
    batch_size: int = 16,
    text_column: str = "text",
    exclude_dataset_indices: list[int] = None
):
    """
    Search over a dataset to find sequences where the activation at `activation_name`
    has high cosine similarity to `target_vector`.
    
    Returns a list of dicts containing:
        - score: similarity score
        - text: the sequence text
        - token_index: the position in the sequence
        - dataset_index: index in the original dataset
        - token: the string representation of the token at that position
    """
    if exclude_dataset_indices is None:
        exclude_dataset_indices = []
    
    target_vector = target_vector.to(model.cfg.device)
    # Normalize target vector
    target_norm = target_vector / target_vector.norm()
    
    # Try to determine layer index to stop early
    stop_at_layer = None
    match = re.search(r"blocks\.(\d+)\.", activation_name)
    if match:
        layer_idx = int(match.group(1))
        # Stop at the next layer to ensure the current layer is computed
        stop_at_layer = layer_idx + 1
    
    # Min-heap to store top k results: stores tuples of (score, unique_id, result_dict)
    # We use a unique_id to handle tie-breaking for scores without comparing dicts
    top_k_heap = []
    unique_id_counter = 0
    
    num_batches = (len(dataset) + batch_size - 1) // batch_size
    
    for i in tqdm(range(num_batches), desc="Searching dataset"):
        batch_start = i * batch_size
        batch_end = min((i + 1) * batch_size, len(dataset))
        batch_indices = range(batch_start, batch_end)
        
        batch_data = dataset[batch_indices]
        batch_texts = batch_data[text_column]
        
        _, cache = model.run_with_cache(
            batch_texts, 
            names_filter=lambda x: x == activation_name,
            stop_at_layer=stop_at_layer
        )
            
        acts = cache[activation_name] # [batch, seq_len, d_model]
        
        acts_norm = acts / acts.norm(dim=-1, keepdim=True)
        
        sims = einops.einsum(acts_norm, target_norm, "batch seq_len d_model, d_model -> batch seq_len")
        
        batch_top_v, batch_top_i = t.topk(sims.flatten(), k=min(k, sims.numel()))
        
        for val, flat_idx in zip(batch_top_v, batch_top_i):
            val = val.item()
            flat_idx = flat_idx.item()
            
            # Unravel index
            seq_len = sims.shape[1]
            batch_idx = flat_idx // seq_len
            token_pos = flat_idx % seq_len
            
            global_idx = batch_indices[batch_idx]
            
            if global_idx in exclude_dataset_indices:
                continue

            # Optimization: If heap is full and this value is smaller than min, skip early
            # This avoids expensive tokenization/metadata extraction
            if len(top_k_heap) >= k and val <= top_k_heap[0][0]:
                continue
            text = batch_texts[batch_idx]
            
            try:
                tokens = model.to_str_tokens(text)
                if token_pos < len(tokens):
                    token_str = tokens[token_pos]
                else:
                    token_str = "<PAD>"
            except:
                token_str = "<?>"

            result = {
                "score": val,
                "dataset_index": global_idx,
                "token_index": token_pos,
                "token": token_str,
                "text": text
            }
            
            # Push to heap
            heapq.heappush(top_k_heap, (val, unique_id_counter, result))
            unique_id_counter += 1
            
            # If heap exceeds k, remove smallest
            if len(top_k_heap) > k:
                heapq.heappop(top_k_heap)

        t.cuda.empty_cache()
            
    # Convert heap back to sorted list (highest score first)
    top_k_results = sorted([item[2] for item in top_k_heap], key=lambda x: x["score"], reverse=True)
    return top_k_results

def plot_sequence_similarity(
    model: HookedTransformer,
    text1: str,
    text2: str,
    activation_name: str
):
    """
    Plots the cosine similarity of activations between two sequences at the same token positions.
    """
    # Determine layer for early stopping
    stop_at_layer = None
    match = re.search(r"blocks\.(\d+)\.", activation_name)
    if match:
        stop_at_layer = int(match.group(1)) + 1

    # Run model on text1
    _, cache1 = model.run_with_cache(
        text1, 
        names_filter=lambda x: x == activation_name,
        stop_at_layer=stop_at_layer
    )
    act1 = cache1[activation_name][0] # [seq_len1, d_model]
    
    # Run model on text2
    _, cache2 = model.run_with_cache(
        text2, 
        names_filter=lambda x: x == activation_name,
        stop_at_layer=stop_at_layer
    )
    act2 = cache2[activation_name][0] # [seq_len2, d_model]
    
    # Truncate to shorter length
    min_len = min(act1.shape[0], act2.shape[0])
    act1 = act1[:min_len]
    act2 = act2[:min_len]
    
    # Normalize
    act1_norm = act1 / act1.norm(dim=-1, keepdim=True)
    act2_norm = act2 / act2.norm(dim=-1, keepdim=True)
    
    # Cosine similarity
    sims = (act1_norm * act2_norm).sum(dim=-1).cpu().numpy()
    
    # Get tokens for labels
    tokens1 = model.to_str_tokens(text1)[:min_len]
    tokens2 = model.to_str_tokens(text2)[:min_len]
    
    # Create x-axis labels
    labels = [f"{i}: {t1} / {t2}" for i, (t1, t2) in enumerate(zip(tokens1, tokens2))]
    
    # Prepare data for Plotly
    df_data = {
        "Position": list(range(min_len)),
        "Similarity": sims,
        "Token1": tokens1,
        "Token2": tokens2,
        "Label": labels
    }
    
    fig = px.line(
        df_data,
        x="Position",
        y="Similarity",
        title=f"Activation Similarity: {activation_name}",
        hover_data=["Token1", "Token2", "Label"]
    )
    
    fig.update_layout(
        paper_bgcolor='#1D2021',
        plot_bgcolor='#1D2021',
        font=dict(color='#ebdbb2'),
        xaxis=dict(gridcolor='#3c3836'),
        yaxis=dict(gridcolor='#3c3836'),
    )
    
    # Update x-axis to show useful ticks if not too crowded
    if min_len < 50:
        fig.update_xaxes(
            tickmode='array',
            tickvals=list(range(min_len)),
            ticktext=labels,
            tickangle=45
        )
        
    fig.show()
    
    t.cuda.empty_cache()

def display_results(results: list[dict], model: HookedTransformer = None):
    """
    Pretty print the search results, highlighting the token with high similarity.
    Expects `results` to be the output of `find_similar_sequences`.
    """
    table_data = []
    
    for res in results:
        # Format text to show context around the target token
        # If we have the full text and token index
        text = res['text']
        token_idx = res['token_index']
        
        # We need tokens to highlight properly
        if model:
            tokens = model.to_str_tokens(text)
            
            # Create a window around the token
            start = max(0, token_idx - 10)
            end = min(len(tokens), token_idx + 10)
            
            context_tokens = []
            for i in range(start, end):
                tok = tokens[i]
                if i == token_idx:
                    # Highlight the match
                    context_tokens.append(f"**>>{tok}<<**")
                else:
                    context_tokens.append(tok)
            
            display_text = "".join(context_tokens).replace('Ġ', ' ')
        else:
            # Fallback if no model provided (though less accurate for tokens)
            display_text = text[:100] + "..."

        table_data.append([
            f"{res['score']:.4f}",
            res['token'],
            f"Idx: {res['dataset_index']}, Pos: {res['token_index']}",
            display_text
        ])
    
    print(tabulate(table_data, headers=["Score", "Match Token", "Location", "Context"], tablefmt="grid"))

def display_results_html(results: list[dict], model: HookedTransformer = None):
    """
    Generate an HTML visualization of the results, highlighting the token with high similarity.
    Each result is a card with the score and the text with the target token highlighted.
    """
    html_content = """
    <style>
        .result-card {
            border: 1px solid #504945;
            padding: 15px;
            margin-bottom: 10px;
            border-radius: 5px;
            font-family: monospace;
            background-color: #1D2021;
            color: #ebdbb2;
        }
        .score {
            font-weight: bold;
            color: #fe8019;
            margin-bottom: 5px;
        }
        .token-highlight {
            background-color: #fabd2f;
            color: #282828;
            font-weight: bold;
            padding: 2px;
            border-radius: 3px;
            border: 1px solid #d79921;
        }
        .meta {
            color: #a89984;
            font-size: 0.85em;
            margin-bottom: 8px;
        }
    </style>
    <div class="results-container">
    """

    for res in results:
        score = res['score']
        text = res['text']
        token_idx = res['token_index']
        dataset_idx = res['dataset_index']
        match_token = res['token']

        # Format text with highlight
        formatted_text = ""
        if model:
            tokens = model.to_str_tokens(text)
            
            # Use full sequence
            start = 0
            end = len(tokens)
            
            for i in range(start, end):
                tok_str = tokens[i].replace('Ġ', ' ').replace('\n', '&#9166;') # Replace newline with symbol
                # HTML escape
                tok_str = tok_str.replace('<', '&lt;').replace('>', '&gt;')
                
                if i == token_idx:
                    formatted_text += f'<span class="token-highlight" title="Token: {match_token}">{tok_str}</span>'
                else:
                    formatted_text += tok_str
        else:
            # Fallback
            escaped_text = text.replace('<', '&lt;').replace('>', '&gt;')
            formatted_text = escaped_text

        html_content += f"""
        <div class="result-card">
            <div class="score">Similarity Score: {score:.4f}</div>
            <div class="meta">Dataset Index: {dataset_idx} | Token Position: {token_idx} | Token: "{match_token}"</div>
            <div class="text-content">{formatted_text}</div>
        </div>
        """

    html_content += "</div>"
    display(HTML(html_content))

def display_sequence_sims(
    model: HookedTransformer,
    sequence: str,
    target_vector: Tensor,
    activation_name: str
):
    """
    Visualizes the similarity of the target vector to activations at every token in the sequence.
    Each token is colored based on its cosine similarity to the target vector.
    """
    target_vector = target_vector.to(model.cfg.device)
    target_norm = target_vector / target_vector.norm()
    
    # Determine layer for early stopping
    stop_at_layer = None
    match = re.search(r"blocks\.(\d+)\.", activation_name)
    if match:
        stop_at_layer = int(match.group(1)) + 1
        
    _, cache = model.run_with_cache(
        sequence, 
        names_filter=lambda x: x == activation_name,
        stop_at_layer=stop_at_layer
    )
    acts = cache[activation_name][0] # [seq_len, d_model]
    acts_norm = acts / acts.norm(dim=-1, keepdim=True)
    
    # Calculate similarities
    sims = (acts_norm @ target_norm).cpu().numpy() # [seq_len]
    
    tokens = model.to_str_tokens(sequence)
    
    # Find max similarity
    max_sim_idx = np.argmax(sims)
    max_sim_val = sims[max_sim_idx]
    max_sim_tok = tokens[max_sim_idx]
    
    # HTML Construction
    # Note: We use double braces {{ and }} for CSS styles because this is an f-string
    html_content = f"""
    <div style="font-family: monospace; color: #ebdbb2; margin-bottom: 5px;">
        <strong>Max Similarity:</strong> {max_sim_val:.4f} (Token: "{max_sim_tok}" at pos {max_sim_idx})
    </div>
    <style>
        .seq-container {{
            border: 1px solid #504945;
            padding: 15px;
            margin-top: 30px; /* Add margin for top tooltips */
            border-radius: 5px;
            font-family: monospace;
            background-color: #1D2021;
            color: #ebdbb2;
            line-height: 2.0; /* Increased line height for tooltips */
            word-wrap: break-word;
        }}
        .token-span {{
            padding: 2px 1px;
            border-radius: 2px;
            position: relative; /* For absolute positioning of tooltip */
            cursor: pointer;
            margin: 0 1px;
        }}
        .token-span:hover {{
            z-index: 10;
        }}
        .token-span .custom-tooltip {{
            visibility: hidden;
            background-color: #282828;
            color: #ebdbb2;
            text-align: center;
            padding: 5px 8px;
            border-radius: 4px;
            position: absolute;
            z-index: 100;
            bottom: 125%; /* Position above the token */
            left: 50%;
            transform: translateX(-50%);
            white-space: nowrap;
            border: 1px solid #504945;
            box-shadow: 0 2px 5px rgba(0,0,0,0.5);
            font-size: 0.9em;
            pointer-events: none;
        }}
        .token-span .custom-tooltip::after {{
            content: "";
            position: absolute;
            top: 100%;
            left: 50%;
            margin-left: -5px;
            border-width: 5px;
            border-style: solid;
            border-color: #282828 transparent transparent transparent;
        }}
        .token-span:hover .custom-tooltip {{
            visibility: visible;
        }}
    </style>
    <div class="seq-container">
    """
    
    # We map similarity [-1, 1] to a Red-Blue color scale.
    # -1: Blue, 0: Transparent/Grey, 1: Red
    
    for i, (tok, sim) in enumerate(zip(tokens, sims)):
        # Replace spaces with middle dot · for visualization to show token boundaries
        # Also handle Ġ just in case
        tok_str = tok.replace('Ġ', '·').replace(' ', '·').replace('\n', '&#9166;')
        tok_str = tok_str.replace('<', '&lt;').replace('>', '&gt;')
        
        sim_val = float(sim)
        
        # Non-linear scaling: square the similarity to increase contrast between 0.5 and 0.9
        # 0.9 -> 0.81 opacity, 0.5 -> 0.25 opacity
        alpha = abs(sim_val) ** 2
        
        # Determine color based on sign and magnitude
        # Using Gruvbox-like Red (#cc241d) and Blue (#458588)
        # Red: 204, 36, 29
        # Blue: 69, 133, 136
        
        if sim_val > 0:
            # Blue for positive
            r, g, b = 69, 133, 136
        else:
            # Red for negative
            r, g, b = 204, 36, 29
            
        text_color = "#ebdbb2"
        if alpha > 0.5:
             text_color = "#ffffff"

        bg_color = f"rgba({r}, {g}, {b}, {alpha:.2f})"
        
        # Tooltip shows the cosine similarity value
        html_content += f'''
        <span class="token-span" style="background-color: {bg_color}; color: {text_color}">
            {tok_str}
            <span class="custom-tooltip">Sim: {sim_val:.4f}<br>Pos: {i}</span>
        </span>
        '''
        
    html_content += "</div>"
    display(HTML(html_content))
    
    t.cuda.empty_cache()
