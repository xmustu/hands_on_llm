import os
import requests
import math
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 4
context_length = 128
d_model = 512
num_blocks = 12
num_heads = 8
dropout = 0.1
# learning_rate = 1e-3
# max_iters = 5000
# eval_interval = 50 # hwo often to evaluate
# eval_iters = 20 # number of iterations to average for evaluation
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
TORCH_SEED = 1337
torch.manual_seed(TORCH_SEED)

# if not os.path.exists('sales_textbook.txt'):
#     url = 'https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/resolve/main/sales_textbook.txt'
#     with open('sales_textbook.txt', 'wb') as f:
#         f.write(requests.get(url).content)
        
# with open('sales_textbook.txt', 'r') as f:
#     text = f.read()


# # tokenize the text 
# encoding = tiktoken.get_encoding('cl100k_base')
# tokenized_text = encoding.encode(text)
# max_token_value = max(tokenized_text) + 1

# tokenized_text = torch.tensor(tokenized_text, dtype=torch.long, device=device)
# print(f"max_token_value: {max_token_value}, max token in text: {tokenized_text.max().item()}")
# # split into train and test
# train_size = int(0.9 * len(tokenized_text))
# train_data = tokenized_text[:train_size]
# valid_data = tokenized_text[train_size:]

class FeedforwardNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_model * 4) 
        self.Relu = nn.ReLU() 
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.linear1(x)
        x = self.Relu(x)
        x = self.linear2(x)
        x = self.dropout(x)
        return x
    
class ScaleDotProductAttention(nn.Module):
    def __init__(self,):
        super().__init__()
        self.Wq = nn.Linear(d_model, d_model // num_heads, bias=False)
        self.Wk = nn.Linear(d_model, d_model // num_heads, bias=False)
        self.Wv = nn.Linear(d_model, d_model // num_heads, bias=False)
        self.register_buffer('mask', torch.tril(torch.ones(context_length, context_length)))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, T, C = x.shape
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)
        
        weights = Q @ K.transpose(-2, -1) / math.sqrt(d_model // num_heads)
        weights = weights.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        out = weights @ V
        return out
        
class MultiHeadAttention(nn.Module):
    def __init__(self,):
        super().__init__()
        self.attention_heads = nn.ModuleList([ScaleDotProductAttention() for _ in range(num_heads)])
        self.projection_layer = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
        
    def forward(self, x):
        out = torch.cat([head(x) for head in self.attention_heads], dim=-1)
        out = self.projection_layer(out)
        out = self.dropout(out)
        
        return out


class Transformer(nn.Module):
    def __init__(self,):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.multi_head_attention = MultiHeadAttention()
        self.feedforward_network = FeedforwardNetwork()

    def forward(self, x):
        x = x + self.multi_head_attention(self.layer_norm1(x))
        x = x + self.feedforward_network(self.layer_norm2(x))
        
        return x 
    
class Model(nn.Module):
    def __init__(self, max_token_value=100080):
        super().__init__()
        self.token_embedding = nn.Embedding(max_token_value, d_model)
        
        self.transformer_blocks = nn.Sequential(*(
            [Transformer() for _ in range(num_blocks)] +
            [nn.LayerNorm(d_model)]
        ))
        self.model_output_linear_layer = nn.Linear(d_model, max_token_value)
        self.max_token_value = max_token_value
        
    def forward(self, idx, target=None):
        B, T = idx.shape
        position_encoding_lookup_table = torch.zeros(context_length, d_model, device=device)
        position = torch.arange(0, context_length, device=device).unsqueeze(1)
        div_term= torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)).to(device)
        position_encoding_lookup_table[:, 0::2] = torch.sin(position * div_term)
        position_encoding_lookup_table[:, 1::2] = torch.cos(position * div_term)
        
        position_embedding = position_encoding_lookup_table[:T, :].to(device)
        x = self.token_embedding(idx) + position_embedding
        
        x = self.transformer_blocks(x)
        
        logits = self.model_output_linear_layer(x)
        
        if target is not None:
            B, T, C = logits.shape
            logits_reshaped = logits.view(B * T, C)
            target_reshaped = target.view(B * T)
            loss = F.cross_entropy(input=logits_reshaped, target=target_reshaped)
        else:
            loss = None
        return logits, loss
    
    def generate(self, idx, max_new_tokens=100):
        for _ in range(max_new_tokens):
            inx_crop = idx[:, -context_length:]
            
            logits, loss = self.forward(inx_crop)
            
            logits_last_timestep = logits[:, -1, :]
            
            probs = F.softmax(input=logits_last_timestep, dim=-1)
            
            idx_next = torch.multinomial(probs, num_samples=1)
            # print(f"Generated token id: {idx_next.item()}, token: {encoding.decode([idx_next.item()])}")
            assert idx_next.max().item() < self.max_token_value, "Generated index exceeds max_token_value"
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

