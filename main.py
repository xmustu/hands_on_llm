import os
import requests
import math
import tiktoken
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 4
context_length = 16
d_model = 512
num_blocks = 8
num_heads = 4
learning_rate = 1e-3
dropout = 0.1
max_iters = 5000
eval_interval = 50 # hwo often to evaluate
eval_iters = 20 # number of iterations to average for evaluation
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
TORCH_SEED = 1337
torch.manual_seed(TORCH_SEED)

if not os.path.exists('sales_textbook.txt'):
    url = 'https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/resolve/main/sales_textbook.txt'
    with open('sales_textbook.txt', 'wb') as f:
        f.write(requests.get(url).content)
        
with open('sales_textbook.txt', 'r') as f:
    text = f.read()


# tokenize the text 
encoding = tiktoken.get_encoding('cl100k_base')
tokenized_text = encoding.encode(text)
max_token_value = max(tokenized_text) + 1

tokenized_text = torch.tensor(tokenized_text, dtype=torch.long, device=device)
print(f"max_token_value: {max_token_value}, max token in text: {tokenized_text.max().item()}")
# split into train and test
train_size = int(0.9 * len(tokenized_text))
train_data = tokenized_text[:train_size]
valid_data = tokenized_text[train_size:]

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
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(max_token_value, d_model)
        
        self.transformer_blocks = nn.Sequential(*(
            [Transformer() for _ in range(num_blocks)] +
            [nn.LayerNorm(d_model)]
        ))
        self.model_output_linear_layer = nn.Linear(d_model, max_token_value)
        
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
            assert idx_next.max().item() < max_token_value, "Generated index exceeds max_token_value"
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
model = Model().to(device)

# 输出模型参数大小
total_params = 0
print("Model Parameters:")
for name, param in model.named_parameters():
    if param.requires_grad:
        param_size = param.numel()
        total_params += param_size
        print(f"{name}: {param_size} parameters, shape: {list(param.shape)}")

print(f"Total Trainable Parameters: {total_params}")

# get batch
def get_batch(split: str):
    data = train_data if split == 'train' else valid_data
    idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))
    x = torch.stack([data[idx:idx + context_length] for idx in idxs]).to(device)
    y = torch.stack([data[idx + 1:idx + context_length + 1] for idx in idxs]).to(device)
    
    return x,y 

# loss

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'valid']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x_batch, y_batch = get_batch(split)
            logits, loss = model(x_batch, y_batch)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

import matplotlib.pyplot as plt  # 添加 matplotlib 用于绘图

# 记录训练和验证的 loss
train_losses = []
valid_losses = []

import time  # 添加 time 模块

# 记录训练开始时间
start_time = time.time()

# optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
tracked_losses = list()
for step in range(max_iters):
    if (step + 1) % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        tracked_losses.append(losses)
        train_losses.append(losses['train'])  # 记录训练 loss
        valid_losses.append(losses['valid']) 
        print("Step: %d, Train Loss: %.4f, Valid Loss: %.4f" % (step + 1, losses['train'], losses['valid']))
        
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# 记录训练结束时间
end_time = time.time()

# 计算总用时
total_time = end_time - start_time
print(f"Training completed in {total_time:.2f} seconds.")


torch.save(model.state_dict(), 'model.pth')
# 绘制 loss 图像
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss')
plt.plot(range(1, len(valid_losses) + 1), valid_losses, label='Valid Loss')
plt.xlabel('Evaluation Step')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid()
plt.savefig('loss_curve.png')  # 保存图像为文件
# plt.show()
model.eval()
start = 'The product is'
start_ids = encoding.encode(start)
x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
y = model.generate(x, max_new_tokens=100)[0].tolist()
print('-------------------')
print(encoding.decode(y))
print('-------------------')
