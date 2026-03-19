import os
import sys
import pickle
from contextlib import nullcontext
import numpy as np
import torch
import tiktoken
import wandb
from model import Model
from data_download import download

# hyperparameters
gradient_accumulation_steps = 8 
batch_size = 6 * 8

context_length = 128
max_iters = 20000
learning_rate = 3e-4
eval_interval = 50 # hwo often to evaluate
eval_iters = 20
device = 'cuda' if torch.cuda.is_available() else 'cpu'
TORCH_SEED = 1337
torch.manual_seed(TORCH_SEED)

# aim logs
run = wandb.init(
    project = "scifi-llm-training", 
    config = {
        "learning_rate": learning_rate,
        "max_iters": max_iters,
        "batch_size": batch_size,
        "context_length": context_length,   
        "device": device,
    }
)
# 准备数据
# download()
# print()

# 定义二进制文件名
bin_file = 'data/scifi_books.bin'
if not os.path.exists(bin_file):
    print("Processing dataset to binary file...")
    with open('data/scifi_books.txt', 'r', encoding="utf-8") as f:
        text = f.read()
    print(f"Dataset length (characters): {len(text)}")
    encoding = tiktoken.get_encoding('cl100k_base')
    ids = encoding.encode(text)
    print(f"Total tokens: {len(ids)}")
    
    arr = np.array(ids, dtype=np.uint32)
    
    # 保存为二进制文件
    with open(bin_file, 'wb') as f:
        f.write(arr.tobytes())
        
    # 释放内存
    del text
    del ids
    del arr
    import gc
    gc.collect()
else:
    print("Loading dataset from binary file...")
# # 第一个方案 词汇表 
# vocab = sorted(list(set(text)))
# vocab_size = max_token_value = len(vocab)
# print(f"Vocabulary Size (Unique Characters): {vocab_size}")

# stoi = { ch:i for i,ch in enumerate(vocab)}
# itos = { i:ch for i,ch in enumerate(vocab)}

# encode = lambda s: [stoi[c] for c in s]
# decode = lambda l: ''.join([itos[i] for i in l])
# data = torch.tensor(encode(text), dtype=torch.long, device=device)

# 第二个方案 使用 tiktoken 的 tokenizer
encoding = tiktoken.get_encoding('cl100k_base')
vocab_size = encoding.n_vocab
print(f"Vocabulary Size (): {vocab_size}")
# tokenized_text = torch.tensor(encoding.encode(text), dtype=torch.long, device=device)
# encoded_ids = encoding.encode(text)

# tokenized_text = torch.from_numpy(np.array(encoded_ids, dtype=np.int64))
# 使用内存映射 (mmap) 加载数据，这样不会一次性把所有数据读入 RAM
tokenized_text = np.memmap(bin_file, dtype=np.uint32, mode='r')
print(f"Encoded {len(tokenized_text)} tokens.")

max_token_value = max(tokenized_text) + 1

print(f"max_token_value  (): {max_token_value}")
# split into train and test
train_size = int(0.9 * len(tokenized_text))
train_data = tokenized_text[:train_size]
val_data = tokenized_text[train_size:]

# initialize model
model = Model(max_token_value=vocab_size).to(device)

# 输出模型参数大小
total_params = 0
print("Model Parameters:")
for name, param in model.named_parameters():
    if param.requires_grad:
        param_size = param.numel()
        total_params += param_size
        # print(f"{name}: {param_size} parameters, shape: {list(param.shape)}")

print(f"Total Trainable Parameters: {total_params}")

# get batch
def get_batch(split: str):
    data = train_data if split == 'train' else val_data
    idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))
    # x = torch.stack([data[idx:idx + context_length] for idx in idxs]).to(device)
    # y = torch.stack([data[idx + 1:idx + context_length + 1] for idx in idxs]).to(device)
        # 从 numpy memmap 中读取数据并转换为 long tensor
    x = torch.stack([torch.from_numpy((data[i:i+context_length]).astype(np.int64)) for i in idxs])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+context_length]).astype(np.int64)) for i in idxs])
    if device == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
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
# 学习率随着训练过程逐渐降低，让 Loss 曲线后期更平滑
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iters)
optimizer.zero_grad(set_to_none=True)
tracked_losses = list()
for step in range(max_iters):
    if (step + 1) % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        tracked_losses.append(losses)
        train_losses.append(losses['train'])  # 记录训练 loss
        valid_losses.append(losses['valid']) 
        print("Step: %d, Train Loss: %.4f, Valid Loss: %.4f" % (step + 1, losses['train'], losses['valid']))
                # 记录到 wandb
        wandb.log({
            "step": step + 1,
            "train_loss": losses['train'],
            "valid_loss": losses['valid'],
            "lr": scheduler.get_last_lr()[0]
        })
        
    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    
    loss = loss / gradient_accumulation_steps 
    loss.backward()
    if (step + 1) % gradient_accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()


# 记录训练结束时间
end_time = time.time()

# 计算总用时
total_time = end_time - start_time
print(f"Training completed in {total_time:.2f} seconds.")

wandb.finish()
os.makedirs('model', exist_ok=True)
torch.save(model.state_dict(), 'model/model-scifi.pth')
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



