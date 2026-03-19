import torch
import tiktoken
from model import Model

# Hyperparameters (must match training)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
encoding = tiktoken.get_encoding('cl100k_base')
vocab_size = encoding.n_vocab

# Load Model
print(f"Loading model on {device}...")
model = Model(max_token_value=vocab_size).to(device)

# Load the trained weights
model_path = 'model/model-scifi.pth'
try:
    model.load_state_dict(torch.load(model_path, map_location=device))
    print("Model weights loaded successfully.")
except FileNotFoundError:
    print(f"Error: Model file not found at {model_path}. Please train the model first.")
    exit()

model.eval()

# Inference Function
def generate_text(start_prompt, max_new_tokens=200):
    # Encode the prompt
    start_ids = encoding.encode(start_prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...] # Add batch dimension

    # Generate
    print(f"\nGenerating text based on prompt: '{start_prompt}'...\n")
    print("--------------------------------------------------")
    
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=max_new_tokens)
        
    # Decode and print
    generated_text = encoding.decode(y[0].tolist())
    print(generated_text)
    print("--------------------------------------------------")

if __name__ == "__main__":
    # Test with a few prompts related to Sci-Fi
    prompts = [
        "The spaceship landed on",
        "In the year 3000, humanity",
        "The robot looked at me and said",
        "Startrek is a"
    ]

    for prompt in prompts:
        generate_text(prompt, max_new_tokens=150)