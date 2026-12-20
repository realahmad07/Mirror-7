import os
import sys
import torch
import torch.nn.functional as F

repo_dir = '/content/Mirror-7'
sys.path.insert(0, repo_dir)
os.chdir(repo_dir)

import training.dataset as td
from training.gpu_train import load_checkpoint

def sample_with_temp_and_penalties(logits, temperature=0.7, top_k=40, top_p=0.9, repetition_penalty=1.2, generated_tokens=[]):
    for token in set(generated_tokens):
        logits[token] /= repetition_penalty
    logits = logits / max(temperature, 1e-5)
    if top_k > 0:
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = -float('Inf')
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()

device = 'cpu'
checkpoint_path = 'artifacts/mirror7_native_conversation_v5_ep5.best.pt'

print(f'=== Loading Model on {device} ===')
model, _ = load_checkpoint(checkpoint_path, device=device)
model.eval()

prompt = 'What is a qubit?'
input_ids = list(prompt.encode('utf-8'))
context = torch.tensor([input_ids], dtype=torch.long, device=device)

print(f'Prompt: "{prompt}"')
with torch.no_grad():
    generated = []
    for _ in range(50):
        seq_len = context.size(1)
        input_mask = torch.ones((1, seq_len), dtype=torch.bool, device=device)
        dummy_targets = torch.zeros((1, seq_len), dtype=torch.long, device=device)
        outputs = model(context, input_mask, dummy_targets)
        logits = outputs[0] if isinstance(outputs, tuple) else outputs
        next_token_logits = logits[0, -1, :]
        next_token = sample_with_temp_and_penalties(next_token_logits, generated_tokens=generated)
        generated.append(next_token)
        context = torch.cat([context, torch.tensor([[next_token]], device=device)], dim=1)
        if next_token == 0:
            break

print('\n--- CPU Generated Response ---')
print(bytes(generated).decode('utf-8', errors='ignore'))
