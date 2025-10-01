import torch
import torch.nn as nn
import torch.optim as optim
import random

# Đọc dữ liệu và xử lý dữ liệu
text = "sinh viên công nghệ thông tin khóa 16 uneti chăm ngoan học giỏi, cần cù chịu khó"
chars = sorted(list(set(text)))
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for ch, i in char2idx.items()}
vocab_size = len(chars)

def text_to_tensor(text_seq):
    return torch.tensor([char2idx[c] for c in text_seq], dtype=torch.long)

# Mô hình LSTM
class CharLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super(CharLSTM, self).__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        x = self.embed(x)
        output, hidden = self.lstm(x, hidden)
        logits = self.fc(output)
        return logits, hidden

model = CharLSTM(vocab_size, embed_dim=16, hidden_dim=32)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Huấn luyện mô hình
seq_len = 5
inputs = []
targets = []
for i in range(len(text) - seq_len):
    input_seq = text[i:i+seq_len]
    target_seq = text[i+1:i+seq_len+1]
    inputs.append(text_to_tensor(input_seq))
    targets.append(text_to_tensor(target_seq))

inputs = torch.stack(inputs).to(device)
targets = torch.stack(targets).to(device)

for epoch in range(100):
    model.train()
    optimizer.zero_grad()
    output, _ = model(inputs)
    loss = criterion(output.view(-1, vocab_size), targets.view(-1))
    loss.backward()
    optimizer.step()

    if (epoch+1) % 10 == 0 or loss.item() < 0.01:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
    if loss.item() < 0.01:
        break

# Sử dụng mô hình đã huấn luyện sinh chuỗi mới
model.eval()
start_char = "s"
input_seq = text_to_tensor(start_char).unsqueeze(0).to(device)
generated = start_char
hidden = None

for _ in range(20):
    output, hidden = model(input_seq, hidden)
    last_logits = output[:, -1, :]
    prob = nn.functional.softmax(last_logits, dim=-1).detach()
    next_idx = torch.multinomial(prob, num_samples=1).item()
    next_char = idx2char[next_idx]
    generated += next_char
    input_seq = text_to_tensor(next_char).unsqueeze(0).to(device)

print("Generated:", generated)