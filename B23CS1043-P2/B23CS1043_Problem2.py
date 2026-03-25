# =========================
# PROBLEM 2 - NAME GENERATION
# =========================

import torch
import torch.nn as nn
import random
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# DATA_PATH = Path("p2_name_gen/data/TrainingNames.txt")
DATA_PATH = Path("data/names.txt")

if not DATA_PATH.exists():
    raise FileNotFoundError("Make sure data/Names.txt exists")
# =========================
# LOAD DATA
# =========================
names = DATA_PATH.read_text().splitlines()
names = [n.lower() for n in names]

chars = sorted(list(set("".join(names))))
chars = ["<S>", "<E>"] + chars

stoi = {ch:i for i,ch in enumerate(chars)}
itos = {i:ch for ch,i in stoi.items()}

vocab_size = len(stoi)

# =========================
# ENCODING
# =========================
def encode(name):
    seq = ["<S>"] + list(name) + ["<E>"]
    x = []
    y = []
    for i in range(len(seq)-1):
        x.append(stoi[seq[i]])
        y.append(stoi[seq[i+1]])
    return torch.tensor(x), torch.tensor(y)

data = [encode(n) for n in names]

# =========================
# MODELS
# =========================
class VanillaRNN(nn.Module):
    def __init__(self, V, H=128):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.rnn = nn.RNN(H, H, batch_first=True)
        self.fc = nn.Linear(H, V)

    def forward(self, x, h=None):
        x = self.emb(x)
        out, h = self.rnn(x, h)
        return self.fc(out), h


class BiLSTM(nn.Module):
    def __init__(self, V, H=128):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.lstm = nn.LSTM(H, H, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(H*2, V)

    def forward(self, x, h=None):
        x = self.emb(x)
        out, h = self.lstm(x, h)
        return self.fc(out), h


class RNNAttn(nn.Module):
    def __init__(self, V, H=128):
        super().__init__()
        self.emb = nn.Embedding(V, H)
        self.rnn = nn.RNN(H, H, batch_first=True)
        self.attn = nn.Linear(H, H)
        self.fc = nn.Linear(H, V)

    def forward(self, x, h=None):
        x = self.emb(x)
        out, h = self.rnn(x, h)

        # attention weights (same shape as out)
        attn_weights = torch.softmax(self.attn(out), dim=1)

        # apply attention per timestep
        out = out * attn_weights

        out = self.fc(out)   # (batch, seq, vocab)
        return out, h

# =========================
# TRAIN
# =========================
def train(model, epochs=15, lr=0.01):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    for ep in range(epochs):
        total = 0
        for x,y in data:
            x,y = x.unsqueeze(0).to(DEVICE), y.unsqueeze(0).to(DEVICE)

            opt.zero_grad()

            out = model(x)
            if isinstance(out, tuple):   # <-- FIX HERE
                out = out[0]

            loss = loss_fn(out.view(-1, vocab_size), y.view(-1))
            loss.backward()
            opt.step()

            total += loss.item()

        print(f"Epoch {ep+1}: {total:.2f}")

    return model


# =========================
# GENERATE
# =========================
def generate(model, n=50):
    model.eval()
    results = []

    for _ in range(n):
        x = torch.tensor([[stoi["<S>"]]]).to(DEVICE)
        name = ""

        hidden = None

        for _ in range(20):
            out, hidden = model(x, hidden)
            probs = torch.softmax(out[0,-1], dim=0)
            idx = torch.multinomial(probs,1).item()

            ch = itos[idx]
            if ch == "<E>":
                break

            name += ch
            x = torch.tensor([[idx]]).to(DEVICE)

        results.append(name)

    return results


# =========================
# METRICS
# =========================
def novelty(gen):
    train_set = set(names)
    new = [n for n in gen if n not in train_set]
    return len(new)/len(gen)

def diversity(gen):
    return len(set(gen))/len(gen)


# =========================
# FAILURE ANALYSIS
# =========================
def analyze(gen):
    short = [n for n in gen if len(n)<3]
    novowel = [n for n in gen if not any(v in n for v in "aeiou")]
    repeat = [n for n in gen if len(set(n))<3]

    print("Short:", len(short))
    print("No vowel:", len(novowel))
    print("Repeating:", len(repeat))


# =========================
# RUN EVERYTHING
# =========================
models = {
    "RNN": VanillaRNN(vocab_size),
    "BiLSTM": BiLSTM(vocab_size),
    "Attention": RNNAttn(vocab_size)
}

results = {}

CKPT_DIR = Path("checkpoints")
RES_DIR = Path("results")

CKPT_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

name_map = {
    "RNN": "vanilla_rnn.pt",
    "BiLSTM": "bilstm.pt",
    "Attention": "rnn_attn.pt"
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}")
    model = train(model)

    # ===== SAVE MODEL =====
    save_path = CKPT_DIR / name_map[name]
    torch.save(model.state_dict(), save_path)
    print(f"{name} model saved at {save_path}")

    # ===== GENERATE NAMES =====
    gen = generate(model, 100)

    # ===== SAVE GENERATED NAMES =====
    out_name_map = {
        "RNN": "names_vanilla_rnn.txt",
        "BiLSTM": "names_bilstm.txt",
        "Attention": "names_rnn_attn.txt"
    }
    out_file = RES_DIR / out_name_map[name]
    with open(out_file, "w") as f:
        f.write("\n".join(gen))
    print(f"Saved generated names to {out_file}")

    # ===== PRINT METRICS =====
    print(f"\n{name} Samples:", gen[:10])
    print("Novelty:", novelty(gen))
    print("Diversity:", diversity(gen))

    analyze(gen)

    results[name] = gen

# =========================
# PARAMETERS REPORT
# =========================
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print("\nMODEL PARAMETERS:")
for name, model in models.items():
    print(name, count_params(model))