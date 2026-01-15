import numpy as np

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def layer_norm(x, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)

def one_hot(x, vocab):
    out = np.zeros((x.shape[0], x.shape[1], vocab))
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            out[i, j, x[i, j]] = 1.0
    return out



class SelfAttention:
    def __init__(self, d_model):
        self.Wq = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.Wk = np.random.randn(d_model, d_model) / np.sqrt(d_model)
        self.Wv = np.random.randn(d_model, d_model) / np.sqrt(d_model)

    def forward(self, x):
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv

        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(x.shape[-1])
        weights = softmax(scores, axis=-1)
        return weights @ V
        
class FeedForward:
    def __init__(self, d_model, d_hidden):
        self.W1 = np.random.randn(d_model, d_hidden) / np.sqrt(d_model)
        self.b1 = np.zeros(d_hidden)
        self.W2 = np.random.randn(d_hidden, d_model) / np.sqrt(d_hidden)
        self.b2 = np.zeros(d_model)

    def forward(self, x):
        h = np.maximum(0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2




class TransformerBlock:
    def __init__(self, d_model, d_hidden):
        self.attn = SelfAttention(d_model)
        self.ff = FeedForward(d_model, d_hidden)

    def forward(self, x):
        x = layer_norm(x + self.attn.forward(x))
        x = layer_norm(x + self.ff.forward(x))
        return x


class Transformer:
    def __init__(self, vocab, seq_len, d_model=32, d_hidden=64):
        self.vocab = vocab
        self.seq_len = seq_len
        self.d_model = d_model

        self.token_embed = np.random.randn(vocab, d_model) / np.sqrt(d_model)
        self.pos_embed = np.random.randn(seq_len, d_model) / np.sqrt(d_model)

        self.block = TransformerBlock(d_model, d_hidden)

        self.Wo = np.random.randn(d_model, vocab) / np.sqrt(d_model)
        self.bo = np.zeros(vocab)

    def forward(self, x):
        B, L = x.shape
        h = self.token_embed[x] + self.pos_embed[np.newaxis, :, :]
        h = self.block.forward(h)
        logits = h @ self.Wo + self.bo
        return logits
        

def generate_batch(batch_size, seq_len, vocab):
    x = np.random.randint(0, vocab, size=(batch_size, seq_len))
    y = np.sort(x, axis=1)
    return x, y
    
def cross_entropy(logits, targets):
    probs = softmax(logits, axis=-1)
    loss = 0.0
    B, L = targets.shape
    for i in range(B):
        for j in range(L):
            loss -= np.log(probs[i, j, targets[i, j]] + 1e-9)
    return loss / (B * L)




def train(model, steps=100000, lr=0.1):
    for step in range(steps):
        x, y = generate_batch(16, model.seq_len, model.vocab)
        logits = model.forward(x)
        loss = cross_entropy(logits, y)

        # Gradient on output projection only (toy training)
        probs = softmax(logits, axis=-1)
        grad = probs
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                grad[i, j, y[i, j]] -= 1

        grad /= (x.shape[0] * x.shape[1])

        dWo = np.zeros_like(model.Wo)
        dbo = grad.sum(axis=(0, 1))

        h = model.token_embed[x] + model.pos_embed[np.newaxis, :, :]
        h = model.block.forward(h)

        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                dWo += np.outer(h[i, j], grad[i, j])

        model.Wo -= lr * dWo
        model.bo -= lr * dbo

        if step % 50 == 0:
            print(f"step {step} | loss {loss:.4f}")


model = Transformer(vocab=10, seq_len=5)
train(model)


