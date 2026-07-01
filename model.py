import torch
import torch.nn as nn
import torch.nn.functional as F


# Shape names used in this file:
# batch_size = how many text examples we process at once
# seq_len    = how many tokens are in each example
# n_embd     = the vector size for each token, also called the embedding size


class CausalSelfAttention(nn.Module):
    """Self-attention where each token can only look at itself and past tokens."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = n_head
        self.head_size = n_embd // n_head

        # These layers turn each token vector into query, key, and value vectors.
        self.key = nn.Linear(n_embd, n_embd, bias=False)
        self.query = nn.Linear(n_embd, n_embd, bias=False)
        self.value = nn.Linear(n_embd, n_embd, bias=False)

        # After attention, mix the heads back together.
        self.proj = nn.Linear(n_embd, n_embd)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # A lower-triangle mask. It blocks attention to future tokens.
        # register_buffer keeps it with the model, but it is not a trainable weight.
        causal_mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("tril", causal_mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, n_embd = x.shape

        # Start shape:
        # x is (batch_size, seq_len, n_embd)
        #
        # After the linear layers:
        # query/key/value are still (batch_size, seq_len, n_embd)
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)

        # Split n_embd into multiple smaller attention heads.
        # New shape: (batch_size, n_head, seq_len, head_size)
        query = query.view(batch_size, seq_len, self.n_head, self.head_size)
        key = key.view(batch_size, seq_len, self.n_head, self.head_size)
        value = value.view(batch_size, seq_len, self.n_head, self.head_size)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # Compare every query token with every key token.
        # attention_scores shape: (batch_size, n_head, seq_len, seq_len)
        attention_scores = query @ key.transpose(-2, -1)
        attention_scores = attention_scores * (self.head_size**-0.5)

        # Hide future tokens by putting -infinity where attention is not allowed.
        mask = self.tril[:seq_len, :seq_len] == 0
        attention_scores = attention_scores.masked_fill(mask, float("-inf"))

        # Convert scores into probabilities. Each row adds up to 1.
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.attn_dropout(attention_weights)

        # Weighted sum of the value vectors.
        out = attention_weights @ value

        # Put all heads back next to each other:
        # (batch_size, n_head, seq_len, head_size)
        # -> (batch_size, seq_len, n_embd)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, n_embd)

        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):
    """A small neural network applied to each token separately."""

    def __init__(self, n_embd: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            # Grow the vector, add non-linearity, then shrink it back.
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """One Transformer block: attention, then feed-forward network."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The "+ x" parts are residual connections.
        # They let the model keep old information while adding new information.
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """A tiny GPT-style language model."""

    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int = 128,
        n_head: int = 4,
        n_layer: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.block_size = block_size

        # Convert token IDs into vectors.
        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        # Give the model a learned vector for each position in the sequence.
        self.position_embedding = nn.Embedding(block_size, n_embd)

        # Stack several Transformer blocks.
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )

        self.ln_f = nn.LayerNorm(n_embd)

        # Convert final token vectors into scores for every possible next token.
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # idx contains token IDs, shape: (batch_size, seq_len)
        batch_size, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block size {self.block_size}")

        # token_emb shape: (batch_size, seq_len, n_embd)
        token_emb = self.token_embedding(idx)

        # positions is [0, 1, 2, ..., seq_len - 1]
        positions = torch.arange(seq_len, device=idx.device)
        position_emb = self.position_embedding(positions)

        # Add token meaning and token position together.
        x = token_emb + position_emb

        x = self.blocks(x)
        x = self.ln_f(x)

        # logits shape: (batch_size, seq_len, vocab_size)
        # For each token position, logits are scores for the next token.
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Cross entropy wants 2D logits and 1D targets.
            logits_flat = logits.view(batch_size * seq_len, -1)
            targets_flat = targets.view(batch_size * seq_len)
            loss = F.cross_entropy(logits_flat, targets_flat)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be greater than 0")

        for _ in range(max_new_tokens):
            # If the text is too long, only keep the newest block_size tokens.
            context = idx[:, -self.block_size :]

            logits, _ = self(context)

            # Only use the prediction from the last token.
            next_token_logits = logits[:, -1, :] / temperature

            if top_k is not None:
                # Keep only the top_k most likely choices.
                choices_to_keep = min(top_k, next_token_logits.size(-1))
                values, _ = torch.topk(next_token_logits, choices_to_keep)
                next_token_logits[next_token_logits < values[:, [-1]]] = float("-inf")

            probabilities = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

            # Add the new token to the end of the sequence.
            idx = torch.cat((idx, next_token), dim=1)

        return idx


def count_parameters(model: nn.Module) -> int:
    """Count how many trainable numbers are inside the model."""

    return sum(param.numel() for param in model.parameters() if param.requires_grad)
