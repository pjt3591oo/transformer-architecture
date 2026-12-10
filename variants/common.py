"""변형 구조들이 함께 쓰는 작은 도구: 임베딩, loss, 다음 토큰 선택, 헤드 나누기/합치기."""
import torch
from torch.nn import functional as F


def embed(model, ids, start=0):
    length = ids.size(1)
    if not 1 <= length or start + length > model.config.context:
        raise ValueError('입력 길이는 1 이상 context 이하여야 합니다.')
    positions = torch.arange(start, start + length, device=ids.device)
    return model.token_embedding(ids) + model.position_embedding(positions)


def cross_entropy(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def pick(logits, temperature, top_k):
    """마지막 위치의 logits [B, vocab]에서 다음 토큰 ID를 고릅니다. MiniGPT.generate와 같은 규칙입니다."""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k > 0:
        cutoff = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, float('-inf'))
    return torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)


def split_heads(t, heads):
    batch, length, _ = t.shape
    return t.view(batch, length, heads, -1).transpose(1, 2)  # [B, H, T, D/H]


def merge_heads(t):
    batch, _, length, _ = t.shape
    return t.transpose(1, 2).contiguous().view(batch, length, -1)  # [B, T, D]
