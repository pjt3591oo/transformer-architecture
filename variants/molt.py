"""MoLT-KV (Mixture-of-Loops Transformer): 루프 사이에 residual 대신 key/value(메모리 KV)를 넘깁니다."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model import MiniGPT
from .common import cross_entropy, embed, merge_heads, pick, split_heads

'''
위치 t, 층 l, 루프 r의 query가 한 번의 Softmax로 함께 읽는 것 (MoLA)

  ① 깊이 슬롯   현재 루프에서 같은 위치 t의 0..l층이 만든 로컬 KV   → 자기 자신은 여기로 들어옵니다.
  ② 시퀀스 KV   앞선 위치 j < t 만 (자기 위치는 보지 않음)
        루프 1      : 이 층의 로컬 KV
        루프 2 이상 : 직전 루프 출력 z^(r-1)에서 이 층의 memory_kv로 만든 메모리 KV

루프마다 토큰 임베딩에서 다시 시작합니다. 같은 위치의 직전 루프 출력에 기대지 않으므로
생성할 때 새 토큰은 스택을 한 번만 통과해도 됩니다(MoL decoding).
'''


class MoLA(nn.Module):
    def __init__(self, c):
        super().__init__()
        if c.dim % c.heads:
            raise ValueError('dim은 heads로 나누어 떨어져야 합니다.')
        self.heads = c.heads
        self.head_dim = c.dim // c.heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.local_kv = nn.Linear(c.dim, 2 * c.dim, bias=False)   # 층 입력 → 로컬 K, V
        self.memory_kv = nn.Linear(c.dim, 2 * c.dim, bias=False)  # 직전 루프 출력 → 메모리 K, V (층마다 따로)
        self.proj = nn.Linear(c.dim, c.dim, bias=False)
        # 대각선을 뺀 하삼각: 자기 위치를 제외한 앞 위치만 봅니다.
        self.register_buffer('strict', torch.tril(torch.ones(c.context, c.context, dtype=torch.bool), diagonal=-1))

    def kv(self, layer, x):
        k, v = layer(x).chunk(2, dim=-1)
        return split_heads(k, self.heads), split_heads(v, self.heads)

    def forward(self, x, bank, memory=None, cache=None):
        """bank: 현재 루프의 아래층들이 쌓은 로컬 KV 목록(이 층이 자기 것을 추가합니다).
        memory: 직전 루프의 정규화된 출력 z. 첫 루프에서는 None.
        cache: MoL decoding에서 앞선 위치들이 남긴 메모리 KV. 주어지면 x는 한 위치입니다."""
        length = x.size(1)
        q = split_heads(self.q(x), self.heads)                               # [B, H, T, d]
        local = self.kv(self.local_kv, x)
        bank.append(local)
        depth_k = torch.stack([k for k, _ in bank], dim=3)                   # [B, H, T, 슬롯, d]
        depth_v = torch.stack([v for _, v in bank], dim=3)
        depth_scores = (q.unsqueeze(3) @ depth_k.transpose(-2, -1)).squeeze(3)  # [B, H, T, 슬롯]

        if cache is not None:
            seq_k, seq_v = cache                                             # 전부 앞선 위치이므로 마스크가 필요 없습니다.
            seq_scores = q @ seq_k.transpose(-2, -1)
        else:
            seq_k, seq_v = local if memory is None else self.kv(self.memory_kv, memory)
            seq_scores = (q @ seq_k.transpose(-2, -1)).masked_fill(~self.strict[:length, :length], float('-inf'))

        # 시퀀스 KV와 깊이 슬롯을 이어 붙여 Softmax를 한 번만 계산합니다. 게이트나 혼합 가중치는 없습니다.
        scores = torch.cat((seq_scores, depth_scores), dim=-1) / math.sqrt(self.head_dim)
        seq_w, depth_w = F.softmax(scores, dim=-1).split((seq_scores.size(-1), depth_scores.size(-1)), dim=-1)
        mixed = seq_w @ seq_v + (depth_w.unsqueeze(-1) * depth_v).sum(dim=3)
        return self.proj(merge_heads(mixed))


class MoLTBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.LayerNorm(c.dim)
        self.attention = MoLA(c)
        self.norm2 = nn.LayerNorm(c.dim)
        self.ffn = nn.Sequential(nn.Linear(c.dim, c.dim * 4), nn.GELU(),
                                 nn.Linear(c.dim * 4, c.dim), nn.Dropout(c.dropout))

    def forward(self, x, bank, memory=None, cache=None):
        x = x + self.attention(self.norm1(x), bank, memory, cache)
        return x + self.ffn(self.norm2(x))


class MoLTGPT(MiniGPT):
    def __init__(self, c):
        super().__init__(c)
        if c.loops < 1:
            raise ValueError('loops는 1 이상이어야 합니다.')
        self.blocks = nn.ModuleList(MoLTBlock(c) for _ in range(c.layers))
        self.apply(self._init)

    def run_loops(self, ids):
        """루프마다 (정규화 전 출력, 정규화된 출력 z)를 차례로 내놓습니다."""
        start, z = embed(self, ids), None
        for _ in range(self.config.loops):
            x, bank = start, []          # 임베딩에서 다시 시작하고 깊이 슬롯을 비웁니다.
            for block in self.blocks:
                x = block(x, bank, z)
            z = self.norm(x)
            yield x, z
            # 다음 루프는 z를 주어진 메모리로만 읽습니다. 기울기는 루프를 거슬러 흐르지 않습니다.
            z = z.detach()

    def predict(self, raw, z, cache=None):
        """루프 출력에서 logits를 만듭니다. 두 번째 반환값은 U-MoLT 디코더의 KV 캐시 자리입니다."""
        return self.lm_head(z), None

    def forward(self, ids, targets=None):
        # 학습: 모든 루프 출력에 다음 토큰 loss를 걸고 뒤 루프일수록 크게 반영합니다(2루프면 (1·L1 + 2·L2)/3).
        # 평가와 생성: 마지막 루프만 사용합니다.
        every = self.training and targets is not None
        losses = []
        for number, (raw, z) in enumerate(self.run_loops(ids), start=1):
            if every or number == self.config.loops:
                logits, _ = self.predict(raw, z)
                if targets is not None:
                    losses.append((number, cross_entropy(logits, targets)))
        loss = sum(w * l for w, l in losses) / sum(w for w, _ in losses) if losses else None
        return logits, loss

    # ----- Fixed-loop decoding: 토큰 하나당 스택을 loops번 통과 -----
    @torch.no_grad()
    def generate(self, ids, count=120, temperature=0.7, top_k=20):
        """학습할 때와 같은 방식으로 생성합니다. 토큰마다 최근 context를 loops번 통과시키고 마지막 루프의 출력을 씁니다.
        토큰마다 한 번만 통과하는 방식은 아래 generate_mol입니다."""
        self.eval()
        for _ in range(count):
            # forward가 루프 1 → 메모리 KV → 루프 2 … 를 매번 처음부터 다시 계산합니다.
            logits, _ = self(ids[:, -self.config.context:])
            nxt = pick(logits[:, -1, :], temperature, top_k)  # 마지막 위치의 점수로 다음 토큰 선택
            ids = torch.cat((ids, nxt), dim=1)
        return ids

    # ----- MoL decoding: 토큰 하나당 스택을 한 번만 통과 -----
    def memory_caches(self, z):
        return [block.attention.kv(block.attention.memory_kv, z) for block in self.blocks]

    def step(self, token, state):
        """새 토큰 하나[B, 1]를 한 번 통과시키고, 그 출력으로 만든 메모리 KV를 캐시에 덧붙입니다.
        메모리는 통과가 끝난 뒤에 기록하므로 같은 위치의 되먹임이 없습니다."""
        x, bank = embed(self, token, state['pos']), []
        for block, cache in zip(self.blocks, state['enc']):
            x = block(x, bank, cache=cache)
        z = self.norm(x)
        logits, dec = self.predict(x, z, state['dec'])
        enc = [(torch.cat((ck, k), dim=2), torch.cat((cv, v), dim=2))
               for (ck, cv), (k, v) in zip(state['enc'], self.memory_caches(z))]
        return logits[:, -1], {'pos': state['pos'] + 1, 'enc': enc, 'dec': dec}

    def prefill(self, ids, hybrid):
        """프롬프트를 캐시에 넣고 마지막 위치의 logits를 돌려줍니다.
        hybrid=False (MoL)       : 프롬프트도 한 토큰씩 통과시킵니다.
        hybrid=True  (MoL-Hybrid): 프롬프트는 loops번의 병렬 통과로 처리하고 마지막 루프의 z로 캐시를 만듭니다."""
        if hybrid:
            for raw, z in self.run_loops(ids):
                pass
            logits, dec = self.predict(raw, z)
            return logits[:, -1], {'pos': ids.size(1), 'enc': self.memory_caches(z), 'dec': dec}
        attention = self.blocks[0].attention
        empty = torch.zeros(ids.size(0), attention.heads, 0, attention.head_dim, device=ids.device)
        state = {'pos': 0, 'enc': [(empty, empty) for _ in self.blocks], 'dec': None}
        for index in range(ids.size(1)):
            logits, state = self.step(ids[:, index:index + 1], state)
        return logits, state

    @torch.no_grad()
    def generate_mol(self, ids, count=120, temperature=0.7, top_k=20, hybrid=False):
        """generate()와 달리 토큰마다 한 번만 통과하고, 앞선 위치가 남긴 메모리 KV 캐시를 읽습니다.
        두 방식의 출력은 정확히 같지 않습니다. MoL에서는 캐시된 메모리가 곧 직전 루프 역할을 합니다."""
        self.eval()
        context = self.config.context
        logits, state = self.prefill(ids[:, -context:], hybrid)
        for _ in range(count):
            nxt = pick(logits, temperature, top_k)
            ids = torch.cat((ids, nxt), dim=1)
            if state['pos'] == context:
                # 학습형 위치 임베딩은 context까지만 있으므로, 창이 차면 뒤쪽 절반으로 캐시를 다시 만듭니다.
                logits, state = self.prefill(ids[:, -max(1, context // 2):], hybrid)
            else:
                logits, state = self.step(nxt, state)
        return ids
