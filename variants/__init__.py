"""variants: dense 모델(model.py의 MiniGPT)을 기준으로 한 네 가지 변형: MoE, Looped, MoLT-KV, U-MoLT.

두 가지 질문으로 나뉩니다.
  - 한 층 안에서 파라미터를 얼마나 쓰는가   : Dense(전부) / MoE(라우터가 고른 expert만)
  - 층 묶음을 어떻게 반복하는가             : Looped / MoLT-KV / U-MoLT

MoLT 계열은 논문 코드 저장소(hustvl/MoLT)의 구현 안내를 따라 교육용으로 줄인 것입니다.
RoPE, RMSNorm, GQA, SwiGLU 대신 이 저장소의 학습형 위치 임베딩, LayerNorm, GELU를 그대로 쓰고,
모든 인코더 층을 MoLA 층으로 둡니다(원 구현은 MoLA 층과 일반 self-attention 층을 섞습니다).
MoLT-R은 구현하지 않았습니다.
"""
import torch
from model import Config, MiniGPT
from .looped import LoopedGPT
from .moe import MoEGPT
from .molt import MoLTGPT
from .umolt import UMoLT

ARCHS = {'dense': MiniGPT, 'moe': MoEGPT, 'looped': LoopedGPT, 'molt': MoLTGPT, 'umolt': UMoLT}


def build_model(arch, config):
    if arch not in ARCHS:
        raise ValueError(f'알 수 없는 구조입니다: {arch}. 선택지: {sorted(ARCHS)}')
    return ARCHS[arch](config)


def check():
    """네 구조 모두: 미래 토큰 누출 없음, logits 크기, 유한한 기울기, context를 넘는 생성."""
    for arch in ('moe', 'looped', 'molt', 'umolt'):
        torch.manual_seed(7)
        model = build_model(arch, Config(20, context=16, dim=32, heads=4, layers=2)).eval()
        x = torch.randint(20, (2, 12))
        changed = x.clone()
        changed[:, 6:] = (changed[:, 6:] + 1) % 20
        a, _ = model(x)
        b, _ = model(changed)
        assert a.shape == (2, 12, 20)
        assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5), f'{arch}: 미래 토큰 정보 누출'
        _, loss = model.train()(x[:, :-1], x[:, 1:])
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert torch.isfinite(loss) and grads and all(torch.isfinite(g).all() for g in grads)
        if arch != 'moe':  # MoE는 한 번도 선택되지 않은 expert에 기울기가 없을 수 있습니다.
            assert len(grads) == len(list(model.parameters())), f'{arch}: 학습되지 않는 파라미터'
        assert 'generate' in vars(type(model))  # 구조마다 자기 생성 루프를 가집니다.
        assert model.generate(x[:1], 7, temperature=0).shape == (1, 19)
        if isinstance(model, MoLTGPT):
            for hybrid in (False, True):
                assert model.generate_mol(x[:1], 7, temperature=0, hybrid=hybrid).shape == (1, 19)
            # MoL-Hybrid의 프롬프트 처리는 병렬 통과와 같은 logits에서 출발해야 합니다.
            last, state = model.prefill(x, hybrid=True)
            assert torch.allclose(last, model(x)[0][:, -1], atol=1e-5) and state['pos'] == 12
        if arch == 'moe':
            model.eval()(x)
            assert sum(model.blocks[0].ffn.last_load) == x.numel() * model.config.active_experts
    print('PASS: MoE, Looped, MoLT-KV, U-MoLT (causal mask, logits shape, finite gradients, generation, MoL decoding)')
