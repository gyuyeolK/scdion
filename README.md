# SC-Dion vs Muon: Wall-Clock 검증 실험

A100 40GB × 4 (PCIe) 환경에서 SC-Dion이 Muon을 wall-clock 측면에서 이길 수 있는지 측정합니다.

## 🔍 환경 특이점

**PCIe (NVLink 없음)** 환경은 Dion2/SC-Dion에 **잠재적으로 유리**합니다:
- NVLink: GPU 간 통신 ~300-600 GB/s
- PCIe 3.0 x16: 11.7 GB/s (5-50배 느림)
- → FSDP optimizer-state 통신이 wall-clock 병목이 될 가능성 큼
- → Dion2의 통신량 $\alpha$배 감소가 **NVLink 환경보다 더 큰 wall-clock 이득**으로 변환될 수 있음

이 부분이 실험의 주요 잠재 호재입니다.

## 빠른 시작

```bash
unzip scdion_experiment.zip
cd scdion_experiment
pip install -r requirements.txt

# Phase 1: 모델 진단 (single-GPU, ~5분)
bash launch_phase1.sh   # 기본 SmolLM2-1.7B

# Phase 2: 학습 비교 (4-GPU FSDP, 각 ~수시간)
bash launch_phase2.sh muon
bash launch_phase2.sh dion2_uniform
bash launch_phase2.sh sc_dion

# 분석
python analysis/analyze_results.py runs/muon_a0.5 runs/dion2_uniform_a0.5 runs/sc_dion_a0.5
```

## 권장 진행 순서

### Step 1: 1.7B 진단 (10분)
```bash
bash launch_phase1.sh
```
**DECISION GUIDE 결과로 다음 분기**:
- pass rate ≥ 50% → Step 2A (1.7B 학습)
- pass rate 20~50% → Step 2A + 2B 둘 다
- pass rate < 20% → Step 2B (다른 모델 시도)

### Step 2A: 1.7B 학습 비교 (~1일)
```bash
bash launch_phase2.sh muon
ALPHA=0.5 bash launch_phase2.sh dion2_uniform
ALPHA=0.5 bash launch_phase2.sh sc_dion
python analysis/analyze_results.py runs/*/
```

### Step 2B: 더 큰/다른 모델 시도
```bash
# 더 큰 dense (3B)
MODEL=meta-llama/Llama-3.2-3B bash launch_phase1.sh

# MoE (sparse activation, SC-Dion 가설에 유리할 수 있음)
MODEL=Qwen/Qwen1.5-MoE-A2.7B bash launch_phase1.sh

# 7B (메모리 빠듯, 학습은 시도하지 말 것 — 진단만)
MODEL=Qwen/Qwen2.5-7B bash launch_phase1.sh
```

## 측정되는 핵심 지표

### Phase 1 (진단)
- `row_norm_spread`: 행 노름 분산 (논문 spread; 22× = NanoGPT-50M에서 측정)
- `stable_rank`: 그래디언트의 effective rank (작을수록 SC-Dion 유리)
- 증명서 `ĉ_t = √ω(1-τ) - τ`: 다양한 (k, α) 조합에 대해
- **통과율 (pass rate)**: 가장 중요한 결과

### Phase 2 (학습)
- Validation loss curve, target loss 도달 step
- **ρ_fb, ρ_opt, ρ_other**: wall-clock identity의 핵심 입력
- 옵티마이저 step time (ms)
- SC-Dion: 학습 도중 증명서 통과율 (시간에 따른 변화)

### Phase 3 (분석)
- **$T_D/T_M$**: 같은 loss 도달 step 비율
- **Wall-clock ratio**: 같은 loss 도달 시간 비율
- 옵티마이저별 verdict

## 옵티마이저 비교

| 이름 | 행 선택 | NS 적용 | 통신량 (FSDP) |
|---|---|---|---|
| `muon` | 없음 | 전체 | 100% |
| `dion2_uniform` | 균등 무작위 | α 부분행렬 | α배 |
| `sc_dion` | greedy log-det | α 부분 (or 폴백) | α배 |
| `adamw` | N/A | N/A | 100% |

## 결과 해석 시나리오

### 시나리오 A: 모두 wall-clock 비슷
- 원인: $\rho_{\text{opt}}$가 작음, 또는 SC-Dion 폴백 비율 높음
- 가치: 논문의 F4 진단이 1.7B에도 적용됨을 검증 (falsifiable prediction 확인)

### 시나리오 B: Dion2-uniform이 통신 측면에서 이김
- **PCIe 환경에서 가장 그럴듯한 시나리오**
- α=0.5에서 FSDP all-gather 통신 절반 → wall-clock 이득
- 가치: 논문의 systems 분석 검증 (Prop 3.2)

### 시나리오 C: SC-Dion이 이김 (대박)
- 증명서 통과율 ≥ 30%
- 통과 layer에서 α² 절감 + 통신 α배 절감 두 효과 결합
- 가치: 논문의 main claim 검증

### 시나리오 D: SC-Dion이 Muon보다 느림
- 증명서 평가 오버헤드 > NS 절감
- 대처: `--refresh_period` 늘리거나(예: 20), `--subspace_rank` 줄이기

## 환경 변수

각 launch script에서 override 가능:

```bash
# Phase 1
MODEL=meta-llama/Llama-3.2-3B \
SEQ_LEN=1024 \
BATCH_SIZE=1 \
bash launch_phase1.sh

# Phase 2
MAX_STEPS=3000 \
ALPHA=0.25 \
LR=1e-3 \
bash launch_phase2.sh sc_dion
```

## 알려진 한계

1. **LR 튜닝**: 본 코드는 Muon 기본값(2e-3)을 모든 옵티마이저에 사용.
   엄밀한 비교를 위해서는 각각 LR sweep 권장.

2. **짧은 학습**: 2k step은 의미 있는 수렴 비교에는 부족할 수 있음.
   여유 있으면 `MAX_STEPS=5000+` 권장.

3. **시드 1개**: noise 측면에서 `SEED=1 TAG=muon_s1` 등으로 3개 시드 반복 권장.

4. **벤치마크 vs 실제 학습**: Phase 2는 짧은 사전학습이라 downstream 평가까지 못함.
   loss curve만 가지고 비교.

## 트러블슈팅

### CUDA OOM
```bash
# Phase 1
SEQ_LEN=512 BATCH_SIZE=1 bash launch_phase1.sh

# Phase 2
BATCH_SIZE=1 GRAD_ACCUM=2 bash launch_phase2.sh muon
```

### Sanity test 먼저 (코드 무결성 확인)
```bash
python scripts/sanity_test.py
# SC-Dion이 합성 문제에서 α² 절감을 보이면 코드는 정상
```

### Phase 2 첫 step부터 NaN
- LR이 너무 크면 발생. `LR=1e-3` 시도
- 또는 bf16 → fp32: `--dtype float32`

## 파일 구조

```
scdion_experiment/
├── README.md
├── requirements.txt
├── launch_phase1.sh
├── launch_phase2.sh
├── optimizers/
│   ├── newton_schulz.py
│   ├── muon.py
│   ├── dion2.py
│   └── sc_dion.py
├── scripts/
│   ├── phase1_diagnose.py
│   ├── phase2_train.py
│   └── sanity_test.py
└── analysis/
    └── analyze_results.py
```
