# 알츠하이머 분류 모델 튜토리얼

> PITT 데이터셋 기반 언어학적 특징을 활용한 AD/CN 분류 시스템

## 📋 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [머신러닝 기초 개념](#2-머신러닝-기초-개념)
3. [데이터 및 특징](#3-데이터-및-특징)
4. [모델 아키텍처](#4-모델-아키텍처)
5. [데이터 로딩](#5-데이터-로딩)
6. [학습 파이프라인](#6-학습-파이프라인)
7. [하이퍼파라미터 튜닝](#7-하이퍼파라미터-튜닝)
8. [실전 사용법](#8-실전-사용법)

---

## 1. 프로젝트 개요

### 1.1 목적

PITT Cookie Theft 그림 묘사 과제의 트랜스크립트에서 **언어학적/담화적 특징**을 추출하여 알츠하이머 질환(AD)과 정상(CN)을 분류하는 딥러닝 모델.

**핵심 차별점:**
- 음성 임베딩 **사용하지 않음**
- 순수 언어학적 특징만 활용 (42개)
- 가벼운 2-layer DNN
- Attention 메커니즘 옵션

### 1.2 프로젝트 구조

```
alzh_detector_pitt/
├── data_preapre/
│   ├── extract_features.py       # 특징 추출
│   ├── prepare_train_val.py      # train/val 분할
│   ├── train_features.csv        # 학습 데이터 (442 samples, 42 features)
│   ├── val_features.csv          # 검증 데이터 (110 samples, 42 features)
│   └── FEATURES_DOCUMENTATION.md # 특징 상세 설명
│
├── model.py                      # 모델 정의 (SimpleDNN, AttentionDNN)
├── dataset.py                    # 데이터 로더
├── train.py                      # 학습 스크립트
├── hp_tune.py                    # 하이퍼파라미터 튜닝
└── experiments/                  # 학습 결과 저장
```

---

## 2. 머신러닝 기초 개념

### 2.1 머신러닝이란?

머신러닝은 **데이터에서 패턴을 찾아 학습**하는 방법입니다. 이 프로젝트에서는:
- **입력**: 42개 언어학적 특징 (예: 평균 발화 길이, 주제 전환 횟수 등)
- **출력**: AD(알츠하이머) 또는 CN(정상) 분류
- **학습**: 442개의 예제로부터 "어떤 특징 패턴이 AD를 나타내는지" 자동으로 학습

**전통적 프로그래밍 vs 머신러닝:**
```python
# 전통적 프로그래밍 (규칙 기반)
if meta_discourse_ratio > 0.3 and lexical_diversity < 0.6:
    return "AD"
else:
    return "CN"

# 머신러닝 (데이터 기반)
model.fit(features, labels)  # 데이터로부터 패턴 자동 학습
prediction = model.predict(new_features)
```

### 2.2 Train/Validation/Test 분할

**왜 데이터를 나누나요?**

머신러닝 모델은 "시험 문제"를 외울 수 있기 때문에, 학습하지 않은 새로운 데이터로 평가해야 합니다.

```
전체 데이터 (552개)
    ↓
┌─────────────────────────────────────────────────┐
│  Train (442개, 80%)                              │  모델 학습용
│  - 모델이 패턴을 학습하는 데 사용                   │
│  - "교과서를 읽고 공부하는 단계"                    │
└─────────────────────────────────────────────────┘
                    +
┌─────────────────────────────────────────────────┐
│  Validation (110개, 20%)                         │  모델 평가 및 조정용
│  - 학습 중 모델 성능을 확인                        │
│  - 하이퍼파라미터 튜닝                            │
│  - "모의고사를 보는 단계"                          │
└─────────────────────────────────────────────────┘
                    +
┌─────────────────────────────────────────────────┐
│  Test (별도 확보 필요)                            │  최종 성능 평가
│  - 최종 모델의 실제 성능 측정                      │
│  - "실전 시험을 보는 단계"                         │
└─────────────────────────────────────────────────┘
```

**이 프로젝트에서:**
- Train: 442개 (80%) - `train_features.csv`
- Validation: 110개 (20%) - `val_features.csv`
- Test: 별도로 확보 필요 (또는 validation을 test로 사용)

**Stratified Split (계층화 분할):**
```python
# 클래스 비율을 유지하며 분할
# 전체: CN(243) vs AD(309) ≈ 44:56
# Train: CN(194) vs AD(248) ≈ 44:56  ✓
# Val: CN(49) vs AD(61) ≈ 44:56      ✓
```

### 2.3 Overfitting vs Underfitting

**Underfitting (과소적합):**
- 모델이 너무 단순해서 데이터의 패턴을 제대로 학습하지 못함
- **증상**: Train 성능도 낮고, Validation 성능도 낮음
- **예시**: 
  ```
  Train Accuracy: 60%, Val Accuracy: 58%
  → 모델이 너무 단순함
  ```

**Good Fit (적절한 학습):**
- 모델이 데이터의 패턴을 잘 학습하고 새 데이터에도 일반화
- **증상**: Train과 Validation 성능이 비슷하고 둘 다 높음
- **예시**:
  ```
  Train Accuracy: 78%, Val Accuracy: 75%
  → 좋은 모델! (약간의 차이는 정상)
  ```

**Overfitting (과적합):**
- 모델이 Train 데이터를 "암기"해서 새 데이터에는 잘 작동하지 않음
- **증상**: Train 성능은 높은데 Validation 성능은 낮음
- **예시**:
  ```
  Train Accuracy: 95%, Val Accuracy: 65%
  → 과적합! Train 데이터만 외움
  ```

**시각화:**
```
성능
 │
 │     ╱────── Train (과적합 시 계속 상승)
 │    ╱
 │   ╱
 │  ╱  ╱─── Validation (과적합 시 하락)
 │ ╱  ╱
 │╱__╱
 └────────────────────> 학습 진행 (Epochs)
      ↑
   이 지점에서 멈춰야 함 (Early Stopping)
```

**과적합 방지 기법 (이 프로젝트에서 사용):**

1. **Dropout (0.3 = 30%)**
   ```python
   nn.Dropout(0.3)
   # 학습 시 랜덤하게 30% 뉴런을 끔
   # → 모델이 특정 뉴런에 의존하지 않게 함
   ```

2. **Weight Decay (L2 정규화)**
   ```python
   optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
   # 가중치가 너무 커지는 것을 방지
   ```

3. **Early Stopping**
   ```python
   # Validation F1이 40 에폭 동안 개선 없으면 학습 중단
   if patience_counter >= 40:
       break
   ```

### 2.4 왜 이 모델을 선택했나?

**SimpleDNN / AttentionDNN을 선택한 이유:**

1. **데이터 크기가 작음 (552개)**
   - 큰 모델 (ResNet, Transformer 등)은 과적합 위험
   - 간단한 2-3 layer DNN이 적합

2. **특징이 이미 추출됨 (42개)**
   - 원본 음성/텍스트가 아닌 이미 계산된 특징값
   - 복잡한 CNN/RNN 불필요
   - 간단한 Fully Connected Layer로 충분

3. **해석 가능성**
   - AttentionDNN: 어떤 특징이 중요한지 확인 가능
   - 의료 분야에서 중요한 요소

4. **빠른 학습**
   - 파라미터 수: 약 5,000~20,000개 (매우 적음)
   - CPU에서도 10분 내 학습 가능
   - 빠른 실험 및 튜닝

**다른 모델과 비교:**

| 모델 | 파라미터 수 | 장점 | 단점 | 이 프로젝트 적합성 |
|------|------------|------|------|-------------------|
| SimpleDNN | ~10K | 빠름, 단순 | 표현력 제한 | ✓ 적합 (데이터 작음) |
| AttentionDNN | ~20K | 해석 가능, 특징 선택 | 약간 느림 | ✓✓ 매우 적합 |
| Random Forest | N/A | 해석 가능 | 딥러닝 아님 | △ 대안 가능 |
| LSTM/GRU | ~100K | 시퀀스 데이터 | 시퀀스 없음 | ✗ 부적합 |
| Transformer | ~1M+ | 강력 | 과적합, 느림 | ✗ 부적합 (데이터 부족) |

### 2.5 Learning Rate (학습률)이란?

**Learning Rate (LR)**: 모델이 한 번에 얼마나 크게 변화할지 결정하는 값

**비유: 산 내려가기**
```
목표: 가장 낮은 지점(최소 Loss) 찾기

LR이 너무 큼 (1e-2):
    ↓
  ╱─╲     큰 보폭으로 뛰어다님
 ╱   ╲    → 최저점을 지나쳐버림
╱_____╲   → Loss가 발산하거나 진동

LR이 적당함 (1e-3 ~ 5e-4):
    ↓
   ╱╲      적절한 보폭으로 걷기
  ╱  ╲     → 안정적으로 최저점 도달
 ╱____╲   → 좋은 수렴

LR이 너무 작음 (1e-5):
    ↓
    │      매우 작은 보폭
    │      → 목표 도달까지 너무 오래 걸림
    ╲____  → 학습이 거의 진행 안 됨
```

**이 프로젝트의 LR 선택:**
- **시작 LR**: 5e-4 ~ 1e-3
  - 너무 크지도 작지도 않은 안전한 값
- **LR Scheduling**: ReduceLROnPlateau
  - Validation F1이 20 에폭 동안 개선 없으면 LR을 절반으로 줄임
  - 예: 1e-3 → 5e-4 → 2.5e-4 → ...
  - 초반엔 빠르게 학습, 후반엔 미세 조정

**실제 코드:**
```python
optimizer = Adam(model.parameters(), lr=1e-3)  # 시작 LR

scheduler = ReduceLROnPlateau(
    optimizer, 
    mode='max',      # F1 maximize
    factor=0.5,      # LR을 절반으로
    patience=20      # 20 에폭 기다림
)

# 매 에폭마다
scheduler.step(val_f1)  # F1 개선 없으면 자동으로 LR 감소
```

### 2.6 Batch Size란?

**Batch Size**: 한 번에 몇 개의 샘플을 사용해서 모델을 업데이트할지

**전체 데이터 처리 과정:**
```
Train 데이터 (442개)
    ↓
Batch Size = 32로 나눔
    ↓
┌────┬────┬────┬─────────┬────┐
│ 32 │ 32 │ 32 │   ...   │ 26 │  총 14개 배치
└────┴────┴────┴─────────┴────┘
  1    2    3              14

한 Epoch = 14번의 모델 업데이트
```

**Batch Size에 따른 차이:**

**작은 Batch (16):**
- **장점**:
  - 업데이트가 자주 일어남 (442/16 = 28번)
  - Noise가 많아 정규화 효과 (과적합 방지)
  - 메모리 적게 사용
- **단점**:
  - 학습 불안정 (Loss가 튀김)
  - 느림 (배치 개수가 많음)
  
**중간 Batch (32):** ✓ **권장**
- 안정성과 속도의 균형
- 대부분의 경우 좋은 선택

**큰 Batch (64, 128):**
- **장점**:
  - 학습 안정적 (Loss 부드럽게 감소)
  - 빠름 (배치 개수 적음)
  - GPU 활용도 높음
- **단점**:
  - 정규화 효과 감소 (과적합 위험)
  - 메모리 많이 사용
  - 일반화 성능 떨어질 수 있음

**시각화:**
```
Loss
 │
 │  Batch Size = 16 (불안정하지만 더 낮게 수렴)
 │   ╱╲╱╲
 │  ╱  ╲ ╲╱╲___
 │ ╱    ╲╱
 │╱
 │
 │  Batch Size = 64 (안정적이지만 조금 높게 수렴)
 │   ╱────
 │  ╱
 │ ╱
 │╱
 └────────────────────> Iterations
```

**이 프로젝트의 Batch Size 선택:**
- **32**: 데이터 크기(442)를 고려한 적절한 값
  - 14번 업데이트/에폭
  - 안정적인 학습
  - 메모리 부담 적음

### 2.7 전체 학습 흐름 정리

```
Step 1: 초기화
├─ 모델 생성 (랜덤 가중치)
├─ Optimizer 설정 (Adam, LR=1e-3)
└─ Loss function 설정 (CrossEntropyLoss)

Step 2: 학습 시작 (Epoch 1~100)
    ├─ For each batch in train_loader:
    │   ├─ Forward: 예측 계산
    │   ├─ Loss 계산: 예측 vs 실제 라벨
    │   ├─ Backward: 그래디언트 계산
    │   └─ Update: 가중치 업데이트
    │
    ├─ Validation 평가
    │   ├─ Train 데이터로 학습한 모델
    │   └─ Validation 데이터로 성능 측정
    │
    ├─ Best model 저장
    │   └─ If Val F1 > 이전 best:
    │       └─ 모델 체크포인트 저장
    │
    └─ Early Stopping 체크
        └─ 40 에폭 개선 없으면 중단

Step 3: 최종 평가
└─ Best model 로드 → Test 데이터 평가
```

**한 Epoch의 상세 과정:**
```python
# === Epoch 1 ===

# 1. Train Phase (model.train())
for batch in train_loader:  # 14개 배치
    features, labels = batch  # (32, 42), (32,)
    
    # Forward
    outputs = model(features)  # (32, 2) - [CN 점수, AD 점수]
    
    # Loss
    loss = criterion(outputs, labels)  # 예측과 실제의 차이
    # 예: Loss = 0.6234
    
    # Backward
    loss.backward()  # 각 가중치의 그래디언트 계산
    
    # Update
    optimizer.step()  # 가중치 = 가중치 - LR * 그래디언트
    optimizer.zero_grad()  # 그래디언트 초기화

# → Train Loss: 0.6234 (14개 배치 평균)

# 2. Validation Phase (model.eval())
for batch in val_loader:  # 4개 배치
    features, labels = batch
    outputs = model(features)
    predictions = outputs.argmax(dim=1)  # 0 or 1
    # 그래디언트 계산 안 함 (with torch.no_grad())

# → Val Accuracy: 0.6364, Val F1: 0.6210

# 3. Scheduling
scheduler.step(val_f1)  # F1 기반으로 LR 조정

# 4. Save if best
if val_f1 > best_f1:  # 0.6210 > 0 (첫 에폭)
    save_model()  # best_model.pt 저장
    best_f1 = 0.6210
```

**왜 이런 과정이 필요한가?**
- **배치 단위 학습**: 메모리 효율, 정규화 효과
- **Validation 평가**: 과적합 방지, 일반화 성능 확인
- **Best model 저장**: 가장 좋은 시점의 모델 보존
- **Early stopping**: 불필요한 학습 방지, 시간 절약

---

## 3. 데이터 및 특징

### 3.1 데이터셋 통계

- **총 샘플**: 552개 (train: 442, val: 110)
- **클래스**: CN (243개), AD (309개) - 약간 불균형
- **특징 개수**: 42개 (언어학적/담화적 특징)
- **입력 형식**: CSV (각 행 = 한 샘플)

### 3.2 특징 카테고리 (간단 요약)

```python
# data_preapre/extract_features.py의 PITTFeatureExtractor가 추출

# 1. Cluster Distribution (16개)
#    - 8개 클러스터(C1-C8)별 ratio, count
#    - C1: 소년/쿠키, C3: 엄마/설거지, C4: 물 넘침, C8: 메타 담화

# 2. Content Coverage (4개)
#    - unique_topics_count, key_clusters_covered 등
#    - 핵심 장면 요소 언급 여부

# 3. Discourse Coherence (8개)
#    - topic_switches, topic_switch_rate 등
#    - 담화 일관성 및 topic 전환 패턴

# 4. Meta-discourse (6개)
#    - uncertainty_count, self_correction_count 등
#    - 불확실성, 자기수정 표현

# 5. Linguistic Complexity (6개)
#    - avg_utterance_length, lexical_diversity 등
#    - 언어적 복잡도 및 어휘 다양성

# 6. Information-Theoretic (2개)
#    - topic_entropy, cluster_entropy
#    - 정보 엔트로피
```

**CSV 형식:**
```csv
file_id,cluster_C1_ratio,cluster_C1_count,...,lexical_diversity,topic_entropy,label
001-0,0.15,3,...,0.72,2.34,cn
002-1,0.08,2,...,0.58,1.89,ad
```

**주요 판별 특징 (예상):**
- `meta_discourse_ratio` ↑ AD에서 높음
- `key_clusters_ratio` ↓ AD에서 낮음 (장면 요소 누락)
- `lexical_diversity` ↓ AD에서 낮음
- `topic_switch_rate` ↑ AD에서 높음 (파편화된 담화)

---

## 4. 모델 아키텍처

### 4.1 SimpleDNN

**구조:**
```python
Input (42 features)
  ↓
Linear(42 → hidden_dim)    # 기본 128 or 256
  ↓
ReLU()
  ↓
Dropout(0.3)
  ↓
Linear(hidden_dim → 2)     # [CN 점수, AD 점수]
  ↓
CrossEntropyLoss
```

**코드 분석:**

```python
class SimpleDNN(nn.Module):
    def __init__(self, speech_dim, feature_dim, hidden_dim=128):
        super().__init__()
        self.speech_dim = speech_dim
        # speech_dim은 0 (안 씀), feature_dim=42
        input_dim = speech_dim + feature_dim  # 0 + 42 = 42
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),   # 42 → 128/256
            nn.ReLU(),
            nn.Dropout(0.3),                    # 과적합 방지
            nn.Linear(hidden_dim, 2)            # 이진 분류
        )
    
    def forward(self, speech_emb, features):
        if self.speech_dim > 0 and speech_emb is not None:
            x = torch.cat([speech_emb, features], dim=-1)
        else:
            x = features  # 우리는 이 경로 사용
        return self.layers(x)  # (batch_size, 2)
```

**특징:**
- 파라미터 수: 약 42×128 + 128×2 = 5,632개 (매우 가벼움)
- Dropout 0.3: 30% 뉴런을 랜덤하게 끄기
- 2-layer 구조로 빠른 학습

### 4.2 AttentionDNN (추천)

**구조:**
```python
Input (42 features)
  ↓
Attention Layer (feature importance 학습)
  ↓ attention_weights (42,)
Weighted Features = features * attention_weights
  ↓
Linear(42 → hidden_dim)
  ↓
ReLU() → Dropout(0.3)
  ↓
Linear(hidden_dim → hidden_dim//2)
  ↓
ReLU() → Dropout(0.2)
  ↓
Linear(hidden_dim//2 → 2)
```

**코드 분석:**

```python
class AttentionDNN(nn.Module):
    def __init__(self, speech_dim, feature_dim, hidden_dim=128):
        super().__init__()
        self.speech_dim = speech_dim
        self.feature_dim = feature_dim  # 42
        
        # Attention mechanism: 어떤 특징이 중요한지 자동 학습
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),  # 42 → 42
            nn.Tanh(),
            nn.Linear(feature_dim, feature_dim),  # 42 → 42
            nn.Softmax(dim=1)  # 각 특징별 중요도 (합=1)
        )
        
        # Classifier: 3-layer (SimpleDNN보다 깊음)
        input_dim = speech_dim + feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),          # 42 → 128
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),    # 128 → 64
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, 2)              # 64 → 2
        )
    
    def forward(self, speech_emb, features):
        # Step 1: Attention weights 계산
        attention_weights = self.attention(features)  # (batch, 42)
        
        # Step 2: 특징에 가중치 적용 (element-wise 곱)
        weighted_features = features * attention_weights
        
        # Step 3: 분류
        if self.speech_dim > 0 and speech_emb is not None:
            x = torch.cat([speech_emb, weighted_features], dim=-1)
        else:
            x = weighted_features
        
        return self.classifier(x)
    
    def get_attention_weights(self, features):
        """해석 가능성: 어떤 특징이 중요한지 확인"""
        with torch.no_grad():
            attention_weights = self.attention(features)
        return attention_weights
```

**AttentionDNN의 장점:**
1. **자동 특징 선택**: 중요한 특징에 더 높은 가중치
2. **해석 가능성**: `get_attention_weights()`로 어떤 특징이 중요한지 확인
3. **더 깊은 네트워크**: 3-layer로 복잡한 패턴 학습 가능

**Attention 작동 원리:**
```python
# 예시: 배치 1개, 특징 3개
features = [0.5, 0.2, 0.8]  # 원본 특징

# Attention이 학습한 가중치
attention_weights = [0.6, 0.1, 0.3]  # 합=1

# 가중 특징
weighted_features = [0.5*0.6, 0.2*0.1, 0.8*0.3]
                  = [0.3, 0.02, 0.24]

# → 첫 번째 특징이 가장 중요하다고 모델이 학습함
```

---

## 5. 데이터 로딩

### 5.1 ADDataset 클래스

**코드 분석:**

```python
class ADDataset(Dataset):
    def __init__(self, speech_emb_path, csv_path, label_col='label'):
        # Speech embedding (None으로 넘김 - 안 씀)
        if speech_emb_path is not None:
            self.speech_embeddings = np.load(speech_emb_path)
        else:
            self.speech_embeddings = None
        
        # CSV 로드
        df = pd.read_csv(csv_path)
        
        # 라벨 변환: 'ad' → 1, 'cn' → 0
        labels = df[label_col].values
        self.labels = np.array([1 if label == 'ad' else 0 for label in labels])
        
        # 특징 추출 (file_id, label 제외한 42개 컬럼)
        drop_cols = ['file_id', label_col]
        self.features = df.drop(columns=drop_cols).values.astype(np.float32)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        if self.speech_embeddings is not None:
            speech_emb = torch.FloatTensor(self.speech_embeddings[idx])
        else:
            speech_emb = None
        
        features = torch.FloatTensor(self.features[idx])  # (42,)
        label = torch.LongTensor([self.labels[idx]])[0]   # 스칼라
        
        # Speech embedding 없으면 features, label만 리턴
        if self.speech_embeddings is not None:
            return speech_emb, features, label
        else:
            return features, label  # 우리가 사용하는 방식
```

**사용 예시:**

```python
from torch.utils.data import DataLoader

# 데이터셋 생성 (speech_emb_path=None)
train_dataset = ADDataset(
    speech_emb_path=None,
    csv_path='data_preapre/train_features.csv'
)

# 데이터 확인
print(f"Features shape: {train_dataset.features.shape}")  # (442, 42)
print(f"Labels shape: {train_dataset.labels.shape}")      # (442,)
print(f"Label distribution: CN={sum(train_dataset.labels==0)}, AD={sum(train_dataset.labels==1)}")

# 샘플 1개 확인
features, label = train_dataset[0]
print(f"Sample features: {features.shape}")  # torch.Size([42])
print(f"Sample label: {label}")              # 0 or 1

# DataLoader 생성
train_loader = DataLoader(
    train_dataset, 
    batch_size=32, 
    shuffle=True  # 학습 시 섞기
)

# 배치 확인
for features_batch, labels_batch in train_loader:
    print(f"Batch features: {features_batch.shape}")  # (32, 42)
    print(f"Batch labels: {labels_batch.shape}")      # (32,)
    break
```

### 5.2 데이터 전처리

특징들이 이미 normalize되지 않은 상태로 저장되어 있음. 필요시 StandardScaler 적용:

```python
from sklearn.preprocessing import StandardScaler

# Train에서 fit
scaler = StandardScaler()
train_features_scaled = scaler.fit_transform(train_dataset.features)

# Val/Test에서는 transform만
val_features_scaled = scaler.transform(val_dataset.features)
```

**하지만 현재 코드는 정규화 없이 학습** → 학습률 조정으로 커버

---

## 6. 학습 파이프라인

### 6.1 train.py 구조

**전체 흐름:**
```
1. 데이터 로딩 (ADDataset)
2. 모델 생성 (SimpleDNN or AttentionDNN)
3. Optimizer 설정 (Adam + weight decay)
4. Scheduler 설정 (ReduceLROnPlateau)
5. 학습 루프 (epochs)
   - train_epoch(): 한 에폭 학습
   - evaluate(): 검증 성능 평가
   - Best model 저장
   - TensorBoard 로깅
6. Early stopping
7. 최종 결과 출력
```

### 6.2 핵심 함수 분석

#### train_epoch()

```python
def train_epoch(model, loader, optimizer, criterion, device, use_speech_emb=True):
    model.train()  # 학습 모드 (Dropout 활성화)
    total_loss = 0
    
    for batch in loader:
        if use_speech_emb:
            speech_emb, features, labels = batch
            speech_emb = speech_emb.to(device)
        else:
            features, labels = batch  # 우리 방식
            speech_emb = None
        
        features = features.to(device)
        labels = labels.to(device)
        
        # 1. 그래디언트 초기화
        optimizer.zero_grad()
        
        # 2. Forward pass
        outputs = model(speech_emb, features)  # (batch_size, 2)
        
        # 3. Loss 계산
        loss = criterion(outputs, labels)  # CrossEntropyLoss
        
        # 4. Backward pass
        loss.backward()
        
        # 5. 가중치 업데이트
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)  # 평균 loss
```

**주요 포인트:**
- `model.train()`: Dropout 활성화, BatchNorm 업데이트
- `optimizer.zero_grad()`: 이전 그래디언트 초기화 (필수!)
- `loss.backward()`: 역전파로 그래디언트 계산
- `optimizer.step()`: 가중치 업데이트

#### evaluate()

```python
def evaluate(model, loader, device, use_speech_emb=True):
    model.eval()  # 평가 모드 (Dropout 비활성화)
    all_preds, all_labels = [], []
    
    with torch.no_grad():  # 그래디언트 계산 안 함 (메모리/속도 절약)
        for batch in loader:
            if use_speech_emb:
                speech_emb, features, labels = batch
                speech_emb = speech_emb.to(device)
            else:
                features, labels = batch
                speech_emb = None
            
            features = features.to(device)
            
            # Forward only
            outputs = model(speech_emb, features)  # (batch_size, 2)
            preds = outputs.argmax(dim=1)          # 가장 높은 점수의 클래스
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    # 성능 지표 계산
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return acc, f1, all_labels, all_preds
```

**주요 포인트:**
- `model.eval()`: Dropout 비활성화, BatchNorm frozen
- `torch.no_grad()`: 그래디언트 계산 안 함 (필수!)
- `outputs.argmax(dim=1)`: [0.3, 0.7] → 1 (AD)
- `average='weighted'`: 클래스 불균형 고려 (CN:243, AD:309)

### 6.3 학습 메인 로직

```python
def train(
    train_csv_path,
    val_csv_path,
    learning_rate=1e-3,
    batch_size=32,
    hidden_dim=256,
    epochs=100,
    weight_decay=1e-4,
    use_attention=True,
    save_dir='./experiments'
):
    # 실험 디렉토리 생성
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"lr{learning_rate}_bs{batch_size}_hd{hidden_dim}_{timestamp}"
    exp_dir = Path(save_dir) / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # 로깅 설정 (파일 + 콘솔)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(exp_dir / 'training.log'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=str(exp_dir / 'logs'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 데이터 로딩
    train_dataset = ADDataset(None, train_csv_path)
    val_dataset = ADDataset(None, val_csv_path)
    
    feature_dim = train_dataset.features.shape[1]  # 42
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 모델 선택
    if use_attention:
        model = AttentionDNN(0, feature_dim, hidden_dim=hidden_dim).to(device)
    else:
        model = SimpleDNN(0, feature_dim, hidden_dim=hidden_dim).to(device)
    
    # Optimizer: Adam + L2 정규화
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Learning rate scheduler: validation F1이 향상 안 되면 LR 감소
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='max',          # F1 maximize
        factor=0.5,          # LR을 절반으로
        patience=20,         # 20 에폭 동안 개선 없으면
        min_lr=1e-6          # 최소 LR
    )
    
    # Training loop
    best_f1 = 0
    best_acc = 0
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = 40
    
    for epoch in range(epochs):
        # 학습
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, use_speech_emb=False)
        
        # 검증
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device, use_speech_emb=False)
        
        # Scheduler step
        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]['lr']
        
        # TensorBoard 로깅
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Metrics/val_acc', val_acc, epoch)
        writer.add_scalar('Metrics/val_f1', val_f1, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        
        # Best model 저장
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            
            # 모델 체크포인트 저장
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_f1': best_f1,
                'best_acc': best_acc,
                'config': {
                    'learning_rate': learning_rate,
                    'batch_size': batch_size,
                    'hidden_dim': hidden_dim,
                    'weight_decay': weight_decay,
                }
            }, exp_dir / 'best_model.pt')
            
            logger.info(f"Epoch {epoch+1:3d}/{epochs} - Loss: {train_loss:.4f} - "
                       f"Val Acc: {val_acc:.4f} - Val F1: {val_f1:.4f} - LR: {current_lr:.6f} ✓ Best")
        else:
            patience_counter += 1
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1:3d}/{epochs} - Loss: {train_loss:.4f} - "
                           f"Val Acc: {val_acc:.4f} - Val F1: {val_f1:.4f} - LR: {current_lr:.6f}")
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    writer.close()
    
    # 최종 로그
    logger.info("="*60)
    logger.info(f"Best F1: {best_f1:.4f}, Acc: {best_acc:.4f} at epoch {best_epoch}")
    logger.info(f"Saved to: {exp_dir}/")
    logger.info("="*60)
    
    return best_f1, best_acc, model
```

**핵심 기법:**

1. **Weight Decay (L2 정규화):**
```python
optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
# weight_decay=1e-4 → L2 정규화로 과적합 방지
```

2. **Learning Rate Scheduling:**
```python
scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20)
# Validation F1이 20 에폭 동안 개선 없으면 LR을 절반으로 줄임
```

3. **Early Stopping:**
```python
if patience_counter >= 40:
    break  # 40 에폭 동안 개선 없으면 학습 중단
```

4. **TensorBoard 로깅:**
```bash
# 학습 중 실시간 모니터링
tensorboard --logdir experiments/lr0.001_bs32_hd256_20260113_123456/logs
```

### 6.4 실행 예시

```bash
cd /root/dementia_detection/alzh_detector_pitt

# 기본 학습 (기본 하이퍼파라미터)
python train.py

# 커스텀 하이퍼파라미터
python train.py \
    --lr 0.001 \
    --batch_size 32 \
    --hidden_dim 256 \
    --epochs 100 \
    --weight_decay 1e-4 \
    --use_attention  # AttentionDNN 사용
```

**출력 예시:**
```
============================================================
Training Configuration
  LR: 0.001
  Batch Size: 32
  Hidden Dim: 256
  Weight Decay: 0.0001
  Epochs: 100
  Device: cuda
============================================================

Epoch   1/100 - Loss: 0.6234 - Val Acc: 0.6364 - Val F1: 0.6210 - LR: 0.001000 ✓ Best
Epoch   2/100 - Loss: 0.5678 - Val Acc: 0.6818 - Val F1: 0.6750 - LR: 0.001000 ✓ Best
Epoch   3/100 - Loss: 0.5234 - Val Acc: 0.7091 - Val F1: 0.7020 - LR: 0.001000 ✓ Best
...
Epoch  45/100 - Loss: 0.3012 - Val Acc: 0.7545 - Val F1: 0.7498 - LR: 0.000500 ✓ Best
Early stopping at epoch 85

============================================================
Best F1: 0.7498, Acc: 0.7545 at epoch 45
Saved to: experiments/lr0.001_bs32_hd256_20260113_123456/
  - best_model.pt
  - training.log
  - logs/ (TensorBoard)
============================================================
```

---

## 7. 하이퍼파라미터 튜닝

### 7.1 Random Search (hp_tune.py)

**전략:**
- Learning rate, batch size, hidden dim을 랜덤하게 샘플링
- 각 조합마다 전체 학습 실행
- Best F1 기준으로 최적 조합 선택

**코드 구조:**

```python
def random_search(num_trials=10, save_dir='./experiments'):
    # Search space
    lr_choices = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    batch_size_choices = [16, 32, 64]
    hidden_dim_choices = [128, 256]
    
    results = []
    best_f1 = 0
    best_config = None
    
    for i in range(num_trials):
        # 랜덤 샘플링
        lr = random.choice(lr_choices)
        bs = random.choice(batch_size_choices)
        hd = random.choice(hidden_dim_choices)
        
        print(f"\n[Trial {i+1}/{num_trials}]")
        print(f"LR: {lr}, BS: {bs}, HD: {hd}")
        
        # 학습 실행
        f1, acc, _ = train(
            train_csv_path='data_preapre/train_features.csv',
            val_csv_path='data_preapre/val_features.csv',
            learning_rate=lr,
            batch_size=bs,
            hidden_dim=hd,
            epochs=100,
            weight_decay=1e-4,
            use_attention=True,
            save_dir=save_dir,
            verbose=False  # 로그 최소화
        )
        
        # 결과 저장
        result = {
            'trial': i + 1,
            'lr': lr,
            'batch_size': bs,
            'hidden_dim': hd,
            'f1': float(f1),
            'acc': float(acc)
        }
        results.append(result)
        
        print(f"Result: F1={f1:.4f}, Acc={acc:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_config = result
            print(f"✓ New best!")
    
    # 결과를 JSON으로 저장
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = save_dir / f'hp_search_{timestamp}.json'
    
    summary = {
        'num_trials': num_trials,
        'best_f1': best_f1,
        'best_config': best_config,
        'all_results': results
    }
    
    with open(results_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Top 5 출력
    sorted_results = sorted(results, key=lambda x: x['f1'], reverse=True)[:5]
    print(f"\nTop 5 Trials:")
    for i, r in enumerate(sorted_results, 1):
        print(f"{i}. Trial {r['trial']}: F1={r['f1']:.4f}, "
              f"LR={r['lr']}, BS={r['batch_size']}, HD={r['hidden_dim']}")
    
    return summary
```

### 7.2 실행 및 결과

```bash
# 10번 시도
python hp_tune.py --num_trials 10

# 20번 시도 (더 많은 탐색)
python hp_tune.py --num_trials 20
```

**출력 예시:**
```
============================================================
Hyperparameter Random Search
Trials: 10
============================================================

[Trial 1/10]
LR: 0.001, BS: 32, HD: 128
Result: F1=0.7234, Acc=0.7364
✓ New best!

[Trial 2/10]
LR: 0.005, BS: 16, HD: 256
Result: F1=0.7012, Acc=0.7091

[Trial 3/10]
LR: 0.0005, BS: 32, HD: 256
Result: F1=0.7456, Acc=0.7545
✓ New best!

...

============================================================
Search Completed
============================================================

Best F1: 0.7498
Best Config:
  LR: 0.0005
  Batch Size: 32
  Hidden Dim: 256

Results saved: experiments/hp_search_20260113_122338.json

Top 5 Trials:
1. Trial 8: F1=0.7498, LR=0.0005, BS=32, HD=256
2. Trial 3: F1=0.7456, LR=0.0005, BS=32, HD=256
3. Trial 1: F1=0.7234, LR=0.001, BS=32, HD=128
4. Trial 7: F1=0.7123, LR=0.001, BS=16, HD=128
5. Trial 2: F1=0.7012, LR=0.005, BS=16, HD=256
============================================================
```

**결과 JSON:**
```json
{
  "num_trials": 10,
  "best_f1": 0.7498,
  "best_config": {
    "trial": 8,
    "lr": 0.0005,
    "batch_size": 32,
    "hidden_dim": 256,
    "f1": 0.7498,
    "acc": 0.7545
  },
  "all_results": [...]
}
```

### 7.3 하이퍼파라미터 선택 가이드

**Learning Rate:**
- **너무 높음 (1e-2)**: Loss가 발산하거나 불안정
- **적당함 (5e-4 ~ 1e-3)**: 안정적인 수렴
- **너무 낮음 (1e-5)**: 학습 너무 느림

**Batch Size:**
- **작음 (16)**: 
  - 장점: 정규화 효과 (noise), 메모리 적음
  - 단점: 학습 느림, 불안정
- **중간 (32)**: 균형 잡힌 선택 ✓
- **큼 (64)**: 
  - 장점: 학습 빠름, 안정적
  - 단점: 정규화 효과 감소, 메모리 많이 씀

**Hidden Dim:**
- **작음 (128)**: 빠르지만 표현력 제한
- **중간 (256)**: 충분한 표현력 ✓
- **큼 (512)**: 과적합 위험 (데이터 552개로는 과함)

**실험 결과 (예시):**
- Best: `LR=5e-4, BS=32, HD=256` → F1=0.75
- 이 조합으로 최종 학습 수행

---

## 8. 실전 사용법

### 8.1 전체 워크플로우

```bash
# Step 1: 데이터 준비 (이미 완료되어 있음)
cd /root/dementia_detection/alzh_detector_pitt/data_preapre
ls -lh train_features.csv val_features.csv

# Step 2: 빠른 테스트 (기본 하이퍼파라미터)
cd /root/dementia_detection/alzh_detector_pitt
python train.py --epochs 50

# Step 3: 하이퍼파라미터 튜닝
python hp_tune.py --num_trials 20

# Step 4: 최적 하이퍼파라미터로 최종 학습
python train.py \
    --lr 0.0005 \
    --batch_size 32 \
    --hidden_dim 256 \
    --epochs 100 \
    --use_attention

# Step 5: TensorBoard로 학습 모니터링
tensorboard --logdir experiments/
```

### 8.2 학습 모델 로드 및 평가

```python
import torch
from model import AttentionDNN
from dataset import ADDataset
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

# 1. 체크포인트 로드
checkpoint = torch.load('experiments/lr0.0005_bs32_hd256_20260113_123456/best_model.pt')

# 2. 모델 재구성
model = AttentionDNN(speech_dim=0, feature_dim=42, hidden_dim=256)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

# 3. 검증 데이터 로드
val_dataset = ADDataset(None, 'data_preapre/val_features.csv')
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# 4. 평가
all_preds = []
all_labels = []

with torch.no_grad():
    for features, labels in val_loader:
        features = features.to(device)
        outputs = model(None, features)
        preds = outputs.argmax(dim=1).cpu().numpy()
        
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

# 5. 결과 출력
print(classification_report(all_labels, all_preds, target_names=['CN', 'AD']))
```

**출력:**
```
              precision    recall  f1-score   support

          CN       0.73      0.79      0.76        48
          AD       0.78      0.73      0.75        62

    accuracy                           0.75       110
   macro avg       0.76      0.76      0.76       110
weighted avg       0.76      0.75      0.75       110
```

### 8.3 새로운 데이터 예측

```python
import pandas as pd
import numpy as np

# 1. 새 샘플 특징 추출 (extract_features.py 사용)
# 가정: 새 트랜스크립트에서 특징을 추출했음
new_features = pd.read_csv('new_sample_features.csv')
new_features = new_features.drop(columns=['file_id', 'label']).values.astype(np.float32)

# 2. Tensor 변환
new_features_tensor = torch.FloatTensor(new_features).to(device)

# 3. 예측
model.eval()
with torch.no_grad():
    outputs = model(None, new_features_tensor)
    probs = torch.softmax(outputs, dim=1)  # 확률로 변환
    preds = outputs.argmax(dim=1)
    
    for i, (pred, prob) in enumerate(zip(preds, probs)):
        label_str = 'AD' if pred == 1 else 'CN'
        confidence = prob[pred].item()
        print(f"Sample {i+1}: {label_str} (confidence: {confidence:.2%})")
```

**출력:**
```
Sample 1: AD (confidence: 87.3%)
Sample 2: CN (confidence: 92.1%)
Sample 3: AD (confidence: 65.4%)
```

### 8.4 Attention 가중치 해석

AttentionDNN 사용 시, 어떤 특징이 중요한지 확인:

```python
# 검증 데이터에서 첫 배치 가져오기
features, labels = next(iter(val_loader))
features = features.to(device)

# Attention 가중치 추출
attention_weights = model.get_attention_weights(features)  # (batch_size, 42)

# 평균 가중치 (전체 샘플에 걸쳐)
avg_attention = attention_weights.mean(dim=0).cpu().numpy()  # (42,)

# 특징 이름 로드
feature_names = pd.read_csv('data_preapre/train_features.csv').drop(columns=['file_id', 'label']).columns

# Top 10 중요 특징
top_indices = np.argsort(avg_attention)[-10:][::-1]
print("Top 10 Important Features:")
for i, idx in enumerate(top_indices, 1):
    print(f"{i}. {feature_names[idx]}: {avg_attention[idx]:.4f}")
```

**출력 예시:**
```
Top 10 Important Features:
1. meta_discourse_ratio: 0.0387
2. lexical_diversity: 0.0365
3. key_clusters_ratio: 0.0342
4. topic_switch_rate: 0.0318
5. cluster_entropy: 0.0295
6. uncertainty_count: 0.0287
7. avg_utterance_length: 0.0271
8. cluster_C8_ratio: 0.0265
9. total_utterances: 0.0253
10. avg_topic_span: 0.0241
```

→ 모델이 `meta_discourse_ratio`, `lexical_diversity` 등을 가장 중요하게 봄

---

## 9. 요약

### 9.1 핵심 포인트

1. **데이터**: PITT 트랜스크립트 → 42개 언어학적 특징
2. **모델**: 2~3 layer DNN (SimpleDNN or AttentionDNN)
3. **학습**: Adam + Weight Decay + LR Scheduling + Early Stopping
4. **튜닝**: Random search로 LR, batch size, hidden dim 최적화
5. **평가**: F1 score 기준 (클래스 불균형 고려)

### 9.2 모범 사례

```bash
# 1. 하이퍼파라미터 탐색
python hp_tune.py --num_trials 20

# 2. 최적 설정 확인
cat experiments/hp_search_*.json | grep best_config

# 3. 최종 학습 (최적 하이퍼파라미터 사용)
python train.py \
    --lr 0.0005 \
    --batch_size 32 \
    --hidden_dim 256 \
    --use_attention \
    --epochs 100

# 4. TensorBoard 확인
tensorboard --logdir experiments/

# 5. 모델 평가 및 배포
python -c "
from evaluate import evaluate_model
evaluate_model('experiments/.../best_model.pt', 'data_preapre/val_features.csv')
"
```

### 9.3 추가 개선 방향

1. **특징 엔지니어링**: 더 판별력 있는 특징 추가
2. **모델 앙상블**: 여러 모델 평균으로 안정성 향상
3. **클래스 불균형**: Focal Loss, SMOTE 등 적용
4. **Cross Validation**: K-fold로 더 robust한 평가
5. **Interpretability**: SHAP, LIME 등으로 설명 가능성 추가

---

## 참고 자료

- **PyTorch 공식 문서**: https://pytorch.org/docs/
- **TensorBoard**: https://www.tensorflow.org/tensorboard
- **Attention Mechanism**: https://arxiv.org/abs/1706.03762
- **PITT Dataset**: DementiaBank corpus

---

**마지막 업데이트**: 2026-01-13

