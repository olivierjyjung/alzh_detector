# AD/CN Classification using Discourse Features

Alzheimer's Disease (AD) vs. Cognitively Normal (CN) classification based on Cookie Theft picture description transcripts from the PITT dataset.

## Overview

This project implements a Simple DNN classifier that combines:
1. **Speech embeddings** (from audio, e.g., Wav2Vec2)
2. **Discourse features** (extracted from annotated transcripts)

The PITT dataset contains transcripts where participants describe the Cookie Theft picture, with each utterance annotated with topic and cluster information.

## Key Results from Feature Analysis

### Top Discriminative Features (p < 0.001)

**CN > AD (Cognitively Normal performs better):**
- `cluster_entropy` (d=0.639) - CN shows more diverse topic coverage
- `topic_entropy` (d=0.639) - CN has richer discourse patterns
- `unique_clusters_count` (d=0.603) - CN covers more scene elements
- `key_clusters_ratio` (d=0.500) - CN identifies more key scene elements
- `std_utterance_length` (d=0.395) - CN has more varied utterance structure
- `window_curtains_outside` coverage (d=0.601) - CN notices peripheral details

**AD > CN (AD patients show more):**
- `boy_cabinet_cookies_ratio` (d=-0.379) - AD focuses disproportionately on central action
- `topic_repetition_rate` (d=-0.223) - AD returns to same topics more
- `meta_discourse_ratio` (d=-0.211) - AD shows more uncertainty markers

### Clinical Insights

✅ **Validated expected patterns:**
- Lower content diversity in AD (entropy measures)
- Reduced scene coverage in AD (key_clusters_ratio)
- More repetitive discourse in AD

⚠️ **Unexpected findings:**
- `lexical_diversity` not significant (p=0.86) - may need different metric
- `total_utterances` not significant - quantity vs. quality
- AD actually shows slightly MORE meta-discourse markers (possibly task-awareness)

## Dataset Statistics

- **Total samples**: 552 transcripts
- **Control (CN)**: 243 samples (44%)
- **Dementia (AD)**: 309 samples (56%)
- **Significant features**: 22/42 (p < 0.05)
- **Strong effect size**: 8 features with |Cohen's d| > 0.4

## Quick Start

### 1. Extract Features

```bash
cd /root/dementia_detection/alzh_detector_pitt/data_preapre

# Extract all features from PITT transcripts
conda activate fs
python extract_features.py \
    --data_dir /home1/irteam/users/pjh/PITT \
    --output pitt_features.csv
```

**Output**: 552 samples × 42 features

### 2. Analyze Features

```bash
# Analyze discriminative patterns
python analyze_features.py --input pitt_features.csv --top_k 20
```

**Output**: 
- Feature analysis report (console)
- `feature_analysis_results.csv` (detailed statistics)

### 3. Prepare Training Data

```bash
# Split into train/val and create dummy embeddings
python prepare_train_val.py \
    --input pitt_features.csv \
    --create_dummy_embeddings
```

**Output**:
- `train_features.csv` (441 samples)
- `val_features.csv` (111 samples)
- `train_speech_emb.npy` (441 × 768)
- `val_speech_emb.npy` (111 × 768)

### 4. Train Model

```bash
cd /root/dementia_detection/alzh_detector_pitt
conda activate fs
python train.py
```

## Feature Categories (42 features)

### 1. Cluster Distribution (16 features)
Ratio and count for each semantic cluster (C1-C8)
- **C1**: Boy getting cookies - **AD focuses more** (d=-0.379)
- **C2**: Girl helping - **CN mentions more** (d=0.288)
- **C6**: Window/outside - **CN notices more** (d=0.601)
- **C8**: Meta-discourse - **AD slightly more** (d=-0.211)

### 2. Content Coverage (4 features) ⭐ **Highly Discriminative**
- `unique_topics_count` (d=0.603) ***
- `unique_clusters_count` (d=0.603) ***
- `key_clusters_covered` (d=0.500) ***
- `key_clusters_ratio` (d=0.500) ***

### 3. Discourse Coherence (8 features)
- `topic_repetition_rate` (d=-0.223) * - AD returns to topics
- `cluster_repetition_rate` (d=-0.223) *
- Switch rates, span lengths

### 4. Meta-discourse (6 features)
- `meta_discourse_ratio` (d=-0.211) * - AD shows more uncertainty
- `uncertainty_count`, `self_correction_count`, etc.

### 5. Linguistic Complexity (6 features) ⭐ **Highly Discriminative**
- `std_utterance_length` (d=0.395) *** - CN more varied
- `avg_utterance_length` (d=0.312) *** - CN longer utterances
- `unique_words` (d=0.308) *** - CN richer vocabulary

### 6. Information-Theoretic (2 features) ⭐ **Most Discriminative**
- `topic_entropy` (d=0.639) *** - CN much more diverse
- `cluster_entropy` (d=0.639) *** - CN better coverage

## Model Architecture

```python
SimpleDNN(
    speech_dim=768,      # Wav2Vec2 embeddings
    feature_dim=42,      # Extracted discourse features
    hidden_dim=256
)
```

**Input**: Speech embedding (768) + Features (42) = 810-dim vector  
**Output**: Binary classification (CN=0, AD=1)

## Files Structure

```
alzh_detector_pitt/
├── README.md                          # This file
├── requirements.txt                   # Dependencies
├── model.py                          # SimpleDNN architecture
├── dataset.py                        # PyTorch dataset loader
├── train.py                          # Training script
└── data_preapre/
    ├── README.md                     # Detailed feature extraction guide
    ├── FEATURES_DOCUMENTATION.md     # Clinical rationale for features
    ├── topic_lookup.json             # Topic-cluster mapping
    ├── extract_features.py           # Main feature extraction
    ├── analyze_features.py           # Statistical analysis
    ├── prepare_train_val.py          # Train/val splitting
    ├── pitt_features.csv             # Extracted features (552 samples)
    ├── feature_analysis_results.csv  # Detailed statistics
    ├── train_features.csv            # Training set
    ├── val_features.csv              # Validation set
    ├── train_speech_emb.npy          # Training embeddings
    └── val_speech_emb.npy            # Validation embeddings
```

## Dependencies

```bash
pip install torch numpy pandas scikit-learn scipy tqdm
# or
conda activate fs  # (has all dependencies)
```

## Next Steps

### Replace Dummy Speech Embeddings with Real Audio Features

The current implementation uses random dummy embeddings. For real classification:

```python
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import torch
import torchaudio

# Load model
model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

# Extract embeddings
audio, sr = torchaudio.load("audio_file.wav")
if sr != 16000:
    audio = torchaudio.functional.resample(audio, sr, 16000)

inputs = processor(audio.squeeze().numpy(), 
                   sampling_rate=16000, 
                   return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    # Use mean pooling over time
    embedding = outputs.last_hidden_state.mean(dim=1)[0].numpy()
```

### Improve Feature Engineering

Based on analysis results:
1. ✅ Entropy features are highly discriminative - keep these
2. ✅ Content coverage features work well - keep these
3. ⚠️ Lexical diversity not significant - try different metrics (MTLD, VOCD)
4. ⚠️ Consider adding:
   - Pause patterns (from audio timestamps)
   - Grammatical complexity (dependency parsing)
   - Error rates (incomplete sentences)

## Citation

If you use this code or features, please cite the PITT Corpus:

```
Becker, J. T., Boller, F., Lopez, O. L., Saxton, J., & McGonigle, K. L. (1994).
The natural history of Alzheimer's disease: Description of study cohort and
accuracy of diagnosis. Archives of Neurology, 51(6), 585-594.
```

## Feature Design References

- Cookie Theft task: Boston Diagnostic Aphasia Examination
- Information content in AD discourse: Croisile et al. (1996)
- Lexical diversity in dementia: MacWhinney et al. (2010)
- Meta-discourse markers: Ahmed et al. (2013)

---

**Note**: The feature extraction approach demonstrates that discourse-level features from picture descriptions can effectively discriminate between AD and CN, with entropy and content coverage being the strongest predictors.
