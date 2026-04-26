# PITT Dataset Feature Extraction

This directory contains scripts for extracting meaningful linguistic and discourse features from the PITT Cookie Theft picture description transcripts for Alzheimer's Disease (AD) vs. Cognitively Normal (CN) classification.

## Overview

The PITT dataset consists of transcripts where participants describe the Cookie Theft picture. Each utterance is annotated with topic and cluster information in the format:
```
S01: utterance text / topic_name/cluster_code
```

For example:
```
S01: the scene is in the kitchen. / room_layout_furniture/C7
S02: the mother is wiping dishes / mother_dishes_sink/C3
```

## Cluster Codes

- **C1**: Boy getting cookies from cabinet
- **C2**: Girl helping/watching
- **C3**: Mother doing dishes at sink
- **C4**: Water overflowing/spilling
- **C5**: Counter items and dishes
- **C6**: Window, curtains, outside view
- **C7**: Room layout and furniture
- **C8**: Meta-discourse (uncertainty, corrections, retrieval difficulties)

## Files

- `extract_features.py` - Main feature extraction script
- `prepare_train_val.py` - Train/validation split utility
- `topic_lookup.json` - Topic-to-cluster mapping (reference)
- `FEATURES_DOCUMENTATION.md` - Detailed feature descriptions and rationale

## Quick Start

### 1. Extract Features

Extract features from all PITT transcripts:

```bash
cd /root/dementia_detection/alzh_detector_pitt/data_preapre

python extract_features.py \
    --data_dir /home1/irteam/users/pjh/PITT \
    --output pitt_features.csv
```

**Output**: `pitt_features.csv` with 552 samples (243 CN, 309 AD) and 42 features

### 2. Create Train/Validation Split

Split the features into training and validation sets:

```bash
python prepare_train_val.py \
    --input pitt_features.csv \
    --train_features train_features.csv \
    --val_features val_features.csv \
    --test_size 0.2 \
    --random_seed 42
```

**Optional**: Create dummy speech embeddings for testing:

```bash
python prepare_train_val.py \
    --input pitt_features.csv \
    --train_features train_features.csv \
    --val_features val_features.csv \
    --create_dummy_embeddings \
    --embedding_dim 768
```

This will create:
- `train_features.csv` - Training features
- `val_features.csv` - Validation features
- `train_speech_emb.npy` - Training speech embeddings (dummy/random)
- `val_speech_emb.npy` - Validation speech embeddings (dummy/random)

### 3. Train Model

Once features are prepared:

```bash
cd /root/dementia_detection/alzh_detector_pitt
python train.py
```

## Extracted Features (42 total)

### 1. Cluster Distribution (16 features)
- Ratio and count for each of 8 clusters (C1-C8)

### 2. Content Coverage (4 features)
- `unique_topics_count`: Number of distinct topics
- `unique_clusters_count`: Number of distinct clusters
- `key_clusters_covered`: Coverage of C1-C4 (key scene elements)
- `key_clusters_ratio`: Proportion of key clusters covered

### 3. Discourse Coherence (8 features)
- `topic_switches`, `cluster_switches`: Topic/cluster transitions
- `topic_switch_rate`, `cluster_switch_rate`: Normalized switch rates
- `avg_topic_span`, `avg_cluster_span`: Average consecutive same-topic length
- `topic_repetition_rate`, `cluster_repetition_rate`: Returning to previous topics

### 4. Meta-discourse (6 features)
- `meta_discourse_ratio`, `meta_discourse_count`: Overall meta-discourse
- `uncertainty_count`: Expressions of uncertainty
- `self_correction_count`: Self-corrections
- `retrieval_difficulty_count`: Word-finding difficulties
- `off_topic_count`: Off-topic utterances

### 5. Linguistic Complexity (6 features)
- `total_utterances`: Number of utterances
- `avg_utterance_length`: Mean words per utterance
- `std_utterance_length`: Utterance length variability
- `total_words`: Total word count
- `lexical_diversity`: Type-token ratio
- `unique_words`: Unique word count

### 6. Information-Theoretic (2 features)
- `topic_entropy`: Topic distribution entropy
- `cluster_entropy`: Cluster distribution entropy

## Expected Discriminative Features

Based on dementia literature, the most discriminative features are expected to be:

**High predictive value:**
1. `meta_discourse_ratio` ↑ in AD
2. `key_clusters_ratio` ↓ in AD (missing scene elements)
3. `lexical_diversity` ↓ in AD
4. `topic_switch_rate` ↑ in AD (fragmented discourse)
5. `cluster_entropy` ↓ in AD (less diverse)

**Moderate predictive value:**
- Cluster distribution ratios
- `avg_topic_span` ↓ in AD
- `total_utterances` may be ↓ in AD

## Command Line Arguments

### extract_features.py
- `--data_dir`: Path to PITT data directory (default: `/home1/irteam/users/pjh/PITT`)
- `--output`: Output CSV file (default: `pitt_features.csv`)
- `--topic_lookup`: Path to topic_lookup.json (default: `topic_lookup.json`)

### prepare_train_val.py
- `--input`: Input features CSV (required)
- `--train_features`: Training features output (default: `train_features.csv`)
- `--val_features`: Validation features output (default: `val_features.csv`)
- `--test_size`: Validation proportion (default: 0.2)
- `--random_seed`: Random seed (default: 42)
- `--create_dummy_embeddings`: Create dummy speech embeddings flag
- `--embedding_dim`: Embedding dimension (default: 768)

## Integration with Speech Embeddings

The SimpleDNN model expects both:
1. **Speech embeddings** (from audio) - Extract using Wav2Vec2, HuBERT, or similar
2. **Features** (from text) - This extraction pipeline

To extract real speech embeddings:
```python
# Pseudo-code - implement based on your audio data
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import torch

model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

# For each audio file
audio = load_audio(file_path)
inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
with torch.no_grad():
    embeddings = model(**inputs).last_hidden_state.mean(dim=1)
# Save embeddings[0].numpy()
```

## Dataset Statistics

- **Total samples**: 552
- **Control (CN)**: 243 samples
- **Dementia (AD)**: 309 samples
- **Features per sample**: 42
- **Train/Val split**: 80/20 (stratified by label)

## Citation

Features designed based on established dementia assessment literature:
- Cookie Theft task (Boston Diagnostic Aphasia Examination)
- Information content and efficiency in AD discourse
- Lexical diversity and syntactic complexity in dementia
- Meta-discourse markers in cognitive decline

## Notes

⚠️ **Important**: 
- The dummy speech embeddings are random vectors for testing only
- Replace with actual speech embeddings extracted from audio for real classification
- Current model expects `speech_dim=768` (Wav2Vec2 base size)

For detailed feature descriptions and clinical rationale, see `FEATURES_DOCUMENTATION.md`.


