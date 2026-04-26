# PITT Feature Extraction Documentation

## Overview
This document describes the feature extraction strategy for AD/CN classification based on the PITT Cookie Theft picture description task.

## Feature Categories

### 1. Topic/Cluster Distribution Features (16 features)
These features capture how participants distribute their attention across different semantic clusters.

**Rationale**: AD patients may show biased attention patterns, missing critical scene elements or focusing disproportionately on certain aspects.

- `cluster_C1_ratio` through `cluster_C8_ratio`: Proportion of utterances in each cluster
  - C1: Boy getting cookies from cabinet
  - C2: Girl helping/watching
  - C3: Mother doing dishes at sink
  - C4: Water overflowing/spilling
  - C5: Counter items and dishes
  - C6: Window, curtains, outside view
  - C7: Room layout and furniture
  - C8: Meta-discourse (uncertainty, corrections)

- `cluster_C1_count` through `cluster_C8_count`: Raw counts per cluster

- `unique_topics_count`: Number of distinct topics mentioned
- `unique_clusters_count`: Number of distinct clusters covered

- `key_clusters_covered`: How many of the 4 key scene elements (C1-C4) were mentioned
- `key_clusters_ratio`: Proportion of key clusters covered (0-1)

**Clinical Relevance**: AD patients may miss important scene elements (lower key_clusters_covered) or show perseveration (higher ratios in specific clusters).

---

### 2. Discourse Coherence Features (8 features)
These features measure the coherence and organization of the narrative.

**Rationale**: AD patients often show more fragmented discourse with frequent topic switching and reduced coherence.

- `topic_switches`: Number of times the topic changed between consecutive utterances
- `cluster_switches`: Number of times the cluster changed
- `topic_switch_rate`: Topic switches normalized by total utterances
- `cluster_switch_rate`: Cluster switches normalized by total utterances

- `avg_topic_span`: Average number of consecutive utterances on the same topic
- `avg_cluster_span`: Average number of consecutive utterances in the same cluster

- `topic_repetition_rate`: Proportion of utterances returning to previously mentioned topics
- `cluster_repetition_rate`: Proportion of utterances returning to previous clusters

**Clinical Relevance**: 
- Higher switch rates → more fragmented discourse (AD indicator)
- Lower span lengths → difficulty maintaining focus (AD indicator)
- Higher repetition rates → possible perseveration or retrieval difficulties

---

### 3. Meta-discourse Features (6 features)
These features capture uncertainty, self-corrections, and meta-cognitive expressions.

**Rationale**: AD patients show more uncertainty and retrieval difficulties in their speech.

- `meta_discourse_ratio`: Proportion of C8 (meta-discourse) utterances
- `meta_discourse_count`: Raw count of meta-discourse utterances

- `uncertainty_count`: Expressions of uncertainty ("I think", "maybe")
- `self_correction_count`: Self-corrections in speech
- `retrieval_difficulty_count`: Expressions of word-finding difficulty
- `off_topic_count`: Off-topic utterances

**Clinical Relevance**: Higher meta-discourse ratios and uncertainty markers are strongly associated with cognitive decline.

---

### 4. Linguistic Complexity Features (6 features)
These features measure basic linguistic properties and complexity.

**Rationale**: AD patients often show reduced linguistic complexity and vocabulary diversity.

- `total_utterances`: Total number of utterances produced
- `avg_utterance_length`: Average words per utterance
- `std_utterance_length`: Standard deviation of utterance length
- `total_words`: Total word count

- `lexical_diversity`: Type-token ratio (unique words / total words)
- `unique_words`: Count of unique words used

**Clinical Relevance**:
- Lower lexical diversity → reduced vocabulary (AD indicator)
- Shorter utterances → syntactic simplification (AD indicator)
- Fewer total utterances → reduced productivity

---

### 5. Information-Theoretic Features (2 features)
These features measure information content and diversity using entropy.

**Rationale**: AD patients may show reduced information content or more predictable/repetitive patterns.

- `topic_entropy`: Shannon entropy of topic distribution (higher = more diverse)
- `cluster_entropy`: Shannon entropy of cluster distribution

**Clinical Relevance**: Lower entropy suggests more repetitive or constrained discourse patterns typical of AD.

---

## Total Feature Count: ~46 features

## Usage

### Extract features from PITT dataset:
```bash
cd /root/dementia_detection/alzh_detector_pitt/data_preapre
python extract_features.py --data_dir /home1/irteam/users/pjh/PITT --output pitt_features.csv
```

### Command line arguments:
- `--data_dir`: Path to PITT data directory containing control/ and dementia/ subdirectories
- `--output`: Output CSV file path (default: pitt_features.csv)
- `--topic_lookup`: Path to topic_lookup.json (default: topic_lookup.json)

### Output format:
CSV file with columns:
- `file_id`: Filename (e.g., "002-0")
- [All feature columns]
- `label`: 'cn' for control, 'ad' for dementia

## Expected Discriminative Features

Based on dementia literature, we expect the following features to be most discriminative:

**High predictive value (expected):**
1. `meta_discourse_ratio` - Higher in AD
2. `key_clusters_ratio` - Lower in AD (missing scene elements)
3. `lexical_diversity` - Lower in AD
4. `topic_switch_rate` - Higher in AD (fragmented discourse)
5. `cluster_entropy` - Lower in AD (less diverse descriptions)
6. `uncertainty_count` - Higher in AD

**Moderate predictive value:**
- Cluster distribution ratios (C1-C8)
- `avg_topic_span` - Lower in AD
- `total_utterances` - May be lower in AD

## Integration with Existing Model

The SimpleDNN model expects:
1. **Speech embeddings**: Extract separately (e.g., from audio using Wav2Vec2, HuBERT)
2. **Features**: This CSV file provides the feature matrix

The model concatenates both and performs classification:
```python
model = SimpleDNN(speech_dim=768, feature_dim=46, hidden_dim=256)
```

## References

Feature design based on established dementia assessment literature:
- Cookie Theft task (Boston Diagnostic Aphasia Examination)
- Information content and efficiency in AD discourse
- Lexical diversity and syntactic complexity in dementia
- Meta-discourse markers in cognitive decline


