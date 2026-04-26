import os
import json
import re
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from pathlib import Path


class PITTFeatureExtractor:
    """Extract meaningful features from PITT transcripts for AD/CN classification."""
    
    def __init__(self, topic_lookup_path='topic_lookup.json'):
        # Define cluster mapping from codes to full names
        self.cluster_code_to_name = {
            'C1': 'C1_boy_cabinet_cookies',
            'C2': 'C2_girl_helping',
            'C3': 'C3_mother_dishes_sink',
            'C4': 'C4_water_overflow_spill',
            'C5': 'C5_counter_dishes',
            'C6': 'C6_window_curtains_outside',
            'C7': 'C7_room_layout_furniture',
            'C8': 'C8_meta_discourse'
        }
        
        # Get all unique clusters
        self.all_clusters = sorted(self.cluster_code_to_name.values())
        
        # Meta-discourse topics (C8)
        self.meta_topics = {
            'meta_filler', 'uncertainty', 'self_correction', 
            'retrieval_difficulty', 'off_topic', 'task_management'
        }
        
        # Key content clusters (important scene elements)
        self.key_clusters = ['C1_boy_cabinet_cookies', 'C3_mother_dishes_sink', 
                            'C4_water_overflow_spill', 'C2_girl_helping']
    
    def parse_transcript(self, file_path):
        """Parse a PITT transcript file and extract utterances with topics/clusters."""
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        utterances = []
        for line in lines[1:]:  # Skip first line (file ID)
            line = line.strip()
            if not line:
                continue
            
            # Parse format: "S01: text / topic_name/cluster_code"
            # Example: "S01: the scene is in the kitchen. / room_layout_furniture/C7"
            match = re.match(r'S\d+:\s*(.+?)\s*/\s*(.+?)/(.+)', line)
            if match:
                text = match.group(1).strip()
                topic_name = match.group(2).strip()  # e.g., "room_layout_furniture"
                cluster_code = match.group(3).strip()  # e.g., "C7"
                
                # Map cluster code to full cluster name
                full_cluster = self.cluster_code_to_name.get(cluster_code, cluster_code)
                
                utterances.append({
                    'text': text,
                    'topic': topic_name,
                    'cluster': full_cluster,
                    'cluster_code': cluster_code,
                    'word_count': len(text.split())
                })
        
        return utterances
    
    def extract_topic_cluster_features(self, utterances):
        """Extract topic and cluster distribution features."""
        features = {}
        total_utterances = len(utterances)
        
        if total_utterances == 0:
            return {f'cluster_{c}_ratio': 0.0 for c in self.all_clusters}
        
        # Cluster distribution
        cluster_counts = Counter([u['cluster'] for u in utterances])
        for cluster in self.all_clusters:
            features[f'cluster_{cluster}_ratio'] = cluster_counts.get(cluster, 0) / total_utterances
            features[f'cluster_{cluster}_count'] = cluster_counts.get(cluster, 0)
        
        # Topic distribution (top topics only)
        topic_counts = Counter([u['topic'] for u in utterances])
        features['unique_topics_count'] = len(topic_counts)
        features['unique_clusters_count'] = len(cluster_counts)
        
        # Key content cluster coverage
        features['key_clusters_covered'] = sum(1 for c in self.key_clusters if c in cluster_counts)
        features['key_clusters_ratio'] = features['key_clusters_covered'] / len(self.key_clusters)
        
        return features
    
    def extract_coherence_features(self, utterances):
        """Extract discourse coherence features."""
        features = {}
        
        if len(utterances) <= 1:
            return {
                'topic_switches': 0,
                'cluster_switches': 0,
                'topic_switch_rate': 0.0,
                'cluster_switch_rate': 0.0,
                'avg_topic_span': 0.0,
                'avg_cluster_span': 0.0,
                'topic_repetition_rate': 0.0,
                'cluster_repetition_rate': 0.0
            }
        
        # Count topic/cluster switches
        topic_switches = sum(1 for i in range(1, len(utterances)) 
                            if utterances[i]['topic'] != utterances[i-1]['topic'])
        cluster_switches = sum(1 for i in range(1, len(utterances)) 
                              if utterances[i]['cluster'] != utterances[i-1]['cluster'])
        
        features['topic_switches'] = topic_switches
        features['cluster_switches'] = cluster_switches
        features['topic_switch_rate'] = topic_switches / (len(utterances) - 1)
        features['cluster_switch_rate'] = cluster_switches / (len(utterances) - 1)
        
        # Average span length (consecutive same topic/cluster)
        topic_spans = []
        cluster_spans = []
        current_topic_span = 1
        current_cluster_span = 1
        
        for i in range(1, len(utterances)):
            if utterances[i]['topic'] == utterances[i-1]['topic']:
                current_topic_span += 1
            else:
                topic_spans.append(current_topic_span)
                current_topic_span = 1
            
            if utterances[i]['cluster'] == utterances[i-1]['cluster']:
                current_cluster_span += 1
            else:
                cluster_spans.append(current_cluster_span)
                current_cluster_span = 1
        
        topic_spans.append(current_topic_span)
        cluster_spans.append(current_cluster_span)
        
        features['avg_topic_span'] = np.mean(topic_spans)
        features['avg_cluster_span'] = np.mean(cluster_spans)
        
        # Topic/cluster repetition (returning to previously mentioned)
        seen_topics = set()
        seen_clusters = set()
        topic_repetitions = 0
        cluster_repetitions = 0
        
        for u in utterances:
            if u['topic'] in seen_topics:
                topic_repetitions += 1
            else:
                seen_topics.add(u['topic'])
            
            if u['cluster'] in seen_clusters:
                cluster_repetitions += 1
            else:
                seen_clusters.add(u['cluster'])
        
        features['topic_repetition_rate'] = topic_repetitions / len(utterances)
        features['cluster_repetition_rate'] = cluster_repetitions / len(utterances)
        
        return features
    
    def extract_meta_discourse_features(self, utterances):
        """Extract meta-discourse pattern features (C8 - uncertainty, corrections, etc.)."""
        features = {}
        total_utterances = len(utterances)
        
        if total_utterances == 0:
            return {
                'meta_discourse_ratio': 0.0,
                'meta_discourse_count': 0,
                'uncertainty_count': 0,
                'self_correction_count': 0
            }
        
        meta_count = sum(1 for u in utterances if u['cluster'] == 'C8_meta_discourse')
        features['meta_discourse_ratio'] = meta_count / total_utterances
        features['meta_discourse_count'] = meta_count
        
        # Specific meta-discourse types
        topic_counts = Counter([u['topic'] for u in utterances if u['cluster'] == 'C8_meta_discourse'])
        features['uncertainty_count'] = topic_counts.get('uncertainty', 0)
        features['self_correction_count'] = topic_counts.get('self_correction', 0)
        features['retrieval_difficulty_count'] = topic_counts.get('retrieval_difficulty', 0)
        features['off_topic_count'] = topic_counts.get('off_topic', 0)
        
        return features
    
    def extract_linguistic_features(self, utterances):
        """Extract linguistic complexity features."""
        features = {}
        
        if not utterances:
            return {
                'total_utterances': 0,
                'avg_utterance_length': 0.0,
                'total_words': 0,
                'lexical_diversity': 0.0
            }
        
        # Utterance statistics
        features['total_utterances'] = len(utterances)
        word_counts = [u['word_count'] for u in utterances]
        features['avg_utterance_length'] = np.mean(word_counts)
        features['std_utterance_length'] = np.std(word_counts) if len(word_counts) > 1 else 0.0
        features['total_words'] = sum(word_counts)
        
        # Lexical diversity (type-token ratio)
        all_text = ' '.join([u['text'] for u in utterances]).lower()
        words = re.findall(r'\b\w+\b', all_text)
        unique_words = set(words)
        features['lexical_diversity'] = len(unique_words) / len(words) if words else 0.0
        features['unique_words'] = len(unique_words)
        
        return features
    
    def extract_entropy_features(self, utterances):
        """Extract information-theoretic features."""
        features = {}
        
        if not utterances:
            return {'topic_entropy': 0.0, 'cluster_entropy': 0.0}
        
        # Topic entropy
        topic_counts = Counter([u['topic'] for u in utterances])
        topic_probs = np.array([c / len(utterances) for c in topic_counts.values()])
        features['topic_entropy'] = -np.sum(topic_probs * np.log2(topic_probs + 1e-10))
        
        # Cluster entropy
        cluster_counts = Counter([u['cluster'] for u in utterances])
        cluster_probs = np.array([c / len(utterances) for c in cluster_counts.values()])
        features['cluster_entropy'] = -np.sum(cluster_probs * np.log2(cluster_probs + 1e-10))
        
        return features
    
    def extract_all_features(self, file_path):
        """Extract all features from a single transcript file."""
        utterances = self.parse_transcript(file_path)
        
        features = {}
        features.update(self.extract_topic_cluster_features(utterances))
        features.update(self.extract_coherence_features(utterances))
        features.update(self.extract_meta_discourse_features(utterances))
        features.update(self.extract_linguistic_features(utterances))
        features.update(self.extract_entropy_features(utterances))
        
        return features
    
    def process_directory(self, data_dir, output_csv):
        """Process all transcript files in a directory structure (control/dementia)."""
        data_dir = Path(data_dir)
        
        all_features = []
        all_labels = []
        all_file_ids = []
        
        # Process control group
        control_dir = data_dir / 'control'
        if control_dir.exists():
            for file_path in sorted(control_dir.glob('*.txt')):
                print(f"Processing control: {file_path.name}")
                features = self.extract_all_features(file_path)
                all_features.append(features)
                all_labels.append('cn')
                all_file_ids.append(file_path.stem)
        
        # Process dementia group
        dementia_dir = data_dir / 'dementia'
        if dementia_dir.exists():
            for file_path in sorted(dementia_dir.glob('*.txt')):
                print(f"Processing dementia: {file_path.name}")
                features = self.extract_all_features(file_path)
                all_features.append(features)
                all_labels.append('ad')
                all_file_ids.append(file_path.stem)
        
        # Create DataFrame
        df = pd.DataFrame(all_features)
        df.insert(0, 'file_id', all_file_ids)
        df['label'] = all_labels
        
        # Save to CSV
        df.to_csv(output_csv, index=False)
        print(f"\nFeatures extracted and saved to {output_csv}")
        print(f"Total samples: {len(df)} (CN: {sum(df['label']=='cn')}, AD: {sum(df['label']=='ad')})")
        print(f"Total features: {len(df.columns) - 2}")  # Exclude file_id and label
        
        return df


def main():
    """Main function to extract features from PITT dataset."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract features from PITT transcripts')
    parser.add_argument('--data_dir', type=str, default='/home1/irteam/users/pjh/PITT',
                       help='Path to PITT data directory')
    parser.add_argument('--output', type=str, default='pitt_features.csv',
                       help='Output CSV file path')
    parser.add_argument('--topic_lookup', type=str, default='topic_lookup.json',
                       help='Path to topic_lookup.json')
    
    args = parser.parse_args()
    
    extractor = PITTFeatureExtractor(args.topic_lookup)
    df = extractor.process_directory(args.data_dir, args.output)
    
    print("\n=== Feature Summary ===")
    print(df.describe())
    
    print("\n=== Sample Features (first 5 rows) ===")
    print(df.head())


if __name__ == '__main__':
    main()

