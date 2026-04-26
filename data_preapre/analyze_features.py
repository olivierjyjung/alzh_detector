"""
Analyze extracted features to identify discriminative patterns between AD and CN.
"""

import pandas as pd
import numpy as np
from scipy import stats
import argparse


def analyze_features(features_csv, top_k=20):
    """
    Analyze features and identify most discriminative ones between AD and CN.
    
    Args:
        features_csv: Path to features CSV
        top_k: Number of top discriminative features to display
    """
    df = pd.read_csv(features_csv)
    
    print("=" * 80)
    print("PITT FEATURE ANALYSIS: AD vs CN")
    print("=" * 80)
    
    # Basic statistics
    cn_df = df[df['label'] == 'cn']
    ad_df = df[df['label'] == 'ad']
    
    print(f"\n{'Dataset Statistics':-^80}")
    print(f"Total samples: {len(df)}")
    print(f"CN samples: {len(cn_df)} ({len(cn_df)/len(df)*100:.1f}%)")
    print(f"AD samples: {len(ad_df)} ({len(ad_df)/len(df)*100:.1f}%)")
    print(f"Total features: {len(df.columns) - 2}")  # Exclude file_id and label
    
    # Feature columns (exclude file_id and label)
    feature_cols = [col for col in df.columns if col not in ['file_id', 'label']]
    
    # Calculate statistics for each feature
    results = []
    
    for feature in feature_cols:
        cn_values = cn_df[feature].values
        ad_values = ad_df[feature].values
        
        # T-test
        t_stat, p_value = stats.ttest_ind(cn_values, ad_values)
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt((cn_values.std()**2 + ad_values.std()**2) / 2)
        cohens_d = (cn_values.mean() - ad_values.mean()) / (pooled_std + 1e-10)
        
        results.append({
            'feature': feature,
            'cn_mean': cn_values.mean(),
            'cn_std': cn_values.std(),
            'ad_mean': ad_values.mean(),
            'ad_std': ad_values.std(),
            'diff': cn_values.mean() - ad_values.mean(),
            'cohens_d': cohens_d,
            'p_value': p_value,
            'significant': p_value < 0.05
        })
    
    results_df = pd.DataFrame(results)
    results_df['abs_cohens_d'] = results_df['cohens_d'].abs()
    
    # Sort by effect size
    results_df = results_df.sort_values('abs_cohens_d', ascending=False)
    
    # Top discriminative features
    print(f"\n{'Top Discriminative Features (by Effect Size)':-^80}")
    cohens_d_label = "Cohen's d"
    print(f"{'Feature':<40} {cohens_d_label:>10} {'p-value':>10} {'Direction':>10}")
    print("-" * 80)
    
    for idx, row in results_df.head(top_k).iterrows():
        direction = "CN > AD" if row['diff'] > 0 else "AD > CN"
        sig_marker = "***" if row['p_value'] < 0.001 else ("**" if row['p_value'] < 0.01 else ("*" if row['p_value'] < 0.05 else ""))
        print(f"{row['feature']:<40} {row['cohens_d']:>10.3f} {row['p_value']:>10.4f}{sig_marker:>3} {direction:>10}")
    
    # Significant features
    sig_features = results_df[results_df['significant']]
    print(f"\n{'Statistically Significant Features (p < 0.05)':-^80}")
    print(f"Total: {len(sig_features)} / {len(results_df)} features")
    
    # Group by clinical categories
    print(f"\n{'Feature Analysis by Category':-^80}")
    
    categories = {
        'Cluster Distribution': [f for f in feature_cols if 'cluster_C' in f and 'ratio' in f],
        'Content Coverage': ['unique_topics_count', 'unique_clusters_count', 'key_clusters_covered', 'key_clusters_ratio'],
        'Discourse Coherence': [f for f in feature_cols if any(x in f for x in ['switch', 'span', 'repetition'])],
        'Meta-discourse': [f for f in feature_cols if 'meta' in f or 'uncertainty' in f or 'correction' in f or 'difficulty' in f or 'off_topic' in f],
        'Linguistic': ['total_utterances', 'avg_utterance_length', 'std_utterance_length', 'total_words', 'lexical_diversity', 'unique_words'],
        'Entropy': ['topic_entropy', 'cluster_entropy']
    }
    
    for category, features in categories.items():
        category_features = results_df[results_df['feature'].isin(features)]
        sig_count = len(category_features[category_features['significant']])
        print(f"\n{category}: {sig_count}/{len(category_features)} significant")
        
        # Show top 3 from this category
        for idx, row in category_features.head(3).iterrows():
            direction = "CN > AD" if row['diff'] > 0 else "AD > CN"
            sig_marker = "***" if row['p_value'] < 0.001 else ("**" if row['p_value'] < 0.01 else ("*" if row['p_value'] < 0.05 else ""))
            print(f"  {row['feature']:<35} d={row['cohens_d']:>6.3f} p={row['p_value']:.4f}{sig_marker:<3} [{direction}]")
    
    # Summary statistics for key expected features
    print(f"\n{'Key Expected Discriminative Features':-^80}")
    key_features = [
        'meta_discourse_ratio',
        'key_clusters_ratio',
        'lexical_diversity',
        'topic_switch_rate',
        'cluster_entropy',
        'uncertainty_count',
        'total_utterances'
    ]
    
    print(f"{'Feature':<30} {'CN Mean':>12} {'AD Mean':>12} {'Diff':>10} {'p-value':>10}")
    print("-" * 80)
    for feature in key_features:
        if feature in results_df['feature'].values:
            row = results_df[results_df['feature'] == feature].iloc[0]
            sig_marker = "***" if row['p_value'] < 0.001 else ("**" if row['p_value'] < 0.01 else ("*" if row['p_value'] < 0.05 else ""))
            print(f"{feature:<30} {row['cn_mean']:>12.4f} {row['ad_mean']:>12.4f} {row['diff']:>10.4f} {row['p_value']:>10.4f}{sig_marker}")
    
    # Save detailed results
    output_file = 'feature_analysis_results.csv'
    results_df.to_csv(output_file, index=False)
    print(f"\n{'='*80}")
    print(f"Detailed results saved to: {output_file}")
    print(f"{'='*80}")
    
    return results_df


def main():
    parser = argparse.ArgumentParser(description='Analyze extracted features')
    parser.add_argument('--input', type=str, default='pitt_features.csv',
                       help='Input features CSV file')
    parser.add_argument('--top_k', type=int, default=20,
                       help='Number of top features to display')
    
    args = parser.parse_args()
    
    results = analyze_features(args.input, args.top_k)


if __name__ == '__main__':
    main()

