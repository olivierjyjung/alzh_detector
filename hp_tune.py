"""
Simple Hyperparameter Tuning for AD/CN Classifier
Focus: learning rate and batch size
"""
import random
import json
from datetime import datetime
from pathlib import Path
from train import train


def random_search(
    num_trials=10,
    train_csv='/root/dementia_detection/alzh_detector_pitt/data_preapre/train_features.csv',
    val_csv='/root/dementia_detection/alzh_detector_pitt/data_preapre/val_features.csv',
    save_dir='./experiments'
):
    """
    Random search on learning rate and batch size.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Search space (focused on lr and batch_size)
    lr_choices = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    batch_size_choices = [16, 32, 64]
    hidden_dim_choices = [128, 256]
    
    print(f"\n{'='*60}")
    print(f"Hyperparameter Random Search")
    print(f"Trials: {num_trials}")
    print(f"{'='*60}\n")
    
    results = []
    best_f1 = 0
    best_config = None
    
    for i in range(num_trials):
        # Sample hyperparameters
        lr = random.choice(lr_choices)
        bs = random.choice(batch_size_choices)
        hd = random.choice(hidden_dim_choices)
        
        print(f"\n[Trial {i+1}/{num_trials}]")
        print(f"LR: {lr}, BS: {bs}, HD: {hd}")
        
        try:
            # Train (with fixed weight_decay=1e-4)
            f1, acc, _ = train(
                train_csv_path=train_csv,
                val_csv_path=val_csv,
                learning_rate=lr,
                batch_size=bs,
                hidden_dim=hd,
                epochs=100,
                weight_decay=1e-4,
                use_attention=True,
                save_dir=save_dir,
                verbose=False
            )
            
            # Save result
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
            
            # Track best
            if f1 > best_f1:
                best_f1 = f1
                best_config = result
                print(f"✓ New best!")
                
        except Exception as e:
            print(f"✗ Failed: {e}")
    
    # Save all results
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
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"Search Completed")
    print(f"{'='*60}")
    print(f"\nBest F1: {best_f1:.4f}")
    print(f"Best Config:")
    print(f"  LR: {best_config['lr']}")
    print(f"  Batch Size: {best_config['batch_size']}")
    print(f"  Hidden Dim: {best_config['hidden_dim']}")
    print(f"\nResults saved: {results_file}")
    
    # Top 5
    sorted_results = sorted(results, key=lambda x: x['f1'], reverse=True)[:5]
    print(f"\nTop 5 Trials:")
    for i, r in enumerate(sorted_results, 1):
        print(f"{i}. Trial {r['trial']}: F1={r['f1']:.4f}, LR={r['lr']}, BS={r['batch_size']}, HD={r['hidden_dim']}")
    
    print(f"{'='*60}\n")
    
    return summary


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_trials', type=int, default=10)
    parser.add_argument('--save_dir', type=str, default='./experiments')
    
    args = parser.parse_args()
    
    random_search(
        num_trials=args.num_trials,
        save_dir=args.save_dir
    )
