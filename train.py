import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, f1_score, classification_report
import numpy as np
import argparse
import logging
from pathlib import Path
from datetime import datetime

from model import SimpleDNN, AttentionDNN
from dataset import ADDataset


def train_epoch(model, loader, optimizer, criterion, device, use_speech_emb=True):
    model.train()
    total_loss = 0
    
    for batch in loader:
        if use_speech_emb:
            speech_emb, features, labels = batch
            speech_emb = speech_emb.to(device)
        else:
            features, labels = batch
            speech_emb = None
            
        features = features.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(speech_emb, features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def evaluate(model, loader, device, use_speech_emb=True):
    model.eval()
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in loader:
            if use_speech_emb:
                speech_emb, features, labels = batch
                speech_emb = speech_emb.to(device)
            else:
                features, labels = batch
                speech_emb = None
                
            features = features.to(device)
            
            outputs = model(speech_emb, features)
            preds = outputs.argmax(dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    return acc, f1, all_labels, all_preds


def train(
    train_csv_path,
    val_csv_path,
    learning_rate=1e-3,
    batch_size=32,
    hidden_dim=256,
    epochs=100,
    weight_decay=1e-4,
    use_attention=True,
    train_speech_emb_path=None,
    val_speech_emb_path=None,
    save_dir='./experiments',
    device=None,
    verbose=True
):
    """
    Train AD/CN classifier.
    
    Returns:
        best_f1, best_acc, model
    """
    # Setup experiment directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"lr{learning_rate}_bs{batch_size}_hd{hidden_dim}_{timestamp}"
    
    exp_dir = Path(save_dir) / run_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_file = exp_dir / 'training.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler() if verbose else logging.NullHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    # TensorBoard writer (inside experiment directory)
    writer = SummaryWriter(log_dir=str(exp_dir / 'logs'))
    
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load datasets
    use_speech_emb = train_speech_emb_path is not None
    
    if use_speech_emb:
        train_dataset = ADDataset(train_speech_emb_path, train_csv_path)
        val_dataset = ADDataset(val_speech_emb_path, val_csv_path)
        speech_dim = train_dataset.speech_embeddings.shape[1]
    else:
        train_dataset = ADDataset(None, train_csv_path)
        val_dataset = ADDataset(None, val_csv_path)
        speech_dim = 0
    
    feature_dim = train_dataset.features.shape[1]
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Model
    if use_attention:
        model = AttentionDNN(speech_dim, feature_dim, hidden_dim=hidden_dim).to(device)
    else:
        model = SimpleDNN(speech_dim, feature_dim, hidden_dim=hidden_dim).to(device)
    
    # Optimizer and loss
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    # Scheduler (higher patience for small data)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20, min_lr=1e-6)
    
    # Training
    best_f1 = 0
    best_acc = 0
    best_epoch = 0
    patience_counter = 0
    early_stop_patience = 40
    
    # Log training config
    logger.info("="*60)
    logger.info(f"Training Configuration")
    logger.info(f"  LR: {learning_rate}")
    logger.info(f"  Batch Size: {batch_size}")
    logger.info(f"  Hidden Dim: {hidden_dim}")
    logger.info(f"  Weight Decay: {weight_decay}")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Device: {device}")
    logger.info("="*60)
    
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, use_speech_emb)
        val_acc, val_f1, _, _ = evaluate(model, val_loader, device, use_speech_emb)
        
        # Scheduler step
        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]['lr']
        
        # TensorBoard logging
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Metrics/val_acc', val_acc, epoch)
        writer.add_scalar('Metrics/val_f1', val_f1, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        
        # Track best & save model
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            
            # Save best model
            model_path = exp_dir / 'best_model.pt'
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
            }, model_path)
            
            logger.info(f"Epoch {epoch+1:3d}/{epochs} - Loss: {train_loss:.4f} - Val Acc: {val_acc:.4f} - Val F1: {val_f1:.4f} - LR: {current_lr:.6f} ✓ Best")
        else:
            patience_counter += 1
            if (epoch + 1) % 20 == 0:
                logger.info(f"Epoch {epoch+1:3d}/{epochs} - Loss: {train_loss:.4f} - Val Acc: {val_acc:.4f} - Val F1: {val_f1:.4f} - LR: {current_lr:.6f}")
        
        # Early stopping
        if patience_counter >= early_stop_patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    # Close tensorboard writer
    writer.close()
    
    # Log final results
    logger.info("="*60)
    logger.info(f"Training Completed!")
    logger.info(f"Best F1: {best_f1:.4f}, Acc: {best_acc:.4f} at epoch {best_epoch}")
    logger.info(f"Saved to: {exp_dir}/")
    logger.info(f"  - best_model.pt")
    logger.info(f"  - training.log")
    logger.info(f"  - logs/ (TensorBoard)")
    logger.info("="*60)
    
    return best_f1, best_acc, model


def main():
    parser = argparse.ArgumentParser(description='Train AD/CN classifier')
    
    parser.add_argument('--train_csv', type=str, 
                       default='/root/dementia_detection/alzh_detector_pitt/data_preapre/train_features.csv')
    parser.add_argument('--val_csv', type=str,
                       default='/root/dementia_detection/alzh_detector_pitt/data_preapre/val_features.csv')
    
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--use_attention', action='store_true', default=True)
    parser.add_argument('--save_dir', type=str, default='./experiments')
    
    args = parser.parse_args()
    
    best_f1, best_acc, model = train(
        train_csv_path=args.train_csv,
        val_csv_path=args.val_csv,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        epochs=args.epochs,
        weight_decay=args.weight_decay,
        use_attention=args.use_attention,
        save_dir=args.save_dir,
        verbose=True
    )


if __name__ == '__main__':
    main()
