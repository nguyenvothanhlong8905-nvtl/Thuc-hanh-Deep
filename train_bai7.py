import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score
import matplotlib.pyplot as plt

# Import Dataset and Model
from data_preprocess import ECGTimeDataset
from models import BaselineECGModel, MultiScaleECGModel

def calculate_metrics(y_true, y_pred):
    y_pred_bin = (y_pred > 0.5).astype(np.float32)
    acc = np.mean(y_true == y_pred_bin)
    f1 = f1_score(y_true, y_pred_bin, average='macro', zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_pred, average='macro')
    except ValueError:
        auc = 0.5
    return acc, f1, auc

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs=5):
    history = {
        'train_loss': [], 'val_loss': [],
        'train_acc': [], 'val_acc': [],
        'train_f1': [], 'val_f1': [],
        'train_auc': [], 'val_auc': []
    }
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        all_train_true = []
        all_train_pred = []
        
        for signals, labels in train_loader:
            signals, labels = signals.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(signals)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * signals.size(0)
            
            probs = torch.sigmoid(outputs).detach().cpu().numpy()
            all_train_true.append(labels.cpu().numpy())
            all_train_pred.append(probs)
            
        if scheduler:
            scheduler.step()
            
        train_loss /= len(train_loader.dataset)
        all_train_true = np.concatenate(all_train_true, axis=0)
        all_train_pred = np.concatenate(all_train_pred, axis=0)
        train_acc, train_f1, train_auc = calculate_metrics(all_train_true, all_train_pred)
        
        model.eval()
        val_loss = 0.0
        all_val_true = []
        all_val_pred = []
        
        with torch.no_grad():
            for signals, labels in val_loader:
                signals, labels = signals.to(device), labels.to(device)
                outputs = model(signals)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * signals.size(0)
                probs = torch.sigmoid(outputs).cpu().numpy()
                all_val_true.append(labels.cpu().numpy())
                all_val_pred.append(probs)
                
        val_loss /= len(val_loader.dataset)
        all_val_true = np.concatenate(all_val_true, axis=0)
        all_val_pred = np.concatenate(all_val_pred, axis=0)
        val_acc, val_f1, val_auc = calculate_metrics(all_val_true, all_val_pred)
        
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.4f} - AUC: {train_auc:.4f} | "
              f"Val Loss: {val_loss:.4f} - Acc: {val_acc:.4f} - AUC: {val_auc:.4f}")
              
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)
        history['train_auc'].append(train_auc)
        history['val_auc'].append(val_auc)
        
    return history

def evaluate_on_test(model, test_loader, device):
    model.eval()
    all_true = []
    all_pred = []
    
    with torch.no_grad():
        for signals, labels in test_loader:
            signals = signals.to(device)
            outputs = model(signals)
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_true.append(labels.numpy())
            all_pred.append(probs)
            
    all_true = np.concatenate(all_true, axis=0)
    all_pred = np.concatenate(all_pred, axis=0)
    
    acc, f1, auc = calculate_metrics(all_true, all_pred)
    return acc, f1, auc

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_file = 'processed/ptbxl_processed.npz'
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Processed data file {data_file} not found. Run data_preprocess.py first.")
        
    print("Loading preprocessed dataset...")
    data = np.load(data_file)
    
    train_dataset = ECGTimeDataset(data['x_train_seq'], data['y_train'])
    val_dataset = ECGTimeDataset(data['x_val_seq'], data['y_val'])
    test_dataset = ECGTimeDataset(data['x_test_seq'], data['y_test'])
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    epochs = 8
    
    # 2. Train Baseline Model (1D-CNN + LSTM)
    print("\n--- TRAINING BASELINE MODEL (Bai 7) ---")
    baseline_model = BaselineECGModel().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer_base = optim.Adam(baseline_model.parameters(), lr=1e-3)
    
    baseline_history = train_model(
        baseline_model, train_loader, val_loader, 
        criterion, optimizer_base, scheduler=None, 
        device=device, epochs=epochs
    )
    
    base_test_acc, base_test_f1, base_test_auc = evaluate_on_test(baseline_model, test_loader, device)
    print(f"\n[BASELINE TEST RESULTS] Accuracy: {base_test_acc:.4f} | F1 Macro: {base_test_f1:.4f} | AUC Macro: {base_test_auc:.4f}")
    
    torch.save(baseline_model.state_dict(), 'processed/baseline_ecg.pt')
    
    # 3. Train Improved Model (Multi-scale 1D-CNN + BiLSTM)
    print("\n--- TRAINING IMPROVED MODEL (Bai 7) ---")
    improved_model = MultiScaleECGModel().to(device)
    optimizer_imp = optim.AdamW(improved_model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer_imp, T_max=epochs)
    
    improved_history = train_model(
        improved_model, train_loader, val_loader,
        criterion, optimizer_imp, scheduler=scheduler,
        device=device, epochs=epochs
    )
    
    imp_test_acc, imp_test_f1, imp_test_auc = evaluate_on_test(improved_model, test_loader, device)
    print(f"\n[IMPROVED TEST RESULTS] Accuracy: {imp_test_acc:.4f} | F1 Macro: {imp_test_f1:.4f} | AUC Macro: {imp_test_auc:.4f}")
    
    torch.save(improved_model.state_dict(), 'processed/improved_ecg.pt')
    
    # 4. Save History
    history_data = {
        'baseline': baseline_history,
        'improved': improved_history,
        'results': {
            'baseline': {'acc': base_test_acc, 'f1': base_test_f1, 'auc': base_test_auc},
            'improved': {'acc': imp_test_acc, 'f1': imp_test_f1, 'auc': imp_test_auc}
        }
    }
    with open('processed/history_bai7.json', 'w') as f:
        json.dump(history_data, f, indent=4)
        
    # 5. Plot comparison
    print("Generating validation plots...")
    epochs_range = range(1, epochs + 1)
    
    # Loss plot
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, baseline_history['train_loss'], 'r--', label='Baseline Train')
    plt.plot(epochs_range, baseline_history['val_loss'], 'r-', label='Baseline Val')
    plt.plot(epochs_range, improved_history['train_loss'], 'b--', label='Improved Train')
    plt.plot(epochs_range, improved_history['val_loss'], 'b-', label='Improved Val')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    
    # Accuracy & AUC plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, baseline_history['val_acc'], 'r-', label='Baseline Val Acc')
    plt.plot(epochs_range, improved_history['val_acc'], 'b-', label='Improved Val Acc')
    plt.plot(epochs_range, baseline_history['val_auc'], 'm-', label='Baseline Val AUC')
    plt.plot(epochs_range, improved_history['val_auc'], 'c-', label='Improved Val AUC')
    plt.title('Validation Accuracy and AUC')
    plt.xlabel('Epochs')
    plt.ylabel('Metric Value')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('processed/comparison_bai7.png')
    plt.close()
    print("Plot successfully saved to processed/comparison_bai7.png")

if __name__ == '__main__':
    main()
