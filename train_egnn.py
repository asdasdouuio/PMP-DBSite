#!/usr/bin/env python3
# train_egnn.py
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import KFold
from sklearn.metrics import (
    average_precision_score, 
    roc_auc_score, 
    matthews_corrcoef, 
    f1_score, 
    precision_score, 
    recall_score, 
    accuracy_score,
    confusion_matrix
)
from scipy.spatial.distance import pdist, squareform

import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.append('.') 
try:
    from model.model import StructuralEGNN
except ImportError:
    from model import StructuralEGNN

# ==================== Seed & Setup ====================
def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:64'

# ==================== 1. Dataset ====================
class ProteinStructureDataset(Dataset):
    def __init__(self, dist_dir, pdb_dir, label_dir, esm2_dir, distance_threshold=10.0, is_train=False, drop_edge_rate=0.15, k_neighbors=15, verbose=False):
        self.dist_dir = dist_dir
        self.pdb_dir = pdb_dir
        self.label_dir = label_dir
        self.esm2_dir = esm2_dir
        self.distance_threshold = distance_threshold
        self.is_train = is_train
        self.drop_edge_rate = drop_edge_rate
        self.k_neighbors = k_neighbors 
        
        raw_ids = [os.path.splitext(f)[0] for f in os.listdir(self.dist_dir) if f.endswith('.dist')]
        self.file_ids = []
        
        for fid in raw_ids:
            if os.path.exists(os.path.join(self.pdb_dir, f"{fid}.pdb")):
                self.file_ids.append(fid)
            else:
                if verbose:
                    print(f"    [Warning] Missing PDB file for {fid}, automatically skipped.")
                    
        if verbose: 
            print(f"Successfully loaded {len(self.file_ids)} complete protein samples out of {len(raw_ids)}.")
            
    def __len__(self):
        return len(self.file_ids)
        
    def _build_edges(self, coords, k_neighbors=15):
        n_nodes = coords.shape[0]
        if n_nodes <= 1:
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 2), dtype=torch.float32)

        dist_matrix = squareform(pdist(coords))
        np.fill_diagonal(dist_matrix, np.inf) 

        k_nearest_idx = np.argsort(dist_matrix, axis=1)[:, :k_neighbors]
        rows = np.repeat(np.arange(n_nodes), k_neighbors)
        cols = k_nearest_idx.flatten()
        distances = dist_matrix[rows, cols]

        valid_mask = distances <= self.distance_threshold
        rows = rows[valid_mask]
        cols = cols[valid_mask]
        valid_distances = distances[valid_mask]

        if len(rows) == 0:
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0, 2), dtype=torch.float32)

        spatial_attr = np.exp(-valid_distances / self.distance_threshold)
        seq_distances = np.abs(rows - cols)
        seq_attr = np.exp(-seq_distances / 10.0) 
        
        edges = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)
        edge_attr = torch.tensor(np.stack([spatial_attr, seq_attr], axis=1), dtype=torch.float32)

        if self.is_train and self.drop_edge_rate > 0.0 and edges.shape[1] > 0:
            keep_mask = torch.rand(edges.shape[1]) > self.drop_edge_rate
            edges = edges[:, keep_mask]
            edge_attr = edge_attr[keep_mask, :]

        return edges, edge_attr
    
    def __getitem__(self, idx):
        file_id = self.file_ids[idx]
        try:
            dist_path = os.path.join(self.dist_dir, f"{file_id}.dist")
            with open(dist_path, 'r') as f:
                sequence = f.read().strip().split('\n')[0]
            seq_len = len(sequence)
            
            pdb_path = os.path.join(self.pdb_dir, f"{file_id}.pdb")
            from Bio.PDB import PDBParser
            parser = PDBParser(QUIET=True)
            structure = parser.get_structure('protein', pdb_path)
            model = structure[0]
            
            expected_chain_id = file_id.split('_')[1] if '_' in file_id else 'A'
            chain = model[expected_chain_id] if expected_chain_id in model else next(iter(model.get_chains()), None)
            
            coordinates = []
            backbone_atoms = {'N', 'CA', 'C', 'O', 'OXT'} 
            
            for residue in chain:
                if residue.get_id()[0] != ' ':
                    continue
                
                sc_mass = 0.0
                sc_com = np.zeros(3)
                
                for atom in residue:
                    name = atom.get_name()
                    if name not in backbone_atoms and atom.element != 'H':
                        mass = atom.mass if hasattr(atom, 'mass') else 12.0 
                        sc_com += atom.get_coord() * mass
                        sc_mass += mass
                
                if sc_mass > 0:
                    coordinates.append(sc_com / sc_mass)
                elif 'CA' in residue:
                    coordinates.append(residue['CA'].get_coord())
                    
            coordinates = np.array(coordinates[:seq_len])

            edges, edge_attr = self._build_edges(coordinates, k_neighbors=self.k_neighbors) 
            
            if len(coordinates) < seq_len:
                pad_len = seq_len - len(coordinates)
                coordinates = np.concatenate([coordinates, np.ones((pad_len, 3)) * 1e6], axis=0)
            
            esm2_path = os.path.join(self.esm2_dir, f"{file_id}.npy")
            esm2_embedding = np.load(esm2_path)[:seq_len]
            
            label_path = os.path.join(self.label_dir, f"{file_id}.txt")
            with open(label_path, 'r') as f:
                labels = torch.tensor([int(c) for c in f.read().strip()[:seq_len]], dtype=torch.float32)
            
            return {
                'file_id': file_id, 
                'coordinates': torch.tensor(coordinates, dtype=torch.float32),
                'edges': edges,
                'edge_attr': edge_attr,
                'seq_features': torch.tensor(esm2_embedding, dtype=torch.float32), 
                'labels': labels, 
                'seq_len': seq_len
            }
        except Exception as e:
            print(f"\n[Error] Failed to process protein {file_id}: {str(e)}")
            raise e

def collate_fn(batch):
    batch_size = len(batch)
    max_seq_len = max(item['seq_len'] for item in batch)
    embedding_dim = batch[0]['seq_features'].shape[1]
    
    seq_features_batched = torch.zeros(batch_size, max_seq_len, embedding_dim)
    all_coords, all_labels, all_edges, all_edge_attrs = [], [], [], []
    
    for i, item in enumerate(batch):
        seq_len = item['seq_len']
        coords = item['coordinates']
        if seq_len < max_seq_len:
            pad_coords = torch.full((max_seq_len - seq_len, 3), 1e6)
            coords = torch.cat([coords, pad_coords], dim=0)
        all_coords.append(coords)
        all_labels.append(item['labels'])
        
        offset = i * max_seq_len
        all_edges.append(item['edges'] + offset)
        all_edge_attrs.append(item['edge_attr'])
        
        feat = item['seq_features']
        if seq_len < max_seq_len:
            feat = torch.cat([feat, torch.zeros(max_seq_len - seq_len, embedding_dim)], dim=0)
        seq_features_batched[i] = feat
    
    batched_edges = torch.cat(all_edges, dim=1) if all_edges else torch.empty((2, 0), dtype=torch.long)
    batched_edge_attrs = torch.cat(all_edge_attrs, dim=0) if all_edge_attrs and all_edge_attrs[0].shape[0] > 0 else torch.empty((0, 2), dtype=torch.float32)
    coordinates = torch.stack(all_coords, dim=0).reshape(-1, 3)
    labels = torch.nn.utils.rnn.pad_sequence(all_labels, batch_first=True, padding_value=-1)
    
    return {
        'seq_features': seq_features_batched, 
        'structural_input': {
            'coordinates': coordinates, 
            'edges': batched_edges,
            'edge_attr': batched_edge_attrs,
            'batch_size': batch_size,
            'mask': labels != -1 
        }, 
        'labels': labels
    }

# ==================== 2. Loss (Focal Loss) ====================
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=5.0):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        pos_weight_tensor = torch.tensor([self.pos_weight]).to(inputs.device)
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none', pos_weight=pos_weight_tensor
        )
        p = torch.sigmoid(inputs)
        p_t = p * targets + (1 - p) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        loss = focal_weight * bce_loss
        return loss.mean()

# ==================== 3. Training and Validation ====================
def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, accumulation_steps=1):
    model.train()
    total_loss, correct, total = 0, 0, 0
    optimizer.zero_grad()
    progress_bar = tqdm(dataloader, desc=f'Epoch {epoch:03d}')
    
    for batch_idx, batch in enumerate(progress_bar):
        seq_features = batch['seq_features'].to(device)
        structural_input = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch['structural_input'].items()}
        labels = batch['labels'].to(device)
        
        predictions = model(seq_features, structural_input)
        if isinstance(predictions, tuple): predictions = predictions[0]
            
        logits_flat = predictions.reshape(-1)
        mask = labels >= 0
        valid_labels = labels[mask].float()
        valid_logits = logits_flat[mask.flatten()]
        
        loss = criterion(valid_logits, valid_labels)
        current_iter_loss = loss.item() * accumulation_steps
        
        loss = loss / accumulation_steps
        loss.backward()

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
        
        total_loss += current_iter_loss
        preds = torch.sigmoid(valid_logits)
        predicted = (preds > 0.5).long()
        
        total += valid_labels.size(0)
        correct += (predicted == valid_labels.long()).sum().item()
        
        avg_loss = total_loss / (batch_idx + 1)
        accuracy = 100. * correct / total if total > 0 else 0
        progress_bar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{accuracy:.2f}%'})
    
    return total_loss / len(dataloader), 100. * correct / total if total > 0 else 0

def validate_model(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_probs, all_labels, all_preds = [], [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validation'):
            seq_features = batch['seq_features'].to(device)
            structural_input = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch['structural_input'].items()}
            labels = batch['labels'].to(device)
            
            predictions = model(seq_features, structural_input)
            if isinstance(predictions, tuple): predictions = predictions[0]
                
            logits_flat = predictions.reshape(-1)
            mask = labels >= 0
            valid_labels = labels[mask].float()
            valid_logits = logits_flat[mask.flatten()]
            
            loss = criterion(valid_logits, valid_labels)
            total_loss += loss.item()
            
            probs = torch.sigmoid(valid_logits)
            predicted = (probs > 0.5).long()
            
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(valid_labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            
    avg_loss = total_loss / len(dataloader)
    
    if len(np.unique(all_labels)) > 1:
        auprc = average_precision_score(all_labels, all_probs)
        auc_roc = roc_auc_score(all_labels, all_probs)
        acc = accuracy_score(all_labels, all_preds)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        mcc = matthews_corrcoef(all_labels, all_preds)
        
        tn, fp, fn, tp = confusion_matrix(all_labels, all_preds, labels=[0, 1]).ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        auprc, auc_roc, acc, recall, precision, specificity, f1, mcc = [0.0] * 8
    
    print(f"\nValidation Results:")
    print(f"  Loss: {avg_loss:.4f} | AUPRC: {auprc:.4f} | AUC: {auc_roc:.4f}")
    
    metrics = {
        'AUPRC': auprc,
        'AUC': auc_roc,
        'Acc': acc,
        'Recall': recall,
        'Pre': precision,
        'Spe': specificity,
        'F1': f1,
        'MCC': mcc
    }
    
    return avg_loss, metrics

# ==================== 4. Cross-Validation (5-Fold) ====================
def train_one_fold(fold, train_idx, val_idx, config):
   
    set_seed(config['seed'] + fold)
    
    device = torch.device(config['device'])
    
    mode_str = "full"
    if not config['use_transformer']: mode_str = "notrans"
    if not config['use_egnn']: mode_str = "noegnn"
    if not config['use_transformer'] and not config['use_egnn']: mode_str = "baseline"
        
    fold_dir = os.path.join(config['save_dir'], f"esm2_{mode_str}_K{config['k_neighbors']}_seed_{config['seed']}", f"fold_{fold+1}")
    os.makedirs(fold_dir, exist_ok=True)
    ckpt_path = os.path.join(fold_dir, "best_model.pth")

   
    if config.get('skip_completed', False) and os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            if 'metrics' in ckpt:
                print(f"\n>>> [Skipped] Fold {fold+1} (Seed: {config['seed']}) already exists. Loaded AUPRC: {ckpt['metrics']['AUPRC']:.4f} <<<")
                return ckpt['metrics']
        except Exception as e:
            print(f"    [Warning] Failed to load existing checkpoint at {ckpt_path}, retraining... ({e})")

    print(f"\n>>> Starting Fold {fold+1} (Trans: {config['use_transformer']}, EGNN: {config['use_egnn']}, Seed: {config['seed']}) <<<")
    
    train_dataset = ProteinStructureDataset(
        config['dist_dir'], config['pdb_dir'], config['label_dir'], 
        config['esm2_dir'], 
        distance_threshold=config['distance_threshold'],
        is_train=True, 
        drop_edge_rate=config['drop_edge_rate'],
        k_neighbors=config['k_neighbors'],
        verbose=False
    )
    
    val_dataset = ProteinStructureDataset(
        config['dist_dir'], config['pdb_dir'], config['label_dir'], 
        config['esm2_dir'], 
        distance_threshold=config['distance_threshold'],
        is_train=False,
        drop_edge_rate=0.0,
        k_neighbors=config['k_neighbors'],
        verbose=False
    )
    
    g = torch.Generator()
    g.manual_seed(config['seed'] + fold)

    train_loader = DataLoader(
        Subset(train_dataset, train_idx), 
        batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn, 
        num_workers=4, pin_memory=True, generator=g
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx), 
        batch_size=config['batch_size'], shuffle=False, collate_fn=collate_fn, 
        num_workers=4, pin_memory=True
    )
    
    model = StructuralEGNN(
        hidden_nf=config['hidden_nf'], 
        out_node_nf=1, 
        device=device,
        egnn_layers=2, 
        return_features=False, 
        dropout_rate=config.get('dropout_rate', 0.3),
        input_seq_dim=2560,
        transformer_layers=2,
        transformer_dim=1024,
        use_transformer=config['use_transformer'],
        use_egnn=config['use_egnn']
    ).to(device)
    
    criterion = FocalLoss(gamma=config.get('focal_gamma', 2.0), pos_weight=config.get('pos_weight', 5.0))
    
    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config.get('weight_decay', 1e-2))
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=1, eta_min=1e-6)
    
    best_auprc, best_epoch = 0.0, 0
    best_metrics = {k: 0.0 for k in ['AUPRC', 'AUC', 'Acc', 'Recall', 'Pre', 'Spe', 'F1', 'MCC']}
    accumulation_steps = config.get('accumulation_steps', 1)
    
    for epoch in range(1, config['num_epochs'] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, accumulation_steps)
        val_loss, metrics = validate_model(model, val_loader, criterion, device)
        scheduler.step()
        
        if metrics['AUPRC'] > best_auprc:
            best_auprc = metrics['AUPRC']
            best_epoch = epoch
            best_metrics = metrics.copy()
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': best_metrics,
            }, ckpt_path)
            print(f"---  Saved new best model (Validation AUPRC: {best_auprc:.4f}) ---")
            
    print(f"\nFold {fold+1} completed. Best Validation AUPRC: {best_auprc:.4f} at epoch {best_epoch}")
    return best_metrics

# ==================== 5. Main (10-Seed Loop & Global Summary) ====================
def main(args):
    base_train_dir = args.data_dir
    dist_dir = os.path.join(base_train_dir, args.dist_subdir)
    pdb_dir = os.path.join(base_train_dir, args.pdb_subdir)
    label_dir = os.path.join(base_train_dir, 'labels')
    esm2_dir = os.path.join(base_train_dir, 'esm2_features')

   
    temp_dataset = ProteinStructureDataset(
        dist_dir, pdb_dir, label_dir, esm2_dir, 
        distance_threshold=8.0, is_train=False, verbose=True
    )
    total_samples = len(temp_dataset)
    del temp_dataset
    
    if total_samples == 0:
        print(f">>> [ERROR] No data found!")
        return 

    metric_keys = ['AUPRC', 'AUC', 'Acc', 'Recall', 'Pre', 'Spe', 'F1', 'MCC']
    weights = {
        'AUPRC': 0.05,
        'AUC': 0.05,
        'Acc': 0.0,
        'Recall': 0.20,
        'Pre': 0.0,
        'Spe': 0.70,
        'F1': 0.0,
        'MCC': 0.0
    }

    mode_str = "full"
    if not args.use_transformer: mode_str = "notrans"
    if not args.use_egnn: mode_str = "noegnn"
    if not args.use_transformer and not args.use_egnn: mode_str = "baseline"

    save_dir = './checkpoints_573_av_no_transformer'
    os.makedirs(save_dir, exist_ok=True)
    summary_log_path = os.path.join(save_dir, f"multi_seed_summary_{mode_str}_K{args.k_neighbors}.txt")

   
    all_seeds_mean_metrics = {k: [] for k in metric_keys}
    seed_best_records = []  
    global_best_score = -1.0
    global_best_info = {}

    total_seeds = len(args.seeds)
    print("\n" + "="*90)
    print(f"Multi-Seed Experiment Started | Total Seeds to Run: {total_seeds} -> {args.seeds}")
    print(f"Configuration: Trans={args.use_transformer}, EGNN={args.use_egnn}, K={args.k_neighbors}")
    print(f"Real-time Summary File: {os.path.abspath(summary_log_path)}")
    print("="*90)

    with open(summary_log_path, 'a', encoding='utf-8') as log_f:
        log_f.write(f"\n{'='*90}\n")
        log_f.write(f"Experiment: mode={mode_str}, K={args.k_neighbors}, Seeds={args.seeds}\n")
        log_f.write(f"{'='*90}\n")

    
    for s_idx, current_seed in enumerate(args.seeds):
        set_seed(current_seed)
        print(f"\n{'#'*90}")
        print(f"### [Seed Progress: {s_idx+1}/{total_seeds}] Running 5-Fold CV with Seed = {current_seed}")
        print(f"{'#'*90}")

        config = {
            'seed': current_seed, 
            'dist_dir': dist_dir,    
            'pdb_dir': pdb_dir,      
            'label_dir': label_dir,      
            'esm2_dir': esm2_dir,
            
            'hidden_nf': 512,
            'distance_threshold': 8.0, 
            'pos_weight': 5.0,      
            'focal_gamma': 2.0,
            
            'batch_size': args.batch_size,
            'accumulation_steps': 8,
            'num_epochs': args.epochs,
            'learning_rate': 2e-4,
            'weight_decay': 1e-2,
            'dropout_rate': 0.3,
            'drop_edge_rate': args.drop_edge_rate, 
            'k_neighbors': args.k_neighbors,
            'use_transformer': args.use_transformer,
            'use_egnn': args.use_egnn,
            
            'device': args.device,
            'save_dir': save_dir,
            'skip_completed': args.skip_completed
        }
        
        kf = KFold(n_splits=5, shuffle=True, random_state=current_seed)
        cv_results = {k: [] for k in metric_keys}
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(total_samples))):
            best_metrics_fold = train_one_fold(fold, train_idx, val_idx, config)
            for k in metric_keys:
                cv_results[k].append(best_metrics_fold[k])
        
        
        print("\n" + "="*85)
        print(f"5-Fold Cross-Validation Results (Transformer={args.use_transformer}, EGNN={args.use_egnn}, Seed {current_seed}):")
        for fold_idx in range(5):
            print(f"Fold {fold_idx+1}: Best AUPRC = {cv_results['AUPRC'][fold_idx]:.4f}")
        print(f"\nMean AUPRC: {np.mean(cv_results['AUPRC']):.4f} (+/- {np.std(cv_results['AUPRC']):.4f})")
        
        print("-" * 85)
        header = f"{'Fold':<8}" + "".join([f"{k:>10}" for k in metric_keys])
        print(header)
        print("-" * 85)
        
        for fold_idx in range(5):
            row = f"Fold {fold_idx+1:<3}" + "".join([f"{cv_results[k][fold_idx]:10.4f}" for k in metric_keys])
            print(row)
            
        print("-" * 85)
        mean_row = f"{'Mean':<8}" + "".join([f"{np.mean(cv_results[k]):10.4f}" for k in metric_keys])
        std_row  = f"{'Std':<8}" + "".join([f"{np.std(cv_results[k]):10.4f}" for k in metric_keys])
        print(mean_row)
        print(std_row)
        print("="*85 + "\n")

       
        for k in metric_keys:
            all_seeds_mean_metrics[k].append(np.mean(cv_results[k]))

        
        composite_scores = []
        for i in range(5):
            score = sum(cv_results[k][i] * w for k, w in weights.items())
            composite_scores.append(score)
            print(f"    [Seed {current_seed}] Fold {i+1} Composite Score: {score:.6f}")
            
            if score > global_best_score:
                global_best_score = score
                best_model_path = os.path.abspath(os.path.join(
                    config['save_dir'], 
                    f"esm2_{mode_str}_K{args.k_neighbors}_seed_{current_seed}", 
                    f"fold_{i+1}", 
                    "best_model.pth"
                ))
                global_best_info = {
                    'seed': current_seed,
                    'fold': i + 1,
                    'score': score,
                    'path': best_model_path,
                    'metrics': {k: cv_results[k][i] for k in metric_keys}
                }

        best_fold_idx = int(np.argmax(composite_scores))
        best_fold_number = best_fold_idx + 1
        seed_best_path = os.path.abspath(os.path.join(
            config['save_dir'], 
            f"esm2_{mode_str}_K{args.k_neighbors}_seed_{current_seed}", 
            f"fold_{best_fold_number}", 
            "best_model.pth"
        ))
        seed_best_records.append({
            'seed': current_seed,
            'best_fold': best_fold_number,
            'score': composite_scores[best_fold_idx],
            'auprc': cv_results['AUPRC'][best_fold_idx],
            'spe': cv_results['Spe'][best_fold_idx],
            'recall': cv_results['Recall'][best_fold_idx],
            'path': seed_best_path
        })

        print(f"\n--> [Seed {current_seed} Winner] Fold {best_fold_number} | Score: {composite_scores[best_fold_idx]:.6f} | Path: {seed_best_path}\n")

        
        with open(summary_log_path, 'a', encoding='utf-8') as log_f:
            log_f.write(f"[Seed {current_seed:<5}] 5-Fold Mean -> " + 
                        ", ".join([f"{k}: {np.mean(cv_results[k]):.4f}" for k in metric_keys]) + 
                        f" | Best Fold: Fold {best_fold_number} (Score: {composite_scores[best_fold_idx]:.6f})\n")

    
    print("\n" + "#"*95)
    print(f"FINAL 10-SEED SUMMARY REPORT (Total Seeds: {total_seeds} | {total_seeds * 5} Models Trained)")
    print("#"*95)
    
    
    print("\n[Table 1] 5-Fold Mean Metrics Across Each Seed:")
    print("-" * 90)
    header = f"{'Seed':<10}" + "".join([f"{k:>10}" for k in metric_keys])
    print(header)
    print("-" * 90)
    for idx, s in enumerate(args.seeds):
        row = f"{s:<10}" + "".join([f"{all_seeds_mean_metrics[k][idx]:10.4f}" for k in metric_keys])
        print(row)
    print("-" * 90)
    g_mean_row = f"{'Mean':<10}" + "".join([f"{np.mean(all_seeds_mean_metrics[k]):10.4f}" for k in metric_keys])
    g_std_row  = f"{'Std':<10}" + "".join([f"{np.std(all_seeds_mean_metrics[k]):10.4f}" for k in metric_keys])
    print(g_mean_row)
    print(g_std_row)
    print("-" * 90)

   
    print("\n[Table 2] Leaderboard of Best Fold per Seed (Sorted by Composite Score):")
    print("-" * 95)
    print(f"{'Rank':<6}{'Seed':<8}{'BestFold':<10}{'CompScore':<12}{'AUPRC':<10}{'Spe':<10}{'Recall':<10}{'Weights Path'}")
    print("-" * 95)
    sorted_records = sorted(seed_best_records, key=lambda x: x['score'], reverse=True)
    for rank, rec in enumerate(sorted_records, 1):
        print(f"#{rank:<5}{rec['seed']:<8}Fold {rec['best_fold']:<5}{rec['score']:<12.6f}{rec['auprc']:<10.4f}{rec['spe']:<10.4f}{rec['recall']:<10.4f}{rec['path']}")
    print("-" * 95)

    print("\n" + "*"*80)
    print("GLOBAL CHAMPION MODEL (Best Across All 10 Seeds & 50 Folds):")
    print(f"  Champion Seed        : {global_best_info['seed']}")
    print(f"  Champion Fold        : Fold {global_best_info['fold']}")
    print(f"  Composite Score      : {global_best_info['score']:.6f}")
    print(f"  AUPRC / AUC / MCC    : {global_best_info['metrics']['AUPRC']:.4f} / {global_best_info['metrics']['AUC']:.4f} / {global_best_info['metrics']['MCC']:.4f}")
    print(f"  Spe / Recall / F1    : {global_best_info['metrics']['Spe']:.4f} / {global_best_info['metrics']['Recall']:.4f} / {global_best_info['metrics']['F1']:.4f}")
    print(f"  Target Weights Path  : {global_best_info['path']}")
    print("*"*80 + "\n")

    
    with open(summary_log_path, 'a', encoding='utf-8') as log_f:
        log_f.write("-" * 90 + "\n")
        log_f.write(g_mean_row + "\n")
        log_f.write(g_std_row + "\n")
        log_f.write(f"GLOBAL CHAMPION: Seed {global_best_info['seed']} Fold {global_best_info['fold']} "
                    f"(Score: {global_best_info['score']:.6f}) -> {global_best_info['path']}\n")
        log_f.write("=" * 90 + "\n")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='./data/train-573')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--batch_size', type=int, default=4)
    
    
    parser.add_argument('--seeds', type=int, nargs='+', 
                        default=[1, 3407, 1024, 2024, 2025, 2026, 7, 123, 888, 999], 
                        help="List of random seeds to evaluate (defaults to 10 seeds)")
    parser.add_argument('--skip_completed', action='store_true', default=False,
                        help="Skip folds that already have a saved best_model.pth (useful for resuming)")
    
    parser.add_argument('--drop_edge_rate', type=float, default=0.15, help="Ratio of edges to randomly drop during training")
    parser.add_argument('--pdb_subdir', type=str, default='pdb_files', help='Subdirectory containing PDB files') 
    parser.add_argument('--dist_subdir', type=str, default='dist_files', help='Subdirectory containing .dist files') 
    parser.add_argument('--k_neighbors', type=int, default=15, help="Number of spatial neighbors for graph construction")
    parser.add_argument('--use_transformer', action='store_true', default=True, help="Enable Transformer module")
    parser.add_argument('--no_transformer', action='store_false', dest='use_transformer')
    parser.add_argument('--use_egnn', action='store_true', default=True, help="Enable EGNN module")
    parser.add_argument('--no_egnn', action='store_false', dest='use_egnn')
    
    args = parser.parse_args()
    main(args)