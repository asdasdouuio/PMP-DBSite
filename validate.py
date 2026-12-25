#!/usr/bin/env python3
# validate.py
import os
import argparse
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    roc_auc_score, 
    precision_recall_curve, 
    auc, 
    roc_curve, 
    average_precision_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)
from scipy.spatial.distance import pdist, squareform
import warnings
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
import inspect  

warnings.filterwarnings('ignore')

sys.path.append('.') 
try:
    from model.model import StructuralEGNN
except ImportError:
    from model import StructuralEGNN

# ==================== 1. Dataset  ====================
class ProteinStructureDataset(Dataset):
    def __init__(self, dist_dir, pdb_dir, label_dir, esm2_dir, distance_threshold=10.0):
        self.dist_dir = dist_dir
        self.pdb_dir = pdb_dir
        self.label_dir = label_dir
        self.esm2_dir = esm2_dir
        self.distance_threshold = distance_threshold
        
        self.file_ids = [os.path.splitext(f)[0] for f in os.listdir(self.dist_dir) if f.endswith('.dist')]
        print(f"Found {len(self.file_ids)} samples for Validation (CoM K-NN Graph).")
        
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
        
        edges = np.stack([rows, cols], axis=0)
        edge_attr = np.stack([spatial_attr, seq_attr], axis=1)

        return torch.tensor(edges, dtype=torch.long), torch.tensor(edge_attr, dtype=torch.float32)
    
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

            edges, edge_attr = self._build_edges(coordinates) 
            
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
            print(f"Error processing {file_id}: {e}")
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
        'file_ids': [item['file_id'] for item in batch],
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

# ==================== 2. Load Model  ====================
def load_model_directly(model_path, device='cuda:0'):
    device = torch.device(device)
    print(f"Loading Ultimate Funnel Architecture (2560D Transformer -> 512D EGNN) checkpoint: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    config = {
        'hidden_nf': 512,           
        'out_node_nf': 1,
        'egnn_layers': 2,           
        'dropout_rate': 0.3,        
        'input_seq_dim': 2560,      
        'transformer_layers': 2,
        'transformer_dim': 1024,
        'return_features': False
    }
    
    model_init_signature = inspect.signature(StructuralEGNN.__init__)
    model_params = model_init_signature.parameters.keys()
    
    model_kwargs = {k: v for k, v in config.items() if k in model_params}
    model_kwargs['device'] = device
    
    model = StructuralEGNN(**model_kwargs).to(device)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    
    model.load_state_dict(state_dict, strict=True)
    print("Model weights loaded successfully!")
    return model

def calculate_metrics_at_threshold(labels, probs, threshold):
    preds = (probs > threshold).astype(int)
    labels = labels.astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    
    acc = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    mcc = matthews_corrcoef(labels, preds)
    
    return {
        'threshold': float(threshold),
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'specificity': float(specificity),
        'mcc': float(mcc),
        'f1': float(f1),
        'confusion_matrix': {'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn)}
    }

def find_optimal_threshold(labels, probs):
    if len(np.unique(labels)) < 2: return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    precision = precision[:-1]
    recall = recall[:-1]
    f1_scores = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) != 0)
    best_idx = np.argmax(f1_scores)
    return float(thresholds[best_idx]), float(f1_scores[best_idx])

def plot_and_save_curves(labels, probs, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    
    fpr, tpr, _ = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(save_dir, 'roc_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    precision, recall, _ = precision_recall_curve(labels, probs)
    pr_auc = average_precision_score(labels, probs)
    plt.figure()
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.4f})')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(save_dir, 'pr_curve.png'), dpi=300, bbox_inches='tight')
    plt.close()

# ==================== 3. Inference ====================
def validate(model, val_loader, device): 
    model.eval()
    all_probs = []
    all_labels = []
    
    protein_results = {}
    
    print("Starting Inference...")
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validation'):
            file_ids = batch['file_ids']
            seq_features = batch['seq_features'].to(device)
            structural_input = {
                'coordinates': batch['structural_input']['coordinates'].to(device),
                'edges': batch['structural_input']['edges'].to(device),
                'edge_attr': batch['structural_input']['edge_attr'].to(device),
                'batch_size': batch['structural_input']['batch_size'],
                'mask': batch['structural_input']['mask'].to(device)
            }
            labels = batch['labels'].to(device)
            
            outputs = model(seq_features, structural_input)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            
            for i, file_id in enumerate(file_ids):
                mask_i = labels[i] >= 0
                valid_labels_i = labels[i][mask_i].float()
                
                valid_logits_i = logits[i].reshape(-1)[mask_i.reshape(-1)]
                probs_i = torch.sigmoid(valid_logits_i)
                
                protein_results[file_id] = {
                    'probs': probs_i.cpu().numpy(),
                    'labels': valid_labels_i.cpu().numpy()
                }
                
                all_probs.extend(probs_i.cpu().numpy().flatten())
                all_labels.extend(valid_labels_i.cpu().numpy().flatten())
    
    if not all_labels: return None
    
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    
    auc_roc = roc_auc_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0
    auc_pr = average_precision_score(all_labels, all_probs) if len(np.unique(all_labels)) > 1 else 0.0

    best_threshold, _ = find_optimal_threshold(all_labels, all_probs)
    opt_results = calculate_metrics_at_threshold(all_labels, all_probs, best_threshold)
    
    opt_results['auc_roc'] = float(auc_roc)
    opt_results['auprc'] = float(auc_pr)
    
    # Evaluate best protein based on MCC (considering TP, FP, TN, FN)
    best_protein_id = None
    max_mcc = -float('inf') 
    best_protein_metrics = {}

    for file_id, data in protein_results.items():
        p_probs = data['probs']
        p_labels = data['labels']
        
        p_preds = (p_probs > best_threshold).astype(int)
        
        # Safe check for MCC calculation to avoid errors if a protein only has one class
        if len(np.unique(p_labels)) > 1 or len(np.unique(p_preds)) > 1:
            mcc = matthews_corrcoef(p_labels, p_preds)
        else:
            mcc = 1.0 if accuracy_score(p_labels, p_preds) == 1.0 else 0.0
        
        if mcc > max_mcc:
            max_mcc = mcc
            best_protein_id = file_id
            
            tn, fp, fn, tp = confusion_matrix(p_labels, p_preds, labels=[0, 1]).ravel()
            
            best_protein_metrics = {
                'mcc': mcc,
                'f1': f1_score(p_labels, p_preds, zero_division=0),
                'accuracy': accuracy_score(p_labels, p_preds),
                'tp': int(tp),
                'fp': int(fp),
                'tn': int(tn),
                'fn': int(fn),
                'seq_len': len(p_labels)
            }
            
    opt_results['best_protein'] = {
        'file_id': best_protein_id,
        'metrics': best_protein_metrics
    }
    
    return opt_results, all_labels, all_probs

# ==================== 4. Main Execution ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help="Path to best_model.pth")
    parser.add_argument('--data_dir', type=str, default='./data/val-129')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda:0', help="Device to use, e.g., 'cuda:0', 'cpu'")
    parser.add_argument('--pdb_subdir', type=str, default='pdb_files', help='Subdirectory name under data_dir containing PDB files')
    parser.add_argument('--dist_subdir', type=str, default='dist_files', help='Subdirectory name under data_dir containing .dist files')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    model = load_model_directly(args.model_path, device=device)
    
    val_dataset = ProteinStructureDataset(
        dist_dir=os.path.join(args.data_dir, args.dist_subdir),
        pdb_dir=os.path.join(args.data_dir, args.pdb_subdir),
        label_dir=os.path.join(args.data_dir, 'labels'),
        esm2_dir=os.path.join(args.data_dir, 'esm2_features') 
    )
    
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    
    res = validate(model, val_loader, device)
    
    if res:
        opt_res, labels, probs = res
        
        print("\n" + "="*50)
        print(f" Validation Performance Summary (Ultimate Funnel Model) ")
        print("="*50)
        print(f"Global Metrics (Threshold Independent):")
        print(f"  ? AUC-ROC: {opt_res['auc_roc']:.4f}")
        print(f"  ? AUPRC:   {opt_res['auprc']:.4f}")
        print("-" * 50)
        print(f"Optimal Threshold Metrics (Threshold = {opt_res['threshold']:.4f}):")
        print(f"  ? Recall:      {opt_res['recall']:.4f}")
        print(f"  ? Precision:   {opt_res['precision']:.4f}")
        print(f"  ? Specificity: {opt_res['specificity']:.4f}")
        print(f"  ? F1-Score:    {opt_res['f1']:.4f}")
        print(f"  ? MCC:         {opt_res['mcc']:.4f}")
        print(f"  ? Accuracy:    {opt_res['accuracy']:.4f}")
        print("-" * 50)
        
        # Print best protein based on MCC evaluation
        best_p = opt_res['best_protein']
        m = best_p['metrics']
        print(f"? Best Performing Protein (Evaluated by MCC):")
        print(f"  ? File ID:   {best_p['file_id']}")
        print(f"  ? MCC Score: {m['mcc']:.4f}")
        print(f"  ? F1-Score:  {m['f1']:.4f}")
        print(f"  ? Confusion Matrix Decomposition:")
        print(f"      - True Positives (TP):  {m['tp']}")
        print(f"      - True Negatives (TN):  {m['tn']}")
        print(f"      - False Positives (FP): {m['fp']}")
        print(f"      - False Negatives (FN): {m['fn']}")
        print(f"  ? Sequence Length: {m['seq_len']}")
        print("="*50 + "\n")
        
        save_dir = os.path.dirname(args.model_path)
        if not save_dir: save_dir = './results'
        plot_and_save_curves(labels, probs, save_dir=save_dir)
        print(f"[INFO] ROC and PR curves saved to: {save_dir}/")

if __name__ == '__main__':
    main()