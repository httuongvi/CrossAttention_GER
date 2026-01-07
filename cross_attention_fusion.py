import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np
from tqdm import tqdm
import sys
from collections import defaultdict
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import copy
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================

# Đường dẫn dữ liệu nhánh face
KAGGLE_FACE_FEATURES_RAW = "facial-features-groupemow"
FACE_FEATURE_DIR = f"/kaggle/input/{KAGGLE_FACE_FEATURES_RAW}/facial_features_groupemow"

# Đường dẫn dữ liệu nhánh object
KAGGLE_OBJECT_FEATURES = "object-features-groupemow"
OBJECT_FEATURE_DIR = f"/kaggle/input/{KAGGLE_OBJECT_FEATURES}/Object_Features_GroupEmoW"

# Đường dẫn dữ liệu nhánh scene
KAGGLE_SCENE_FEATURES = "scene-features-groupemow"
SCENE_FEATURE_DIR = f"/kaggle/input/{KAGGLE_SCENE_FEATURES}/Scene_Features_GroupEmoW"

# Đường dẫn lưu mô hình và kết quả
OUTPUT_DIR = "/kaggle/working"
FINAL_MODEL_PATH = os.path.join(OUTPUT_DIR, "cpa_token_fusion_model.pth")

# --- HYPERPARAMETERS ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3
# CrossEntropyLoss yêu cầu label dạng số nguyên
LABEL_MAP = {"Positive": 0, "Negative": 1, "Neutral": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}

# Feature dimensions
FACE_FEAT_DIM = 2048    # ResNet50 Raw Output
OBJECT_FEAT_DIM = 2048  # SE-ResNet50 Raw Output
SCENE_FEAT_DIM = 2048   # SE-ResNet50 Raw Output

# CPA config
D_MODEL = 512  # 2048 quá lớn → tốn VRAM → 512 là chuẩn Transformer (balance tốt)
NUM_HEADS = 8  # Số attention heads : 512 / 8 = 64 → chuẩn Transformer
CPA_DROPOUT = 0.1

# Fusion config
FUSION_HIDDEN_DIM = 1024
FUSION_DROPOUT = 0.5

# Training config
BATCH_SIZE = 32 # Giảm batch size vì xử lý token tốn VRAM hơn
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
EARLY_STOP_PATIENCE = 5
MIN_IMPROVEMENT = 1e-3

print(f"Đang sử dụng thiết bị: {DEVICE}")

# ==========================================
# 2. DATASET - LOAD MULTIPLE TOKENS
# ==========================================

# Quét toàn bộ, ghép face, scene, object cùng ảnh lại với nhau
# Chạy khi gọi train_ds = MultiModalTokenDataset('train')
class MultiModalTokenDataset(Dataset):
    def __init__(self, split):
        self.split = split
        self.samples = []
        
        print(f"\nĐang quét dữ liệu {split}...")
        
        # Scene được dùng làm base, vì scene luôn có
        scene_dir = os.path.join(SCENE_FEATURE_DIR, split)
        
        for label_name in LABEL_MAP.keys():
            label_dir = os.path.join(scene_dir, label_name)
            if not os.path.exists(label_dir):
                continue
            
            label = LABEL_MAP[label_name]
            
            for scene_file in os.listdir(label_dir):
                if not scene_file.endswith('.npy'):
                    continue
                
                base_name = os.path.splitext(scene_file)[0]
                scene_path = os.path.join(label_dir, scene_file)
                
                # --- LOAD FACE PATHS ---
                face_dir = os.path.join(FACE_FEATURE_DIR, split, label_name)
                face_paths = []
                if os.path.exists(face_dir):
                    # Tìm tất cả các file face liên quan đến ảnh này
                    # Format: {base_name}_face_1.npy, {base_name}_face_2.npy, ...
                    for face_file in os.listdir(face_dir):
                        if face_file.startswith(f"{base_name}_face_") and face_file.endswith('.npy'):
                            face_paths.append(os.path.join(face_dir, face_file))
                
                # Nếu không có face nào thì bỏ qua
                if not face_paths:
                    continue
                
                # --- LOAD OBJECT PATHS ---
                object_dir = os.path.join(OBJECT_FEATURE_DIR, split, label_name)
                object_paths = []
                if os.path.exists(object_dir):
                    for obj_file in os.listdir(object_dir):
                        if obj_file.startswith(f"{base_name}_obj_") and obj_file.endswith('.npy'):
                            object_paths.append(os.path.join(object_dir, obj_file))
                
                #lưu sample
                self.samples.append({
                    'faces': face_paths,      
                    'objects': object_paths,  
                    'scene': scene_path,      
                    'label': label,
                    'base_name': base_name
                })
        
        print(f"Tìm thấy {len(self.samples)} samples")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load Face Tokens
        face_tokens = [np.load(path) for path in sample['faces']]
        face_tokens = [torch.tensor(f, dtype=torch.float32) for f in face_tokens]
        
        # Load Object Tokens
        if sample['objects']:
            object_tokens = [np.load(path) for path in sample['objects']]
            object_tokens = [torch.tensor(o, dtype=torch.float32) for o in object_tokens]
        else:
            # Token rỗng nếu không có object (Padding token)
            object_tokens = [torch.zeros(OBJECT_FEAT_DIM, dtype=torch.float32)]
        
        # Load Scene Token
        scene_token = np.load(sample['scene'])
        scene_token = torch.tensor(scene_token, dtype=torch.float32)
        
        return face_tokens, object_tokens, scene_token, sample['label']

# Mỗi lần DataLoader tạo batch
def collate_fn_tokens(batch):
    all_faces, all_objects, all_scenes, all_labels = [], [], [], []
    all_face_masks, all_object_masks = [], [] # Mask: 0 cho padding, 1 cho data thật
    
    # Tìm độ dài lớn nhất trong batch
    max_faces = max(len(faces) for faces, _, _, _ in batch)
    max_objects = max(len(objs) for _, objs, _, _ in batch)
    
    for faces, objects, scene, label in batch:
        # --- Pad Faces ---
        num_faces = len(faces)
        face_mask = [1] * num_faces + [0] * (max_faces - num_faces) # 1 là thật, 0 là pad
        
        if num_faces < max_faces:
            padding = [torch.zeros_like(faces[0]) for _ in range(max_faces - num_faces)]
            faces = faces + padding
        
        face_tensor = torch.stack(faces) 
        
        # --- Pad Objects ---
        num_objects = len(objects)
        object_mask = [1] * num_objects + [0] * (max_objects - num_objects)
        
        if num_objects < max_objects:
            padding = [torch.zeros_like(objects[0]) for _ in range(max_objects - num_objects)]
            objects = objects + padding
            
        object_tensor = torch.stack(objects)
        
        all_faces.append(face_tensor)
        all_objects.append(object_tensor)
        all_scenes.append(scene)
        all_labels.append(label)
        all_face_masks.append(torch.tensor(face_mask, dtype=torch.float32))
        all_object_masks.append(torch.tensor(object_mask, dtype=torch.float32))
    
    # Stack thành batch
    faces_batch = torch.stack(all_faces)     # (B, max_faces, 2048)
    objects_batch = torch.stack(all_objects) # (B, max_objects, 2048)
    scenes_batch = torch.stack(all_scenes)   # (B, 2048)
    labels_batch = torch.tensor(all_labels, dtype=torch.long)
    
    face_masks = torch.stack(all_face_masks)     # (B, max_faces)
    object_masks = torch.stack(all_object_masks) # (B, max_objects)
    
    return faces_batch, face_masks, objects_batch, object_masks, scenes_batch, labels_batch

# ==========================================
# 3. MULTI-TOKEN CROSS-PATCH ATTENTION (CÓ MASK)
# ==========================================

class MultiTokenCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query_tokens, key_value_tokens, key_padding_mask=None):
        """
        key_padding_mask: (batch, num_kv) ... 1 cho token thật, 0 cho token padding
        """
        batch_size = query_tokens.size(0)
        #số token query ... ví dụ: 3 face
        num_q = query_tokens.size(1)
        #số token key/value ... ví dụ: 1 scene
        num_kv = key_value_tokens.size(1)
        
        Q = self.q_proj(query_tokens)
        K = self.k_proj(key_value_tokens)
        V = self.v_proj(key_value_tokens)
        
        # chia mỗi vector thành nhiều 8 vector nhỏ hơn (head)
        # transpose(1, 2): Đổi trục để head đứng trước token --> tính attention cho từng head độc lập
        Q = Q.view(batch_size, num_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, num_kv, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, num_kv, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Attention scores: (batch, heads, num_q, num_kv)
        attn = (Q @ K.transpose(-2, -1)) * self.scale # attn chỉ là điểm tương đồng (score)...queryi hợp với keyj bao nhiêu
        
        # Áp dụng Mask nếu có (Để không chú ý vào phần padding)
        if key_padding_mask is not None:
            # Mask đang là (B, num_kv), cần reshape thành (B, 1, 1, num_kv)
            mask = key_padding_mask.view(batch_size, 1, 1, num_kv)
            # Gán giá trị rất nhỏ (-inf) vào những chỗ mask == 0
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = torch.softmax(attn, dim=-1) # attn mới là trọng số attention
        attn = self.dropout(attn) # một số liên kết bị tắt ngẫu nhiên --> Không cho model quá phụ thuộc vào 1 token
        
        # Output: (batch, heads, num_q, head_dim)
        # @ là phép nhân ma trận
        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(batch_size, num_q, self.dim)
        out = self.out_proj(out)
        return out

# ==========================================
# 4. MULTI-MODAL TOKEN FUSION MODEL
# ==========================================

class TokenCPAFusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.face_proj = nn.Linear(FACE_FEAT_DIM, D_MODEL)   # 2048 -> 512
        self.object_proj = nn.Linear(OBJECT_FEAT_DIM, D_MODEL) # 2048 -> 512
        self.scene_proj = nn.Linear(SCENE_FEAT_DIM, D_MODEL)   # 2048 -> 512
        
        # Cross-Patch Attention modules
        self.cpa_faces_scene = MultiTokenCrossAttention(D_MODEL, NUM_HEADS, CPA_DROPOUT)
        self.cpa_scene_faces = MultiTokenCrossAttention(D_MODEL, NUM_HEADS, CPA_DROPOUT)
        
        self.cpa_objects_scene = MultiTokenCrossAttention(D_MODEL, NUM_HEADS, CPA_DROPOUT)
        self.cpa_scene_objects = MultiTokenCrossAttention(D_MODEL, NUM_HEADS, CPA_DROPOUT)
        
        self.cpa_faces_objects = MultiTokenCrossAttention(D_MODEL, NUM_HEADS, CPA_DROPOUT)
        self.cpa_objects_faces = MultiTokenCrossAttention(D_MODEL, NUM_HEADS, CPA_DROPOUT)
        
        self.ln_faces = nn.LayerNorm(D_MODEL)
        self.ln_objects = nn.LayerNorm(D_MODEL)
        self.ln_scene = nn.LayerNorm(D_MODEL)
        
        total_dim = D_MODEL * 3
        self.classifier = nn.Sequential(
            nn.Linear(total_dim, FUSION_HIDDEN_DIM),
            nn.BatchNorm1d(FUSION_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(FUSION_DROPOUT),
            nn.Linear(FUSION_HIDDEN_DIM, FUSION_HIDDEN_DIM // 2),
            nn.BatchNorm1d(FUSION_HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(FUSION_DROPOUT * 0.6),
            nn.Linear(FUSION_HIDDEN_DIM // 2, NUM_CLASSES)
        )
    
    def forward(self, face_tokens, face_mask, object_tokens, object_mask, scene_token):
        # Project
        faces = self.face_proj(face_tokens)       # (B, n_faces, 512)
        objects = self.object_proj(object_tokens) # (B, n_objs, 512)
        scene = self.scene_proj(scene_token).unsqueeze(1) # (B, 1, 512)
        
        # Mask cho Scene luôn là 1 (vì scene không bao giờ padding)
        scene_mask = torch.ones(scene.size(0), 1).to(scene.device)
        
        # --- BƯỚC 1: CROSS-ATTENTION (Có dùng Mask) ---
        
        # Face lấy tin từ Scene 
        faces_from_scene = self.cpa_faces_scene(faces, scene, scene_mask)
        # Face lấy tin từ Object 
        faces_from_objects = self.cpa_faces_objects(faces, objects, object_mask)
        
        # Object lấy tin từ Scene
        objects_from_scene = self.cpa_objects_scene(objects, scene, scene_mask)
        # Object lấy tin từ Face 
        objects_from_faces = self.cpa_objects_faces(objects, faces, face_mask)
        
        # Scene lấy tin từ Face
        scene_from_faces = self.cpa_scene_faces(scene, faces, face_mask)
        # Scene lấy tin từ Object
        scene_from_objects = self.cpa_scene_objects(scene, objects, object_mask)
        
        # --- BƯỚC 2: UPDATE & NORM ---
        faces_updated = self.ln_faces(faces + faces_from_scene + faces_from_objects)
        objects_updated = self.ln_objects(objects + objects_from_scene + objects_from_faces)
        scene_updated = self.ln_scene(scene + scene_from_faces + scene_from_objects)
        
        # --- BƯỚC 3: POOLING ---
        
        # Mask Average Pooling: Chỉ tính trung bình các token thật, bỏ qua padding
        # face_mask: (B, n_faces) -> unsqueeze -> (B, n_faces, 1)
        f_mask = face_mask.unsqueeze(-1)
        faces_sum = (faces_updated * f_mask).sum(dim=1) # Tổng các token thật
        faces_count = f_mask.sum(dim=1).clamp(min=1)    # Số lượng token thật
        faces_pooled = faces_sum / faces_count
        
        o_mask = object_mask.unsqueeze(-1)
        objects_sum = (objects_updated * o_mask).sum(dim=1)
        objects_count = o_mask.sum(dim=1).clamp(min=1)
        objects_pooled = objects_sum / objects_count
        
        scene_pooled = scene_updated.squeeze(1)
        
        # --- BƯỚC 4: CLASSIFY ---
        combined = torch.cat([faces_pooled, objects_pooled, scene_pooled], dim=1)
        logits = self.classifier(combined)
        return logits

# ==========================================
# 5. TRAINING LOOP
# ==========================================

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    for batch in tqdm(loader, desc="Training"):
        faces, f_mask, objects, o_mask, scene, labels = [b.to(DEVICE) for b in batch]
        
        optimizer.zero_grad()
        outputs = model(faces, f_mask, objects, o_mask, scene)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, pred = torch.max(outputs, 1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    
    return total_loss / len(loader), 100 * correct / total

def eval_epoch(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
             # Unpack thêm masks
            faces, f_mask, objects, o_mask, scene, labels = [b.to(DEVICE) for b in batch]
            
            outputs = model(faces, f_mask, objects, o_mask, scene)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(loader), 100 * correct / total, all_preds, all_labels

#visualization functions
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_training_history(train_losses, val_losses, train_accs, val_accs, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train')
    ax1.plot(epochs, val_losses, 'r-', label='Val')
    ax1.set_title('Loss')
    ax1.legend()
    ax2.plot(epochs, train_accs, 'b-', label='Train')
    ax2.plot(epochs, val_accs, 'r-', label='Val')
    ax2.set_title('Accuracy')
    ax2.legend()
    plt.savefig(save_path)
    plt.close()

# ==========================================
# 6. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  TOKEN-BASED CROSS-PATCH ATTENTION FUSION MODEL")
    print("="*60)
    
    # Create datasets
    print("\n[1/4] Chuẩn bị Datasets...")
    train_ds = MultiModalTokenDataset('train')
    val_ds = MultiModalTokenDataset('val')
    test_ds = MultiModalTokenDataset('test')
    
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, collate_fn=collate_fn_tokens, num_workers=2)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, collate_fn=collate_fn_tokens, num_workers=2)
    test_loader = DataLoader(test_ds, BATCH_SIZE, shuffle=False, collate_fn=collate_fn_tokens, num_workers=2)
    
    # Initialize model
    print("\n[2/4] Khởi tạo Token-based CPA Fusion Model...")
    model = TokenCPAFusionModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"\nModel Architecture:")
    print(f"   - Input: 2048D Raw Features (Face/Object/Scene)")
    print(f"   - Internal: {D_MODEL}D")
    print(f"   - Attention: Multi-Token with Masking")
    
    # Training Loop
    print("\n[3/4] Bắt đầu huấn luyện...")
    best_val_loss = float('inf')
    best_model_state = None
    patience = 0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    
    for epoch in range(NUM_EPOCHS):
        t_loss, t_acc = train_epoch(model, train_loader, criterion, optimizer)
        v_loss, v_acc, _, _ = eval_epoch(model, val_loader, criterion)
        
        train_losses.append(t_loss)
        val_losses.append(v_loss)
        train_accs.append(t_acc)
        val_accs.append(v_acc)
        
        print(f"Epoch {epoch+1}: Train Loss={t_loss:.4f} Acc={t_acc:.2f}% | Val Loss={v_loss:.4f} Acc={v_acc:.2f}%")
        
        if v_loss < best_val_loss - MIN_IMPROVEMENT:
            best_val_loss = v_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience = 0
            print("   >>> Best model saved")
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print("Early stopping!")
                break
    
    # Testing
    model.load_state_dict(best_model_state)
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    
    print("\n[4/4] Đánh giá trên tập Test...")
    test_loss, test_acc, test_preds, test_labels = eval_epoch(model, test_loader, criterion)
    
    print(f"\nTest Accuracy: {test_acc:.2f}%")
    
    # Classification Report & Plots
    target_names = [INV_LABEL_MAP[i] for i in range(NUM_CLASSES)]
    print(classification_report(test_labels, test_preds, target_names=target_names))
    
    plot_training_history(train_losses, val_losses, train_accs, val_accs, os.path.join(OUTPUT_DIR, "history.png"))
    plot_confusion_matrix(test_labels, test_preds, target_names, os.path.join(OUTPUT_DIR, "confusion.png"))
    
    print("\nHOÀN TẤT!")