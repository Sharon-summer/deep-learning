"""
模型训练与对比实验
- GRU 二分类
- BERT (bert-base-uncased) 二分类
- 评估指标对比，保存结果
"""

import os
# 在导入任何网络库之前，清除代理设置
for key in list(os.environ.keys()):
    if 'proxy' in key.lower():
        del os.environ[key]
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['NO_PROXY'] = '*'

import json
import time
import warnings
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from learn_news_data import load_and_preprocess_data

warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {DEVICE}")

# ==================== 超参数 ====================
BATCH_SIZE = 16
GRU_EPOCHS = 10
BERT_EPOCHS = 5
GRU_LR = 1e-3
BERT_LR = 2e-5
MAX_LEN = 128
MAX_TRAIN_SAMPLES = 300    # 限制训练样本数以适应 CPU
EMBEDDING_DIM = 256
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.3


# ==================== GRU 模型 ====================

class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, num_classes=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, num_layers,
                          batch_first=True, bidirectional=True, dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        embedded = self.embedding(x)                     # (B, L, E)
        gru_out, _ = self.gru(embedded)                   # (B, L, 2*H)
        out = self.fc(gru_out[:, -1, :])                  # 取最后时间步
        return out


def train_gru(model, train_loader, val_loader, epochs, lr):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    train_hist, val_hist = [], []

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.size(0)

        train_acc = correct / total
        train_hist.append(train_acc)

        # 验证
        val_acc, val_loss = evaluate_model(model, val_loader, criterion)
        val_hist.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(f"GRU Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {total_loss/len(train_loader):.4f} | "
                  f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    model.load_state_dict(best_state)
    return train_hist, val_hist


# ==================== BERT 模型 ====================

from transformers import BertTokenizer, BertModel

class BERTClassifier(nn.Module):
    def __init__(self, num_classes=2, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        return self.classifier(self.dropout(pooled))


class BERTDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(self.labels[idx], dtype=torch.long)
        }


def train_bert(model, train_loader, val_loader, epochs, lr):
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0
    train_hist, val_hist = [], []

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / total
        train_hist.append(train_acc)

        val_acc, val_loss = evaluate_bert(model, val_loader, criterion)
        val_hist.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        print(f"BERT Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {total_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    model.load_state_dict(best_state)
    return train_hist, val_hist


# ==================== 评估函数 ====================

def evaluate_model(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            total_loss += criterion(logits, yb).item()
            correct += (logits.argmax(1) == yb).sum().item()
            total += yb.size(0)
    return correct / total, total_loss / len(loader)


def evaluate_bert(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['label'].to(DEVICE)
            logits = model(input_ids, attention_mask)
            total_loss += criterion(logits, labels).item()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return correct / total, total_loss / len(loader)


def compute_metrics(model, loader, model_type='gru'):
    """在测试集上计算所有评估指标"""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        if model_type == 'gru':
            for xb, yb in loader:
                xb = xb.to(DEVICE)
                logits = model(xb)
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_labels.extend(yb.numpy())
        else:  # bert
            for batch in loader:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['label']
                logits = model(input_ids, attention_mask)
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    return {
        'accuracy': accuracy_score(all_labels, all_preds),
        'precision': precision_score(all_labels, all_preds, average='binary'),
        'recall': recall_score(all_labels, all_preds, average='binary'),
        'f1': f1_score(all_labels, all_preds, average='binary')
    }


# ==================== 主流程 ====================

def main():
    print("=" * 60)
    print("BERT vs GRU 文本二分类对比实验")
    print("类别: alt.atheism vs soc.religion.christian")
    print("=" * 60)

    # ====== 1. 加载数据 ======
    print("\n[1/4] 加载数据...")
    (
        X_train_seq, X_val_seq, X_test_seq,
        y_train, y_val, y_test,
        word_to_idx, vocab_size,
        train_raw, val_raw, test_raw
    ) = load_and_preprocess_data(
        val_ratio=0.2, max_len=MAX_LEN, max_train_samples=MAX_TRAIN_SAMPLES
    )

    # GRU DataLoaders
    train_ds = TensorDataset(torch.LongTensor(X_train_seq), torch.LongTensor(y_train))
    val_ds = TensorDataset(torch.LongTensor(X_val_seq), torch.LongTensor(y_val))
    test_ds = TensorDataset(torch.LongTensor(X_test_seq), torch.LongTensor(y_test))

    train_loader_gru = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader_gru = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader_gru = DataLoader(test_ds, batch_size=BATCH_SIZE)

    # BERT DataLoaders
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    train_loader_bert = DataLoader(
        BERTDataset(train_raw, y_train.tolist(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader_bert = DataLoader(
        BERTDataset(val_raw, y_val.tolist(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE
    )
    test_loader_bert = DataLoader(
        BERTDataset(test_raw, y_test.tolist(), tokenizer, MAX_LEN),
        batch_size=BATCH_SIZE
    )

    # ====== 2. 训练 GRU ======
    print("\n[2/4] 训练 GRU 模型...")
    t0 = time.time()
    gru_model = GRUClassifier(
        vocab_size, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS,
        num_classes=2, dropout=DROPOUT
    )
    gru_train_hist, gru_val_hist = train_gru(
        gru_model, train_loader_gru, val_loader_gru, GRU_EPOCHS, GRU_LR
    )
    gru_time = time.time() - t0
    gru_metrics = compute_metrics(gru_model, test_loader_gru, 'gru')
    gru_metrics['train_time'] = gru_time
    gru_metrics['best_val_acc'] = max(gru_val_hist)
    gru_metrics['train_hist'] = gru_train_hist
    gru_metrics['val_hist'] = gru_val_hist
    print(f"GRU 训练完成，耗时: {gru_time:.1f}s")

    # ====== 3. 训练 BERT ======
    print("\n[3/4] 训练 BERT 模型 (bert-base-uncased)...")
    t0 = time.time()
    bert_model = BERTClassifier(num_classes=2, dropout=DROPOUT)
    bert_train_hist, bert_val_hist = train_bert(
        bert_model, train_loader_bert, val_loader_bert, BERT_EPOCHS, BERT_LR
    )
    bert_time = time.time() - t0
    bert_metrics = compute_metrics(bert_model, test_loader_bert, 'bert')
    bert_metrics['train_time'] = bert_time
    bert_metrics['best_val_acc'] = max(bert_val_hist)
    bert_metrics['train_hist'] = bert_train_hist
    bert_metrics['val_hist'] = bert_val_hist
    print(f"BERT 训练完成，耗时: {bert_time:.1f}s")

    # ====== 4. 输出结果 ======
    print("\n[4/4] 结果对比")
    print("=" * 60)
    print(f"{'指标':<15} {'GRU':<15} {'BERT':<15}")
    print("-" * 45)
    for metric in ['accuracy', 'precision', 'recall', 'f1']:
        print(f"{metric:<15} {gru_metrics[metric]:.4f}          {bert_metrics[metric]:.4f}")
    print("-" * 45)
    print(f"{'训练时间':<15} {gru_time:.1f}s         {bert_time:.1f}s")

    # 保存结果
    results = {
        'gru': gru_metrics,
        'bert': bert_metrics,
        'config': {
            'max_train_samples': MAX_TRAIN_SAMPLES,
            'max_len': MAX_LEN,
            'gru_epochs': GRU_EPOCHS,
            'bert_epochs': BERT_EPOCHS,
            'batch_size': BATCH_SIZE,
            'vocab_size': vocab_size,
            'device': str(DEVICE)
        }
    }

    # 转换 numpy 类型为 Python 原生类型
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert(i) for i in obj]
        return obj

    results = convert(results)

    with open('D:/研究生论文/model_comparison_results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存至: D:/研究生论文/model_comparison_results.json")


if __name__ == "__main__":
    main()
