# 🧠 基于 BiRNN + Attention 的文本分类项目

本项目基于 **双向循环神经网络（BiRNN）** 与 **注意力机制（Attention）**，在 **20 Newsgroups 数据集** 上实现文本二分类任务。通过引入注意力机制，模型能够聚焦关键语义信息，从而提升分类性能。

---

## 🎯 任务目标

完成以下两类文本的自动分类：

* `alt.atheism`（无神论相关文本）
* `soc.religion.christian`（基督教相关文本）

---

## 📊 核心效果

* ✅ 测试集准确率：**80.47%**
* 🚀 引入 Attention 后，相较平均池化方法有显著性能提升

---

## 🏗️ 模型结构

### 1️⃣ 词嵌入层（Embedding）

将离散单词索引映射为低维稠密向量，实现文本向量化表示。

* 嵌入维度：`embed_size = 100`

---

### 2️⃣ 双向 LSTM 层（BiLSTM）

采用双向 LSTM 结构，同时捕获前向与后向语义信息。

* 隐藏层维度：`hidden_size = 128`
* 输出维度：`2 × hidden_size`

---

### 3️⃣ 注意力机制层（Attention）

为每个时间步分配权重，突出重要词汇对分类任务的贡献。

计算过程如下：

```
score_i = W · h_i + b  
a_i = softmax(score_i)  
output = Σ (a_i * h_i)
```

通过加权求和生成句子级语义表示。

---

### 4️⃣ 全连接分类层（Fully Connected）

将融合后的句子特征映射到类别空间，输出最终分类结果。

---

## ⚙️ 超参数配置

| 参数           | 数值    |
| ------------ | ----- |
| Embedding 维度 | 100   |
| LSTM 隐藏层维度   | 128   |
| 批次大小         | 16    |
| 最大序列长度       | 200   |
| 训练轮数         | 10    |
| Dropout 概率   | 0.3   |
| 学习率          | 0.001 |

📌 说明：

* 数据集中句子平均长度约为 253，因此截断为 200
* 训练约 10 轮后损失趋于稳定

---

## 🔧 训练配置

* 损失函数：`CrossEntropyLoss`
* 优化器：`Adam`

---

## 🧹 数据预处理与训练策略

* 文本清洗：小写化、去除标点/数字/HTML 标签
* 词汇表构建：过滤低频词，降低噪声
* 序列处理：统一长度（Padding / Truncation）
* 防过拟合：Dropout + Early Stopping
* 训练监控：记录损失并绘制曲线

---

## 📈 模型评估

采用多种指标评估模型性能：

* 📊 准确率（Accuracy）
* 📉 混淆矩阵（Confusion Matrix）

---

## 📁 项目结构

```
BiRNN/
├── 20news-bydate/                # 本地数据集（手动下载）
├── 基于BiRNN实现文本分类.ipynb  # 主实验代码
├── requirements.txt             # 依赖列表
└── README.md                    # 项目说明
```

---

## 🚀 运行方法

### 1️⃣ 安装依赖

```bash
pip install -r requirements.txt
```

### 2️⃣ 启动 Notebook

```bash
jupyter notebook 基于BiRNN实现文本分类.ipynb
```

### 3️⃣ 运行全部代码

将自动完成：

* 模型训练
* 损失曲线绘制
* 分类效果评估
