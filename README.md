# 🚀 Transformer英-法机器翻译：点积注意力 vs 加性注意力

本项目基于 **PyTorch** 实现完整 Transformer 模型，在英-法机器翻译任务上，对比：

* 点积注意力（Dot-Product Attention）
* 加性注意力（Additive Attention）

从 **收敛速度、损失值、泛化能力** 三个方面进行实验分析。

---

## 📁 项目结构

```
Transformer/
├── data/
│   ├── eng-fra_train_data.txt
│   └── eng-fra_test_data.txt
├── requirements.txt
└── 基于Transformer的翻译任务.ipynb
```

---

## 🛠️ 环境配置

建议使用 Python 3.8+，并安装依赖：

```bash
pip install -r requirements.txt
```

---

## ✨ 实验内容

本项目主要包含以下内容：

1. 实现 Transformer 编码器（Encoder）
2. 实现 Transformer 解码器（Decoder）
3. 实现两种注意力机制：

   * 点积注意力（Dot-Product Attention）
   * 加性注意力（Additive Attention）
4. 在英-法翻译数据集上进行训练与测试
5. 绘制损失曲线，对比两种注意力机制的表现

---

## 📊 实验结果（前 5 轮）

| Epoch | 点积注意力 (Train / Test) | 加性注意力 (Train / Test) |
| ----- | -------------------- | -------------------- |
| 1     | 4.9101 / 3.7613      | 4.9689 / 3.8521      |
| 2     | 3.5000 / 3.0122      | 3.5910 / 3.0957      |
| 3     | 2.9076 / 2.5693      | 2.9988 / 2.6547      |
| 4     | 2.5240 / 2.2885      | 2.6006 / 2.3519      |
| 5     | 2.2502 / 2.0808      | 2.3118 / 2.1281      |

---

## 📌 核心结论

* ✅ 点积注意力收敛速度更快
* ✅ 点积注意力训练损失与测试损失更低
* ✅ 点积注意力具有更好的泛化能力
* ✅ 点积注意力计算更高效（无需额外参数）

👉 **结论：点积注意力在该任务中全面优于加性注意力，是 Transformer 的更优选择。**

---

## 🚀 使用方法

1. 确保 `data/` 文件夹中包含训练与测试数据
2. 安装依赖库
3. 打开 Notebook：

```bash
jupyter notebook 基于Transformer的翻译任务.ipynb
```

4. 运行全部代码
5. 查看训练日志与损失曲线

---

## 📈 可视化结果

运行 Notebook 后将自动生成：

* 📉 训练损失曲线
* 📉 测试损失曲线
* 📊 注意力机制对比图
