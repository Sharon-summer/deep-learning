# 🧠 Word2Vec 中文词向量训练（Skip-gram + 负采样）

## 📌 项目介绍

本项目基于 **Skip-gram 模型**，结合 **负采样（Negative Sampling）** 实现 Word2Vec 中文词向量训练。

* 使用 **维基百科中文语料** 作为训练数据
* 引入 **早停机制（Early Stopping）** 防止过拟合
* 使用 **PCA 降维** 对词向量进行可视化

最终绘制 **10 个词汇的向量分布图**，直观展示词汇之间的语义相似性。

---

## 📁 项目结构

```
word2vec_project/
├── data/                  # 原始训练语料
│   └── wiki_00            # 维基百科中文数据集
├── word2vec.ipynb         # 完整代码（训练 + 可视化）
├── requirements.txt       # 环境依赖
└── README.md              # 项目说明
```

---

## 🛠️ 环境要求

* Python 3.11
* 建议使用 Anaconda 虚拟环境

---

## 📦 依赖安装

```bash
pip install -r requirements.txt
```

---

## 🚀 运行方式

1. 克隆项目到本地并进入目录
2. 打开 Notebook：

```bash
jupyter notebook word2vec.ipynb
```

3. 运行全部代码
4. 自动生成以下结果：

   * 📉 训练损失曲线
   * 📊 10 个词汇的词向量可视化图

---

## ✨ 核心功能

* 📚 读取并处理 JSON 格式中文语料，构建词汇表
* 🎯 实现 Skip-gram + 负采样训练机制
* ⏹️ 引入早停机制，提高训练稳定性
* 📉 绘制训练损失曲线，观察模型收敛情况
* 📊 使用 PCA 降维，展示词向量语义分布

---

## 📈 可视化效果

运行 Notebook 后可获得：

* 词向量二维分布图
* 语义相似词的聚类效果展示
