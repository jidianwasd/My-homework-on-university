# 作业三：Hugging Face 开源模型生态数据分析

## 题目
爬取 Hugging Face Hub 三个研究方向（文本生成、图像分类、文本生成图像）各下载量前100的模型数据，进行生态洞察与策略分析。

## 研究内容
1. **数据爬取**：通过 HF Hub API + HF-Mirror 镜像，爬取 3 个方向各 Top100 模型的元数据（下载量、点赞、作者、标签、框架、许可证、参数量、ArXiv 论文等）。
2. **数据清洗**：缺失值填充、IQR 异常值缩尾(Winsorize)、对数变换、计算距上次更新天数。
3. **相关性分析**：Pearson / Spearman / log-log R²，分析下载量与点赞数的相关关系。
4. **框架频次分析**：统计 PyTorch / TensorFlow / JAX / ONNX / safetensors 等框架的出现频次与占比。
5. **ML 建模**：以 `log(downloads+1)` 为目标，构建 Ridge / Random Forest / Gradient Boosting 三种模型，输出特征重要性与互信息得分。
6. **策略建议**：基于数据洞察，为 AI 初创团队提供 7 条开源模型社区运营策略。

## 文件说明
| 文件 | 说明 |
|------|------|
| `homework3.py` | 主脚本，包含爬取、清洗、分析、建模、可视化、报告生成全流程 |
| `output3/` | 输出目录（运行后自动生成） |

## 环境依赖
```bash
pip install numpy pandas requests tqdm matplotlib seaborn scikit-learn scipy
```

## 执行顺序
```bash
python homework3.py
```
一步运行，自动完成爬取 → 清洗 → 相关性分析 → 框架统计 → ML建模 → 可视化 → 报告生成。

## 输出文件（在 output3/ 目录下）
- `raw_*.csv` / `clean_*.csv` — 原始与清洗后的模型数据
- `01_下载量与点赞数相关性散点图.png`
- `02_各方向支持框架频次对比.png`
- `03_下载量分布图.png`
- `04_特征重要性_*.png`
- `05_各方向下载量Top15模型.png`
- `06_各方向开源协议分布.png`
- `analysis_report.txt` — Markdown 综合分析报告
- `analysis_data.json` — 结构化 JSON 数据
