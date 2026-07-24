# 人口变化数据分析

## 题目
采集近10年（2014-2023）12个主要城市的人口相关数据，进行数据清洗、可视化与建模分析。

## 研究内容
1. **数据采集**：从国家统计局、各省/市统计局官网爬取统计公报，提取常住人口、出生率、死亡率、城镇化率、人均GDP、老龄化比例等指标。
2. **数据清洗与可视化**：绘制人口总量变化折线图、人口增长率热力图、城镇化率趋势、老龄化程度变化、出生率与自然增长率对比。
3. **人口增长率影响因素分析**：使用 Pearson 相关性分析与随机森林回归模型，识别人口增长率的核心驱动因素。
4. **统计公报文本分析**：对公报文本进行 jieba 分词、TF-IDF 关键词提取、词频统计与词云生成，从政策文本角度验证数据结论。

## 文件说明
| 文件 | 说明 |
|------|------|
| `homework1.py` | 主脚本，包含数据采集、清洗、可视化、建模、文本分析全流程 |
| `output1/` | 输出目录（运行后自动生成），存放所有图表与CSV |

## 环境依赖
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jieba wordcloud requests
```

## 执行顺序
```bash
python homework1.py
```
一步运行，自动完成采集 → 清洗 → 可视化 → 建模 → 文本分析，所有结果输出到 `output1/` 目录。

## 输出文件
- `output1/a_人口总量变化.png`
- `output1/b_人口增长率热力图.png`
- `output1/c_城镇化率变化.png`
- `output1/d_老龄化程度变化.png`
- `output1/e_出生率与自然增长率.png`
- `output1/f_相关系数矩阵.png`
- `output1/g_特征重要性.png`
- `output1/h_词云.png`
- `output1/i_各城市高频词.png`
- `output1/population_data.csv`
- `output1/feature_importance.csv`
