# Python 与智能数据分析 — 课程作业

本项目包含四门数据分析课程作业，涵盖数据采集、清洗、可视化与机器学习建模，使用 Python 生态工具链完成端到端的数据分析流程。

---

## 目录结构

```
├── homework1/              # 作业一：人口变化数据分析
│   ├── README.md
│   └── population change.py
├── homework2/              # 作业二：B站排行榜数据分析
│   ├── README.md
│   ├── bilibili_top50.py
│   ├── analyze_bilibili.py
│   └── dataset/
├── homework3/              # 作业三：HF 开源模型生态分析
│   ├── README.md
│   └── Ecological analysis of HF open-source model.py
├── homework4/              # 作业四：AI 岗位市场洞察与薪资预测
│   ├── README.md
│   ├── 51job_spider.py
│   ├── data_clean.py
│   ├── 51job_visualization.py
│   ├── salary_predict.py
│   └── dataset/
└── .gitignore
```

---

## 作业概览

| # | 项目 | 数据来源 | 核心技能 |
|---|------|---------|---------|
| 1 | **人口变化分析** | 国家统计局/各省统计公报 | 爬虫、统计可视化、随机森林、文本分析 |
| 2 | **B站排行榜分析** | Bilibili API | API 爬虫、情感分析、意图分类、影响力建模 |
| 3 | **HF 开源模型生态** | Hugging Face Hub API | 相关性分析、框架统计、ML 建模、策略建议 |
| 4 | **AI 岗位薪资预测** | 51job 招聘网站 | Selenium 爬虫、数据清洗、可视化、薪资预测 |

---

## 技术栈

- **数据采集**: `requests` / `Selenium` / API
- **数据处理**: `pandas` / `numpy`
- **可视化**: `matplotlib` / `seaborn` / `wordcloud`
- **建模**: `scikit-learn` (RandomForest / GradientBoosting / Ridge / Lasso)
- **文本分析**: `jieba` (分词 + TF-IDF)

---

## 环境配置

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy jieba wordcloud requests tqdm selenium
```

---

## 作业详情

### 作业一：人口变化数据分析

采集 2014–2023 年 12 个主要城市的常住人口、出生率、城镇化率等指标，分析人口增长率驱动因素，并结合统计公报文本进行 TF-IDF 关键词与词云分析。

### 作业二：B站排行榜数据分析

抓取 B站全站排行榜 Top50 视频及热门评论，进行分区表现对比、评论情感与意图多维度分析，构建综合影响力评分模型。

### 作业三：Hugging Face 开源模型生态分析

爬取文本生成、图像分类、文生图三个方向各 Top100 模型元数据，分析下载量与点赞数相关性、框架频次分布，通过机器学习建模识别关键生态指标并输出社区运营策略。

### 作业四：AI 岗位市场洞察与薪资预测

Selenium 爬取 51job AI 岗位招聘信息，解析多格式薪资、标准化学历经验字段，通过岗位类型×城市×学历×技能多维分析呈现市场画像，使用 Ridge/Lasso/RandomForest/GradientBoosting 四模型对比预测薪资区间。
