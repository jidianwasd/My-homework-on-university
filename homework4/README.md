# AI 岗位市场洞察与薪资预测

## 题目
爬取 51job 招聘网站的 AI 岗位信息，进行数据清洗、市场洞察可视化与薪资预测建模。

## 研究内容
1. **数据采集**：使用 Selenium + Edge 调试模式爬取 51job 前端真实渲染的招聘列表，覆盖多城市、多页，字段包括岗位名称、薪资、地区、经验/学历要求、岗位标签、公司、HR 活跃程度。
2. **数据清洗**：
   - 薪资统一转月薪（处理 `万/年`、`千`、`/天`、`/时` 等多种格式）
   - 城市提取、学历/经验标准化、岗位标签去重
   - 异常值过滤（月薪 <200 或 >20万）
3. **市场洞察可视化**：
   - 岗位类型分布与平均薪资对比
   - 各城市薪资箱线图
   - 学历×经验 → 平均月薪热力图 + 各岗位学历构成
   - 技能需求词云 + 技术栈 Top 排名
4. **薪资预测建模**：
   - 规则分类 12 类岗位
   - 特征工程：学历/经验数值、城市等级、岗位类型 one-hot、技能数量、20 个热门技能 one-hot
   - Ridge / Lasso / RandomForest / GradientBoosting 四模型对比
   - 特征重要性 Top20 + 预测 vs 实际 + 残差分析

## 文件说明
| 文件 | 说明 |
|------|------|
| `51job_spider.py` | 爬虫脚本：Selenium 爬取 51job 招聘列表 |
| `data_clean.py` | 清洗脚本：薪资解析、标准化、去重、异常值过滤 |
| `51job_visualization.py` | 可视化脚本：岗位分布、城市薪资、学历门槛、技能需求 |
| `salary_predict.py` | 预测脚本：特征工程、模型对比、特征重要性、薪资预测 |
| `dataset/` | 数据目录（运行后自动生成） |
| `msedgedriver.exe` | Edge 浏览器驱动（需与本地 Edge 版本匹配） |

## 环境依赖
```bash
pip install pandas numpy matplotlib seaborn wordcloud scikit-learn selenium
```

## 执行顺序
```bash
# 第一步：启动 Edge 浏览器调试模式
# 在命令行执行：
#   start msedge --remote-debugging-port=9527
# 然后在 Edge 中打开 https://we.51job.com，搜索职位并选择城市

# 第二步：运行爬虫（按提示在 Edge 中手动操作）
python 51job_spider.py

# 第三步：数据清洗
python data_clean.py

# 第四步：可视化分析
python 51job_visualization.py

# 第五步：薪资预测建模
python salary_predict.py
```

**注意**：`51job_spider.py` 需要提前在 Edge 调试窗口中手动打开搜索结果页，脚本运行时按提示确认后开始爬取。`msedgedriver.exe` 版本需与本地安装的 Microsoft Edge 浏览器版本一致。

## 输出文件（在 dataset/ 目录下）
- `51job_data.csv` — 原始爬取数据
- `51job_clean.csv` — 清洗后数据
- `job_summary.csv` — 各岗位类型汇总表
- `salary_segment_pred.csv` — 分薪资段预测对比
- `images/a_岗位类型与薪资分布.png`
- `images/b_城市薪资分布.png`
- `images/c_学历经验就业门槛.png`
- `images/d_技能需求分析.png`
- `images/e_薪资预测特征重要性.png`
- `images/f_薪资预测与实际对比.png`
