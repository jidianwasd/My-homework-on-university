# B站排行榜数据分析

## 题目
采集B站全站排行榜前50视频数据及热门评论，进行分区对比、评论多维度分析与影响力评分。

## 研究内容
1. **数据采集**：通过 Bilibili API 获取全站排行榜 Top50 视频列表，补全视频详情（点赞/投币/分享/收藏），并抓取每条视频的热门评论（前10条）。
2. **分区表现分析**：统计各分区视频数量占比、平均播放量、点赞率/投币率/评论率/收藏率/平均互动率，生成对比图表。
3. **评论多维度分析**：
   - **情感倾向**：基于正面/负面词表命中数，判定正面/负面/中性。
   - **评论意图**：7类意图关键词匹配（情感表达、建议反馈、补充科普、粉丝向、争论反驳、玩梗、吐槽）。
   - **质量评分**：0-100分，综合评论长度、汉字密度、点赞数、丰富度。
4. **影响力评分模型**：综合播放(30%) + 互动(40%) + 深度价值(投币+收藏)(30%)，输出 Top10 排行。

## 文件说明
| 文件 | 说明 |
|------|------|
| `bilibili_top50.py` | 爬虫脚本：获取排行榜、视频详情、热门评论 |
| `analyze_bilibili.py` | 分析脚本：分区统计、评论分析、影响力评分、可视化 |
| `dataset/` | 数据目录（运行后自动生成） |

## 环境依赖
```bash
pip install requests numpy matplotlib
```

## 执行顺序
```bash
# 第一步：获取数据
python bilibili_top50.py

# 第二步：数据分析与可视化
python analyze_bilibili.py
```

**注意**：`bilibili_top50.py` 中的 `COOKIE` 和 `HEADERS` 需要替换为你自己浏览器中的有效 Cookie，否则可能请求失败。

## 输出文件（在 dataset/ 目录下）
- `Original_dataset.csv` — 排行榜表格数据
- `Original_dataset.json` — 全量数据（含评论）
- `Original_dataset_analysis.csv` — 分区统计结果
- `Original_dataset_charts.png` — 分区对比图表
- `Original_dataset_comments.json` — 评论分析结果
- `Original_dataset_influence_score.json` — 影响力评分排行
