# -*- coding: utf-8 -*-
"""
B站排行榜数据分析：分区对比 + 评论多维度分析 + 爆款指数
"""

import json, os, re, csv
import numpy as np
from collections import Counter

# ── 读取数据 ──────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
files = [f for f in os.listdir(os.path.join(BASE, "dataset"))
         if f.startswith("Original") and f.endswith(".json")
         and "_comments" not in f and "_analysis" not in f
         and "_extended" not in f and "_title_strategy" not in f
         and "_up_concentration" not in f and "_influence_score" not in f]
if not files:
    raise FileNotFoundError("dataset/ 下未找到 Original 数据文件")
files.sort(reverse=True)
data_path = os.path.join(BASE, "dataset", files[0])
print(f"读取: {data_path}\n")

with open(data_path, encoding="utf-8") as f:
    data = json.load(f)

# ── 词典（基于真实评论数据归纳）──────────────────
POSITIVE_WORDS = {
    "棒", "赞", "喜欢", "爱", "优秀", "厉害", "牛", "强", "神", "绝", "美", "帅",
    "支持", "加油", "期待", "感动", "哭了", "泪目", "温暖", "快乐", "开心", "可爱",
    "顶级", "完美", "精彩", "宝藏", "经典", "用心", "硬核", "舒服", "治愈",
    "怀念", "童年", "致敬", "感谢", "恭喜", "认可", "收藏", "学习", "出息",
    "想看", "更好", "太好了", "无敌", "天花板", "满分", "大佬", "熟练",
    "好看", "好听", "谢谢", "祝福", "讲究", "贴心", "勤劳", "平安", "健康",
    "冠军", "高光", "百万", "智力不低","伟大",
}
NEGATIVE_WORDS = {
    "差", "烂", "恶心", "讨厌", "烦", "无聊", "垃圾", "废", "菜", "弱",
    "失望", "难受", "生气", "愤怒", "可惜", "悲", "阴暗", "尴尬","吃瓜",
    "不行", "不好", "不对", "缺陷", "问题", "敷衍", "偷懒", "翻车",
    "别", "不要", "希望改", "建议改", "不推荐","好过头","难受上了",
    "离谱", "碰瓷", "一坨", "压抑", "没落", "烂大街", "一无是处", "歧视",
}
INTENT_KEYWORDS = {
    "情感表达": {"感动", "讲究","哭", "泪", "爱", "喜欢", "怀念", "童年", "回忆", "温暖", "治愈", "可爱", "好看"},
    "建议反馈": {"希望","期待", "建议", "如果能", "可以加", "要不", "应该", "要是", "不如", "期待下次", "担心"},
    "补充科普": {"其实", "意思就是","原理", "科普", "知识", "说明", "解释", "注意", "补充", "原来", "有没有一种可能", "冷知识"},
    "粉丝向":   {"来了", "第一", "前排", "打卡", "报到", "支持", "更新", "终于", "等到"},
    "争论反驳": {"不对", "但是", "可是", "难道", "凭什么", "说啥", "离谱", "碰瓷"},
    "玩梗":     {"1.4了", "doge", "233", "别逗", "汤圆", "阴兵", "高开低走", "名场面"},
    "吐槽":     {"特么", "因为",},
}


# ── 工具函数 ──────────────────────────────────────
def count_matches(word_set, text):
    """数一下 text 里命中了词表中的几个词"""
    hits = 0
    for word in word_set:
        if word in text:
            hits += 1
    return hits


def sentiment_score(text):
    """正面词命中 > 负面 → 正面，反之负面，相等 → 中性"""
    pos = count_matches(POSITIVE_WORDS, text)
    neg = count_matches(NEGATIVE_WORDS, text)
    if pos > neg:
        return "正面"
    if neg > pos:
        return "负面"
    return "中性"


def classify_intent(text):
    """取命中最多的意图类别，若无命中返回一般评论"""
    best_intent = "一般评论"
    best_score = 0
    for intent, keywords in INTENT_KEYWORDS.items():
        score = count_matches(keywords, text)
        if score > best_score:
            best_score = score
            best_intent = intent
    return best_intent


def comment_quality(text, likes):
    """0-100 分，综合长度、汉字密度、点赞、丰富度"""
    score = 0
    length = len(text)
    chinese_count = len(re.findall(r"[一-鿿]", text))

    # 长度
    if 30 <= length <= 150:
        score += 25
    elif 15 <= length <= 200:
        score += 15
    else:
        score += 5

    # 汉字密度
    if chinese_count >= 10:
        score += 20
    elif chinese_count >= 5:
        score += 10

    # 点赞
    if likes >= 1000:
        score += 30
    elif likes >= 100:
        score += 20
    elif likes >= 10:
        score += 10

    # 有数字
    if re.search(r"\d+", text):
        score += 10
    # 有书名号或引号
    if re.search(r"《.+?》|\".+?\"", text):
        score += 10

    score = min(100, score)
    if score >= 70:
        grade = "高质量"
    elif score >= 40:
        grade = "中等"
    else:
        grade = "低质量"
    return score, grade


# ═══════════════════════════════════════════════════
# （2）分区表现 + 可视化
# ═══════════════════════════════════════════════════

# 累计各分区数据
stats = {}
for video in data:
    p = video["分区"]
    if p not in stats:
        stats[p] = {"个数": 0, "播放": 0, "点赞": 0, "投币": 0,
                     "回复": 0, "弹幕": 0, "分享": 0, "收藏": 0}
    s = stats[p]
    s["个数"] += 1
    s["播放"] += video["播放"]
    s["点赞"] += video["点赞"]
    s["投币"] += video["投币"]
    s["回复"] += video["回复"]
    s["弹幕"] += video["弹幕"]
    s["分享"] += video["分享"]
    s["收藏"] += video["收藏"]

# 计算比率
rows = []
for p, s in sorted(stats.items(), key=lambda item: item[1]["个数"], reverse=True):
    total_videos = len(data)
    rows.append({
        "分区":   p,
        "视频数": s["个数"],
        "占比":   f"{s['个数'] / total_videos * 100:.1f}%",
        "平均播放": f"{s['播放'] / s['个数'] / 10000:.1f}万",
        "点赞率": f"{s['点赞'] / s['播放'] * 100:.2f}%",
        "投币率": f"{s['投币'] / s['播放'] * 100:.2f}%",
        "评论率": f"{s['回复'] / s['播放'] * 100:.2f}%",
        "弹幕率": f"{s['弹幕'] / s['播放'] * 100:.2f}%",
        "分享率": f"{s['分享'] / s['播放'] * 100:.2f}%",
        "收藏率": f"{s['收藏'] / s['播放'] * 100:.2f}%",
        "平均互动率": f"{(s['点赞'] + s['投币'] + s['收藏'] + s['回复'] + s['弹幕'] + s['分享']) / s['播放'] * 100:.2f}%",
    })

hdr = f"{'分区':<12} {'视频':>4} {'占比':>7} {'平均播放':>9} {'赞率':>6} {'币率':>6} {'评率':>6} {'收率':>6} {'平均互动':>7}"
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r['分区']:<12} {r['视频数']:>4} {r['占比']:>7} {r['平均播放']:>9} "
          f"{r['点赞率']:>6} {r['投币率']:>6} {r['评论率']:>6} {r['收藏率']:>6} {r['平均互动率']:>7}")

# 保存 CSV
csv_path = os.path.join(os.path.dirname(data_path),
                        os.path.splitext(files[0])[0] + "_analysis.csv")
with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, extrasaction="ignore",
                       fieldnames=["分区","视频数","占比","平均播放",
                                   "点赞率","投币率","评论率","弹幕率","分享率","收藏率","平均互动率"])
    w.writeheader()
    w.writerows(rows)
print(f"\n分区统计已保存: {csv_path}")

# 可视化
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

sorted_partitions = sorted(stats.items(), key=lambda item: item[1]["个数"], reverse=True)
names = ["\n".join(p) for p, _ in sorted_partitions]
counts = [s["个数"] for _, s in sorted_partitions]
interaction_rates = [
    (s["点赞"] + s["投币"] + s["收藏"] + s["回复"] + s["弹幕"] + s["分享"]) / s["播放"] * 100
    for _, s in sorted_partitions
]
percentages = [c / len(data) * 100 for c in counts]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

colors1 = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974",
           "#64B5CD", "#8C564B", "#E17C4C", "#7F7F7F", "#A6CEE3"]
bar_colors = [colors1[i % len(colors1)] for i in range(len(names))]
ax1.bar(names, percentages, color=bar_colors, edgecolor="white", linewidth=0.5)
ax1.set_title("各分区视频数量占比", fontsize=13, fontweight="bold")
ax1.set_ylabel("占比 (%)")
ax1.tick_params(axis="x", labelsize=9)
ax1.tick_params(axis="y", labelsize=9)
for i, pct in enumerate(percentages):
    ax1.text(i, pct + 0.5, f"{pct:.1f}%", ha="center", fontsize=5)

ax2.bar(names, interaction_rates, color=bar_colors, edgecolor="white", linewidth=0.5)
ax2.set_title("各分区平均互动率", fontsize=13, fontweight="bold")
ax2.set_ylabel("互动率 (%)")
ax2.tick_params(axis="x", labelsize=9)
ax2.tick_params(axis="y", labelsize=9)
for i, rate in enumerate(interaction_rates):
    ax2.text(i, rate + 0.3, f"{rate:.1f}%", ha="center", fontsize=5)

plt.tight_layout(pad=2.0)
chart_path = os.path.join(os.path.dirname(data_path),
                          os.path.splitext(files[0])[0] + "_charts.png")
plt.savefig(chart_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"图表已保存: {chart_path}")


# ═══════════════════════════════════════════════════
# （3）评论多维度分析
# ═══════════════════════════════════════════════════

sentiment_counts = Counter()
intent_counts = Counter()
quality_counts = Counter()
quality_scores = []
total = 0

comments_analyzed = []

for video in data:
    video_title = video["标题"]
    for comment in video.get("热门评论", []):
        text = comment.get("内容", "")

        # 跳过纯符号
        if not re.search(r"[一-鿿\w]", text):
            continue

        likes = comment.get("点赞", 0)
        total += 1

        sent = sentiment_score(text)
        intent = classify_intent(text)
        score, grade = comment_quality(text, likes)

        sentiment_counts[sent] += 1
        intent_counts[intent] += 1
        quality_counts[grade] += 1
        quality_scores.append(score)

        comments_analyzed.append({
            "评论内容": text,
            "用户": comment.get("用户", ""),
            "评论点赞": likes,
            "来自视频": video_title,
            "情感倾向": sent,
            "评论意图": intent,
            "质量评分": score,
            "质量等级": grade,
        })

print(f"\n总评论数: {total}\n")

print(f"【情感倾向分布】")
for label, count in sentiment_counts.most_common():
    print(f"  {label}: {count}条 ({count/total*100:.1f}%)")
print()

print(f"【意图分类分布】")
for label, count in intent_counts.most_common():
    print(f"  {label}: {count}条 ({count/total*100:.1f}%)")
print()

print(f"【质量评估分布】")
for label, count in quality_counts.most_common():
    print(f"  {label}: {count}条 ({count/total*100:.1f}%)")
print()

print(f"  平均质量分: {np.mean(quality_scores):.1f}")

# 保存评论分析 JSON
comments_json_path = os.path.join(os.path.dirname(data_path),
                                   os.path.splitext(files[0])[0] + "_comments.json")
with open(comments_json_path, "w", encoding="utf-8") as f:
    json.dump(comments_analyzed, f, ensure_ascii=False, indent=2)
print(f"\n评论分析已保存: {comments_json_path}")


# ═══════════════════════════════════════════════════
# （4）扩展挖掘：影响力评分
# ═══════════════════════════════════════════════════

# ── 影响力评分 ─────────────────────────────────────
max_play = max(v["播放"] for v in data)
max_interact = max((v["点赞"] + v["弹幕"] + v["回复"] + v["分享"]) for v in data)
max_coin_fav = max((v["投币"] + v["收藏"]) for v in data)

influence_list = []
for video in data:
    play_score = video["播放"] / max_play * 100
    interact_score = (video["点赞"] + video["弹幕"] + video["回复"] + video["分享"]) / max_interact * 100
    depth_score = (video["投币"] + video["收藏"]) / max_coin_fav * 100
    influence_score = round(play_score * 0.3 + interact_score * 0.4 + depth_score * 0.3, 1)
    influence_list.append({
        "排名": 0,
        "标题": video["标题"],
        "UP主": video["UP主"],
        "分区": video["分区"],
        "影响力评分": influence_score,
    })
influence_list.sort(key=lambda v: v["影响力评分"], reverse=True)
for rank, item in enumerate(influence_list, start=1):
    item["排名"] = rank

print(f"\n【影响力评分 Top 10（综合播放·互动·深度价值）】")
for item in influence_list[:10]:
    print(f"  #{item['排名']:>2} [{item['分区']}] {item['标题'][:30]:30s} {item['UP主']:12s} 评分:{item['影响力评分']}")

# ── 保存影响力评分 JSON ────────────────────────────
prefix = os.path.splitext(files[0])[0]
out_dir = os.path.dirname(data_path)

influence_analysis = {
    "影响力评分排行": influence_list,
}
path = os.path.join(out_dir, prefix + "_influence_score.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(influence_analysis, f, ensure_ascii=False, indent=2)
print(f"\n影响力评分已保存: {path}")

print("\n分析完成。")
