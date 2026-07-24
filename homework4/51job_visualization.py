"""
AI岗位数据分析可视化
核心图表：岗位类型、城市分布、学历经验门槛、技能需求
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 120

DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset")
IMG_DIR = os.path.join(DATA_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)
df = pd.read_csv(os.path.join(DATA_DIR, "51job_clean.csv"), encoding="utf-8-sig")
print(f"数据: {len(df)} 条")

# ============================================================
# 岗位类型分类
# ============================================================
def classify_job(name, tags):
    text = (str(name) + ' ' + str(tags)).lower()
    if any(k in text for k in ['标注', '质检', '审核', '标签化']):
        return '数据标注'
    if any(k in text for k in ['算法', '深度学习', 'nlp', '自然语言', '计算机视觉',
                                '图像识别', '强化学习', '知识图谱', '模型优化',
                                'pytorch', 'tensorflow', 'transformer', '神经网络']):
        return 'AI算法研究'
    if any(k in text for k in ['aigc', '生成', '短剧', '漫剧', '视频生成', 'ai绘画',
                                '抽卡', '作画', 'ai图文', 'ai生成', '生成式', '数字人']):
        return 'AIGC内容创作'
    if any(k in text for k in ['大模型', 'llm', 'rag', 'agent', 'langchain', '智能体',
                                'ai应用', 'ai开发', '人工智能开发',
                                '模型训练', '模型部署', '模型微调']):
        return 'AI应用开发'
    if any(k in text for k in ['数据分析', '数据挖掘', '数据采集', '数据开发',
                                '大数据', 'etl', '数据运营', '数据处理', '数据工程师',
                                'sql', '数据科学', '数据架构', '数据治理']):
        return '数据科学'
    if any(k in text for k in ['产品经理', 'ai产品', '产品助理', '售前', '解决方案']):
        return 'AI产品 & 售前'
    if any(k in text for k in ['测试', '质量', 'qa', '评测']):
        return '测试 & 评测'
    if any(k in text for k in ['运维', 'devops', '网络', '系统管理', '技术支持', '安全']):
        return 'IT运维 & 基础设施'
    if any(k in text for k in ['销售', '客户经理', '商务', '推广', '营销', 'geo']):
        return '销售 & 商务'
    if any(k in text for k in ['前端', '后端', '全栈', 'java', 'python', 'c++',
                                'c#', 'golang', 'vue', 'react', 'spring', '嵌入式']):
        return '软件开发'
    if any(k in text for k in ['运营', '新媒体', '内容运营', '视频剪辑', '短视频',
                                '自媒体', '社群', '直播']):
        return '运营 & 新媒体'
    if any(k in text for k in ['训练师', 'ai训练', '模型训练师', '大模型精标']):
        return 'AI训练师'
    return '其他'


df['岗位类型'] = df.apply(lambda r: classify_job(r['岗位名称'], r['岗位标签']), axis=1)

# ============================================================
# 技能标签清洗
# ============================================================
NON_TECH = {
    '五险一金', '年终奖金', '绩效奖金', '带薪年假', '节日福利', '周末双休', '双休',
    '专业培训', '弹性工作', '定期体检', '员工旅游', '交通补贴', '餐饮补贴', '通讯补贴',
    '补充医疗保险', '包吃', '包住', '免费班车', '年终分红', '股票期权', '出国机会',
    '定期团建', '零食下午茶', '生日福利', '全勤奖', '加班补贴', '住房补贴',
    '交通补助', '做五休二', '不加班', '朝九晚六', '早九晚六', '氛围好', '团队氛围好',
    '年轻化团队', '扁平管理', '大牛带队', '免费三餐', '六险一金', '补充公积金',
    '免费工作餐', '下午茶', '节日礼物', '生日会', '购买社保', '缴纳五险', '缴纳社保',
    '社保', '奖金', '提成', '晋升', '职业发展', '发展空间', '实习证明', '培养',
    '师傅带教', '一对一带教', '晋升空间大', '晋升机制', '晋升通道', '晋升快',
    '培训', '系统培训', '内部培养', '带薪培训', '入职培训', '管理培训', '技能培训',
    '年终奖', '年底双薪', '年度奖金', '项目奖金', '保底工资', '无责底薪',
    '底薪高', '高提成', '日薪', '周结', '兼职', '全职', '奖金提成',
    '餐补', '饭补', '房补', '话补', '就近分配', '就近安排', '工作餐',
    '法定假日', '节假日', '节假日福利', '法定节假',
    '商业险', '商业保险', '保险', '出差补贴', '出差补助',
    '免费宿舍', '豪华宿舍', '提供宿舍', '包住宿', '宿舍', '住宿',
    '近地铁', '交通方便', '交通便利', '工作环境', '环境好', '住房',
}

all_tags = []
for t in df['岗位标签']:
    if pd.notna(t) and t:
        all_tags.extend(t.split('|'))
tech_tags = [t.strip() for t in all_tags if t.strip() and t.strip() not in NON_TECH]
tag_counter = Counter(tech_tags)

# ============================================================
# 图1: 岗位类型分布 + 薪资 (水平柱状图组合)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
type_counts = df['岗位类型'].value_counts()
colors = sns.color_palette("Set2", n_colors=len(type_counts))
bars = axes[0].barh(type_counts.index[::-1], type_counts.values[::-1], color=colors[::-1])
for bar, v in zip(bars, type_counts.values[::-1]):
    axes[0].text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                 str(v), va='center', fontsize=11)
axes[0].set_title('AI 岗位类型分布', fontsize=16, fontweight='bold')

type_salary = df.groupby('岗位类型')['平均月薪'].agg(['mean', 'count']).sort_values('mean')
bars = axes[1].barh(type_salary.index, type_salary['mean'].values,
                    color=sns.color_palette("Set2", n_colors=len(type_salary)))
for bar, v in zip(bars, type_salary['mean'].values):
    axes[1].text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2,
                 f'{v:,.0f}', va='center', fontsize=10)
axes[1].set_title('各岗位类型平均月薪（元）', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'a_岗位类型与薪资分布.png'), dpi=150, bbox_inches='tight')
plt.close()
print("图1: 岗位类型+薪资 → 岗位类型与薪资分布.png")

# ============================================================
# 图2: 城市薪资箱线
# ============================================================
fig, ax = plt.subplots(figsize=(10, 6))
city_order = df.groupby('城市')['平均月薪'].median().sort_values().index
city_data = df[df['城市'].isin(city_order)]
city_colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
sns.boxplot(data=city_data, x='平均月薪', y='城市', order=city_order,
            palette=city_colors[:len(city_order)], ax=ax,
            hue='城市', legend=False, showfliers=False)
# 标注中位数
medians = city_data.groupby('城市')['平均月薪'].median()
for i, city in enumerate(city_order):
    ax.text(medians[city] + 300, i, f'{medians[city]:,.0f}', va='center', fontsize=11)
ax.set_title('各城市 AI 岗位薪资分布', fontsize=16, fontweight='bold')
ax.set_xlabel('平均月薪（元）')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'b_城市薪资分布.png'), dpi=150, bbox_inches='tight')
plt.close()
print("图2: 城市薪资 → 城市薪资分布.png")

# ============================================================
# 图3: 学历×经验 → 就业门槛 (热力图 + 岗位学历构成)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(18, 7))

edu_order = ['高中及以下', '中技/中专', '大专', '不限', '本科', '硕士', '博士']
exp_order = ['无需经验', '应届生', '1-3年']

pivot = df.pivot_table(values='平均月薪', index='学历要求', columns='经验要求',
                        aggfunc='mean')
pivot = pivot.reindex(index=[e for e in edu_order if e in pivot.index],
                       columns=[e for e in exp_order if e in pivot.columns])
sns.heatmap(pivot, annot=True, fmt=',.0f', cmap='RdYlGn', ax=axes[0],
            linewidths=0.8, center=df['平均月薪'].median(),
            cbar_kws={'label': '平均月薪（元）'})
axes[0].set_title('学历 × 经验 → 平均月薪', fontsize=14, fontweight='bold')
axes[0].set_xlabel('经验要求')
axes[0].set_ylabel('学历要求')

# 右: 各岗位类型的学历门槛 (堆叠条形图)
edu_pct = df.groupby('岗位类型')['学历要求'].value_counts(normalize=True).unstack().fillna(0) * 100
edu_cols = ['高中及以下', '中技/中专', '大专', '不限', '本科', '硕士', '博士']
edu_pct = edu_pct[[c for c in edu_cols if c in edu_pct.columns]]
# 按薪资排序
salary_order = df.groupby('岗位类型')['平均月薪'].mean().sort_values().index
edu_pct = edu_pct.reindex(salary_order)
edu_pct.plot(kind='barh', stacked=True, ax=axes[1],
             color=['#E8E8E8', '#C7CEEA', '#A8D8EA', '#AA96DA', '#7B68EE', '#4B0082', '#1A0033'],
             edgecolor='white', linewidth=0.3, width=0.8)
axes[1].set_title('各岗位类型学历要求构成（越高越蓝=门槛越高）', fontsize=14, fontweight='bold')
axes[1].set_xlabel('占比 (%)')
axes[1].legend(loc='lower right', fontsize=8, ncol=4)
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'c_学历经验就业门槛.png'), dpi=150, bbox_inches='tight')
plt.close()
print("图3: 学历×经验门槛 + 岗位学历构成 → 学历经验就业门槛.png")

# ============================================================
# 图4: 技能需求 (词云 + 技术栈Top)
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

font_path = None
for fp in ['C:/Windows/Fonts/simhei.ttf', 'C:/Windows/Fonts/msyh.ttc']:
    if os.path.exists(fp): font_path = fp; break

if font_path:
    wc = WordCloud(width=800, height=600, background_color='white',
                    font_path=font_path, max_words=80, min_font_size=10,
                    max_font_size=80, random_state=42,
                    colormap='viridis').generate(' '.join(tech_tags))
    axes[0].imshow(wc, interpolation='bilinear')
axes[0].axis('off')
axes[0].set_title('AI 岗位技能需求词云', fontsize=16, fontweight='bold')

# 技术栈分类统计
TECH_MAP = {
    'Python': ['python'], 'C/C++': ['c++', 'cpp', 'c语言'],
    'Java': ['java'], 'SQL/数据库': ['sql', 'mysql', '数据库'],
    'JavaScript/前端': ['javascript', 'js', 'vue', 'react', '前端'],
    '机器学习': ['机器学习', 'scikit-learn', 'xgboost'],
    '深度学习': ['深度学习'],
    'PyTorch': ['pytorch'], 'TensorFlow': ['tensorflow'],
    '大模型/LLM': ['大模型', 'llm', 'langchain', 'rag', 'prompt'],
    '计算机视觉': ['计算机视觉', 'opencv', 'yolo'],
    'NLP': ['nlp', '自然语言'],
    'Linux': ['linux'], 'Docker/K8s': ['docker', 'k8s'],
    'Spark/Hadoop': ['spark', 'hadoop', 'hive', '大数据'],
    'Git': ['git'], 'Go/Rust': ['golang', 'rust'],
}

stack_counts = Counter()
for key, pats in TECH_MAP.items():
    for tag in tech_tags:
        for p in pats:
            if p in tag.lower(): stack_counts[key] += 1; break

top_tech = stack_counts.most_common(12)
names, counts = zip(*top_tech)
bars = axes[1].barh(range(len(names)), counts,
                    color=sns.color_palette("viridis", n_colors=len(names)))
for bar, v in zip(bars, counts):
    axes[1].text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 str(v), va='center', fontsize=10)
axes[1].set_yticks(range(len(names))); axes[1].set_yticklabels(names); axes[1].invert_yaxis()
axes[1].set_title('AI 学生应重点掌握的技术栈', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'd_技能需求分析.png'), dpi=150, bbox_inches='tight')
plt.close()
print("图4: 技能需求 → 技能需求分析.png")

# ============================================================
# 汇总表 + 结论
# ============================================================
summary = df.groupby('岗位类型').agg(
    岗位数量=('岗位类型', 'count'), 平均月薪=('平均月薪', 'mean'),
    薪资中位数=('平均月薪', 'median'), 最低薪资=('最低月薪', 'min'),
    最高薪资=('最高月薪', 'max'),
    本科以上=('学历要求', lambda x: (x.isin(['本科', '硕士', '博士'])).mean()),
    无需经验=('经验要求', lambda x: (x == '无需经验').mean()),
    主要技能=('岗位标签', lambda x: ','.join(
        [t for t, _ in Counter('|'.join(x.fillna('')).split('|')).most_common(5)
         if t and t not in NON_TECH][:3]))
).round({'平均月薪': 0, '薪资中位数': 0, '本科以上': 2, '无需经验': 2})
summary = summary.sort_values('平均月薪', ascending=False)
print("\n" + "=" * 80)
print("【不同岗位方向的就业门槛与薪资差异】")
print("=" * 80)
print(summary.to_string())
summary.to_csv(os.path.join(DATA_DIR, "job_summary.csv"), encoding="utf-8-sig")

# 结论
edu_stats = df['学历要求'].value_counts(normalize=True)
exp_stats = df['经验要求'].value_counts(normalize=True)
city_salary = df[df['城市'] != '远程办公'].groupby('城市')['平均月薪'].mean().sort_values(ascending=False)
print("\n===== 核心结论 =====")
print(f"1. 薪资最高: {summary.index[0]} ({summary.iloc[0]['平均月薪']:,.0f}元), "
      f"最低: {summary.index[-1]} ({summary.iloc[-1]['平均月薪']:,.0f}元)")
print(f"2. 学历: {edu_stats.get('本科',0)*100:.0f}%本科, {edu_stats.get('硕士',0)*100:.0f}%硕士+, "
      f"{edu_stats.get('大专',0)*100:.0f}%大专")
print(f"3. 经验: {exp_stats.get('无需经验',0)*100:.0f}%无需经验, {exp_stats.get('1-3年',0)*100:.0f}%要求1-3年")
print(f"4. 城市: {' > '.join(f'{c} {v:,.0f}' for c,v in city_salary.items())}")
print(f"5. 技能: Python={stack_counts.get('Python',0)}, 大模型/LLM={stack_counts.get('大模型/LLM',0)}, "
      f"SQL={stack_counts.get('SQL/数据库',0)}, PyTorch={stack_counts.get('PyTorch',0)}, "
      f"C/C++={stack_counts.get('C/C++',0)}")
print(f"\n图表: {IMG_DIR}")
