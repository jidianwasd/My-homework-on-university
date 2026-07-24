"""
AI岗位薪资预测
特征工程 + 模型对比 + 特征重要性 + 预测函数
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset")
IMG_DIR = os.path.join(DATA_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)
df = pd.read_csv(os.path.join(DATA_DIR, "51job_clean.csv"), encoding="utf-8-sig")

# ============================================================
# 1. 特征工程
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

edu_num = {'高中及以下': 1, '中技/中专': 2, '大专': 3, '不限': 3, '本科': 5, '硕士': 7, '博士': 10}
exp_num = {'无需经验': 1, '应届生': 2, '1-3年': 4}
df['学历数值'] = df['学历要求'].map(edu_num).fillna(3)
df['经验数值'] = df['经验要求'].map(exp_num).fillna(1)

tier1 = {'北京', '上海', '广州', '深圳'}
def city_tier(c):
    if c in tier1: return '一线'
    if c == '远程办公': return '远程'
    return '新一线'
df['城市等级'] = df['城市'].map(city_tier)
df['技能数量'] = df['岗位标签'].fillna('').apply(lambda x: len([t for t in x.split('|') if t]) if x else 0)

# 热门技能标记
HOT_SKILLS = ['python', 'java', 'c++', 'sql', '机器学习', '深度学习',
              'pytorch', 'tensorflow', 'nlp', '计算机视觉',
              '大模型', 'llm', 'langchain', 'rag', 'agent',
              'docker', 'linux', 'spark', 'git', 'golang']
for s in HOT_SKILLS:
    df[f'技能_{s}'] = (df['岗位名称'].fillna('') + df['岗位标签'].fillna('')).str.lower().str.contains(s, regex=False).astype(int)


# ============================================================
# 2. 特征矩阵
# ============================================================
cat_cols = ['学历要求', '经验要求', '城市等级', '岗位类型']
num_cols = ['学历数值', '经验数值', '技能数量']
skill_cols = [f'技能_{s}' for s in HOT_SKILLS]

feature_df = df[cat_cols + num_cols + skill_cols].copy()
y = df['平均月薪'].values
feature_df = pd.get_dummies(feature_df, columns=cat_cols, drop_first=True, dtype=int)
feature_df = feature_df.fillna(0)
X = feature_df.values
feature_names = feature_df.columns.tolist()
print(f"特征: {X.shape[1]}维, 目标范围 [{y.min():.0f}, {y.max():.0f}], 中位数 {np.median(y):.0f}")

# ============================================================
# 3. 模型训练
# ============================================================
from sklearn.model_selection import cross_val_score, train_test_split, KFold
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
cv = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Ridge': Ridge(alpha=1.0),
    'Lasso': Lasso(alpha=1.0, max_iter=5000),
    'RandomForest': RandomForestRegressor(n_estimators=200, max_depth=12,
                                           min_samples_leaf=5, random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingRegressor(n_estimators=200, max_depth=6,
                                                   min_samples_leaf=5, random_state=42),
}

print("\n模型对比:")
print(f"{'模型':<20} {'CV R2':>7} {'Test R2':>7} {'RMSE':>8} {'MAE':>8}")
results = []
for name, m in models.items():
    cv_r2 = cross_val_score(m, X_train, y_train, cv=cv, scoring='r2').mean()
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    r2, rmse, mae = r2_score(y_test, pred), np.sqrt(mean_squared_error(y_test, pred)), mean_absolute_error(y_test, pred)
    results.append({'name': name, 'model': m, 'cv_r2': cv_r2, 'r2': r2, 'rmse': rmse, 'mae': mae, 'pred': pred})
    print(f"{name:<20} {cv_r2:7.3f} {r2:7.3f} {rmse:8,.0f} {mae:8,.0f}")

best = max(results, key=lambda r: r['r2'])
best_model = best['model']
print(f"\n最佳: {best['name']} (R2={best['r2']:.3f}, RMSE={best['rmse']:,.0f})")

# ============================================================
# 图5: 特征重要性
# ============================================================
if hasattr(best_model, 'feature_importances_'):
    imp = best_model.feature_importances_
else:
    imp = np.abs(best_model.coef_)

top_n = 20
idx = np.argsort(imp)[-top_n:]
top_feat = [(feature_names[i], imp[i]) for i in idx][::-1]
names, vals = zip(*top_feat)

fig, ax = plt.subplots(figsize=(10, 8))
bars = ax.barh(range(len(names)), vals, color=sns.color_palette("viridis", n_colors=len(names)))
for bar, v in zip(bars, vals):
    ax.text(bar.get_width() + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
            f'{v:.4f}', va='center', fontsize=9)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names); ax.invert_yaxis()
ax.set_title(f'薪资预测特征重要性 Top {top_n} ({best["name"]})', fontsize=14, fontweight='bold')
ax.set_xlabel('重要性')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'e_薪资预测特征重要性.png'), dpi=150, bbox_inches='tight')
plt.close()
print("图5: 特征重要性 → 薪资预测特征重要性.png")

# ============================================================
# 图6: 预测 vs 实际
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
y_pred = best['pred']
axes[0].scatter(y_test, y_pred, alpha=0.5, c='#4ECDC4', edgecolors='gray', linewidth=0.3)
mx = max(y_test.max(), y_pred.max())
axes[0].plot([0, mx], [0, mx], 'r--', linewidth=1, label='完美预测')
axes[0].set_xlabel('实际薪资（元/月）'); axes[0].set_ylabel('预测薪资（元/月）')
axes[0].set_title(f'{best["name"]}: 预测 vs 实际 (R2={best["r2"]:.3f})', fontsize=14, fontweight='bold')
axes[0].legend()

residuals = y_test - y_pred
axes[1].scatter(y_pred, residuals, alpha=0.5, c='#FF6B6B', edgecolors='gray', linewidth=0.3)
axes[1].axhline(0, color='gray', linestyle='--', linewidth=1)
axes[1].set_xlabel('预测薪资（元/月）'); axes[1].set_ylabel('残差（实际-预测）')
axes[1].set_title('残差分布', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(IMG_DIR, 'f_薪资预测与实际对比.png'), dpi=150, bbox_inches='tight')
plt.close()
print("图6: 预测vs实际 → 薪资预测与实际对比.png")

# ============================================================
# 4. 分薪资段预测对比
# ============================================================
y_pred = best['pred']
bins = [0, 5000, 8000, 12000, 18000, 30000, 200000]
labels = ['<5k', '5-8k', '8-12k', '12-18k', '18-30k', '>30k']

print(f"\n===== 各薪资段预测对比 ({best['name']}) =====")
print(f"{'薪资段':<10} {'样本数':>6} {'实际均值':>10} {'预测均值':>10} {'误差':>8} {'误差率':>8}")
segments = []
for i, label in enumerate(labels):
    mask = (y_test >= bins[i]) & (y_test < bins[i+1])
    if mask.sum() == 0:
        continue
    actual_mean = y_test[mask].mean()
    pred_mean = y_pred[mask].mean()
    err = abs(pred_mean - actual_mean)
    rate = err / actual_mean * 100
    print(f"{label:<10} {mask.sum():>6} {actual_mean:>10,.0f} {pred_mean:>10,.0f} {err:>8,.0f} {rate:>7.1f}%")
    segments.append({
        '薪资段': label, '样本数': mask.sum(),
        '实际均值': int(actual_mean), '预测均值': int(pred_mean),
        '误差': int(err), '误差率(%)': round(rate, 1)
    })

seg_df = pd.DataFrame(segments)
seg_df.to_csv(os.path.join(DATA_DIR, "salary_segment_pred.csv"), index=False, encoding="utf-8-sig")
print(f"\n→ 保存到 {os.path.join(DATA_DIR, 'salary_segment_pred.csv')}")

print(f"\n模型: {best['name']}, R2={best['r2']:.3f}, RMSE={best['rmse']:,.0f}, MAE={best['mae']:,.0f}")
print(f"图表: {IMG_DIR}")
