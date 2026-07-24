"""
数据清洗脚本 —— 51job AI岗位数据集
清洗内容：薪资解析、城市提取、学历/经验标准化、标签清洗、去重、过滤无关岗位
"""
import pandas as pd
import numpy as np
import re
import os

# ============================================================
# 1. 读取原始数据
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), "dataset")
raw_path = os.path.join(DATA_DIR, "51job_data.csv")
df = pd.read_csv(raw_path, encoding="utf-8-sig")
print(f"原始数据: {len(df)} 条")

# ============================================================
# 2. 去重
# ============================================================
before = len(df)
df = df.drop_duplicates()
print(f"去重: {before} → {len(df)} (删除 {before - len(df)} 条)")

# ============================================================
# 3. 薪资清洗 → 统一转为月薪(元)区间
# ============================================================
def _get_unit_mult(rest):
    """获取单位对应的乘数，若没有单位返回(1, None)表示需继承"""
    if '万/年' in rest: return 10000 / 12
    if '万' in rest:     return 10000
    if '千/年' in rest:  return 1000 / 12
    if '千' in rest:     return 1000
    if '/天' in rest or '元/天' in rest: return 21.75
    if '/时' in rest or '元/时' in rest: return 8 * 21.75
    return None  # 无单位，需继承


def parse_salary(s):
    """解析薪资字符串，返回 (最低月薪, 最高月薪)"""
    if pd.isna(s) or not isinstance(s, str):
        return np.nan, np.nan

    s = s.strip()
    s = re.sub(r'·\d+薪', '', s)
    parts = re.split(r'[-—]', s)

    if len(parts) >= 2:
        right_num_match = re.search(r'[\d.]+', parts[1].strip())
        right_rest = parts[1].strip()[right_num_match.end():] if right_num_match else ""

        right_mult = _get_unit_mult(right_rest)
        if right_mult is None:
            right_mult = 1  # 右边也没有单位，那就当纯月薪

        left_num_match = re.search(r'[\d.]+', parts[0].strip())
        left_rest = parts[0].strip()[left_num_match.end():] if left_num_match else ""
        left_mult = _get_unit_mult(left_rest)
        if left_mult is None:
            left_mult = right_mult  # 左边没单位就继承右边

        low = float(left_num_match.group()) * left_mult
        high = float(right_num_match.group()) * right_mult
    else:
        num_match = re.search(r'[\d.]+', s)
        rest = s[num_match.end():] if num_match else ""
        mult = _get_unit_mult(rest) or 1
        low = high = float(num_match.group()) * mult

    return int(low), int(high)


salary_parsed = df['岗位薪资'].apply(parse_salary)
df['最低月薪'] = salary_parsed.apply(lambda x: x[0])
df['最高月薪'] = salary_parsed.apply(lambda x: x[1])
df['平均月薪'] = df[['最低月薪', '最高月薪']].mean(axis=1)

print(f"\n薪资解析: 成功 {df['最低月薪'].notna().sum()} 条, 缺失 {df['最低月薪'].isna().sum()} 条")

# ============================================================
# 4. 城市/地区清洗 → 提取城市名
# ============================================================
def clean_city(area):
    if pd.isna(area) or not isinstance(area, str):
        return "未知"
    # "北京·朝阳区" → "北京"
    # "成都市·高新区" → "成都"
    # "远程办公" → "远程办公"
    # "上海·浦东新区" → "上海"
    city = area.split("·")[0].strip()
    # 去掉"市"后缀统一
    city = re.sub(r'市$', '', city)
    return city

df['城市'] = df['岗位地区'].apply(clean_city)
print(f"\n城市数: {df['城市'].nunique()} 个")
print(df['城市'].value_counts().head(10).to_string())

# ============================================================
# 5. 学历要求标准化
# ============================================================
edu_map = {
    '高中': '高中',
    '初中及以下': '高中及以下',
    '中技/中专': '中技/中专',
    '大专': '大专',
    '本科': '本科',
    '硕士': '硕士',
    '博士': '博士',
}
df['学历要求'] = df['学历要求'].fillna('不限')
# 统一"初中及以下"
df.loc[df['学历要求'] == '初中及以下', '学历要求'] = '高中及以下'
print(f"\n学历分布:\n{df['学历要求'].value_counts().to_string()}")

# ============================================================
# 6. 经验要求标准化
# ============================================================
exp_map = {
    '无需经验': '无需经验',
    '在校生/应届生': '应届生',
    '1年': '1-3年',
    '1年及以上': '1-3年',
}
df['经验要求'] = df['经验要求'].map(exp_map).fillna(df['经验要求'])
print(f"\n经验分布:\n{df['经验要求'].value_counts().to_string()}")

# ============================================================
# 7. 岗位标签清洗 → 去空管、去重、清理
# ============================================================
def clean_tags(tag_str):
    if pd.isna(tag_str) or not isinstance(tag_str, str):
        return ""
    tags = tag_str.split("|")
    # 去除空白标签和纯符号标签
    cleaned = []
    seen = set()
    for t in tags:
        t = t.strip()
        if t and len(t) >= 2 and t not in seen:
            cleaned.append(t)
            seen.add(t)
    return "|".join(cleaned)


df['岗位标签'] = df['岗位标签'].fillna("").apply(clean_tags)
empty_tags = (df['岗位标签'] == "").sum()
print(f"\n标签清洗: 空标签 {empty_tags} 条")

# ============================================================
# 8. HR活跃程度处理
# ============================================================
df['HR活跃程度'] = df['HR活跃程度'].fillna("未知")

# ============================================================
# 9. 删掉薪资异常值（日均 < 50 或月均 > 20万 的视为异常）
# ============================================================
before = len(df)
df = df[df['最低月薪'] >= 200]  # 月薪低于200的视为数据错误
df = df[df['最高月薪'] <= 200000]  # 月薪高于20万的视为高管/异常
print(f"\n薪资异常值过滤: {before} → {len(df)} (删除 {before - len(df)} 条)")

# ============================================================
# 10. 保存清洗后数据
# ============================================================
clean_path = os.path.join(DATA_DIR, "51job_clean.csv")
df.to_csv(clean_path, index=False, encoding="utf-8-sig")
print(f"\n清洗完成! 最终 {len(df)} 条数据 → {clean_path}")
print(f"\n字段: {list(df.columns)}")
print(f"\n前5行预览:")
print(df.head().to_string())
