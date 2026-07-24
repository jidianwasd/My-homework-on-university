"""
Hugging Face 开源模型生态数据分析
===================================
研究方向：
  ① 文本生成 (Text Generation)
  ② 图像分类 (Image Classification)
  ③ 文本生成图像 (Text-to-Image)

分析流程：
  (1) 爬取各方向下载量前100模型数据
  (2) 数据清洗、相关性分析、框架频次统计
  (3) 建立 ML 模型分析模型受欢迎的核心因素
  (4) 基于数据洞察，为 AI 初创团队提供策略建议

数据源: Hugging Face Hub API + HF-Mirror
"""

import os
import sys
import time
import json
import warnings
import re
from datetime import datetime

# Windows GBK 编码兼容
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# 可视化
import matplotlib
matplotlib.use("Agg")  # 非交互后端，适用于脚本/服务器
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns

# 机器学习
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    explained_variance_score
)
from sklearn.feature_selection import mutual_info_regression
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")

# ============================================================
# 全局配置
# ============================================================
HF_API_BASE = "https://huggingface.co/api"
HF_MIRROR_BASE = "https://hf-mirror.com/api"

# 三个研究方向及其对应的 HF pipeline tag
TASK_CONFIG = {
    "Text Generation": {
        "pipeline_tag": "text-generation",
        "label": "文本生成",
    },
    "Image Classification": {
        "pipeline_tag": "image-classification",
        "label": "图像分类",
    },
    "Text-to-Image": {
        "pipeline_tag": "text-to-image",
        "label": "文本生成图像",
    },
}

TOP_N = 100                  # 每个方向爬取模型数
REQUEST_TIMEOUT = 30         # 请求超时（秒）
MAX_RETRIES = 3              # 最大重试次数
RETRY_DELAY = 2              # 重试间隔（秒）

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output3")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 可选的 Hugging Face Token（用于提高 API 速率限制）
HF_TOKEN = os.environ.get("HF_TOKEN", os.environ.get("HUGGINGFACE_TOKEN", ""))

# ============================================================
# 第 0 部分：工具函数
# ============================================================

def safe_request(url: str, params: Optional[dict] = None,
                 use_mirror: bool = True) -> Optional[dict]:
    """
    带重试和自动镜像切换的 HTTP GET 请求。
    """
    bases = [HF_MIRROR_BASE, HF_API_BASE] if use_mirror else [HF_API_BASE]
    if url.startswith("http"):
        urls = [url]
    else:
        urls = [f"{base}{url}" for base in bases]

    headers = {"User-Agent": "homework3-analysis/1.0"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"

    for base_url in urls:
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(base_url, params=params, headers=headers,
                                    timeout=REQUEST_TIMEOUT)
                if resp.status_code == 200:
                    return resp.json()
                elif resp.status_code == 429:
                    wait = RETRY_DELAY * (2 ** attempt)
                    print(f"    速率限制，等待 {wait}s...")
                    time.sleep(wait)
                elif resp.status_code in (403, 401):
                    print(f"    HTTP {resp.status_code} @ {base_url} (需要认证)")
                    break
                else:
                    print(f"    HTTP {resp.status_code}: {base_url}")
                    break
            except requests.exceptions.RequestException as e:
                print(f"    请求异常 ({attempt+1}/{MAX_RETRIES}): {e}")
                time.sleep(RETRY_DELAY)
    return None


def parse_size_category(tags: List[str]) -> Tuple[str, Optional[float]]:
    """
    从模型 tags 中提取参数规模信息。
    返回: (size_category, exact_params_billions)
    """
    param_patterns = [
        # "7B", "13B parameters", "70b params"
        (r"(\d+\.?\d*)\s*[bB]\s*(?:illion)?\s*(?:parameters?|params?)?", 1),
        # "350M", "125m parameters"
        (r"(\d+\.?\d*)\s*[mM]\s*(?:illion)?\s*(?:parameters?|params?)?", 0.001),
        # "7.5 billion parameters"
        (r"(\d+\.?\d*)\s*billion\s*(?:parameters?|params?)?", 1),
        # "350 million params"
        (r"(\d+\.?\d*)\s*million\s*(?:parameters?|params?)?", 0.001),
        # "1.8 trillion parameters"
        (r"(\d+\.?\d*)\s*trillion\s*(?:parameters?|params?)?", 1000),
        # "num_params: 7B" 之类的特殊标记
        (r"num[_ ]?params?[:\s]*(\d+\.?\d*)\s*[bB]", 1),
    ]

    exact_params = None
    for tag in tags:
        for pattern, multiplier in param_patterns:
            m = re.search(pattern, str(tag), re.IGNORECASE)
            if m:
                val = float(m.group(1)) * multiplier
                if exact_params is None or val > exact_params:
                    exact_params = val
                break

    # 根据参数量确定类别
    if exact_params is not None:
        if exact_params < 1:
            category = "<1B"
        elif exact_params < 7:
            category = "1B-7B"
        elif exact_params < 13:
            category = "7B-13B"
        elif exact_params < 32:
            category = "13B-32B"
        elif exact_params < 70:
            category = "32B-70B"
        else:
            category = ">70B"
    else:
        category = "Unknown"

    return category, exact_params


def extract_arxiv(tags: List[str], card_data: Any) -> Optional[str]:
    """
    从 tags 或 model card 中提取 ArXiv ID 或论文链接。
    返回: "arXiv:XXXX.XXXXX" 或完整的 arxiv URL，或 None
    """
    arxiv_id_pattern = re.compile(
        r"(?:arxiv\s*[:#]?\s*)?(\d{4}\.\d{4,6}(?:v\d+)?)",
        re.IGNORECASE
    )
    arxiv_url_pattern = re.compile(
        r"https?://arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,6}(?:v\d+)?)",
        re.IGNORECASE
    )

    # 1) 从 tags 中查找
    for tag in tags:
        m = arxiv_id_pattern.search(str(tag))
        if m:
            return f"arXiv:{m.group(1)}"
        m2 = arxiv_url_pattern.search(str(tag))
        if m2:
            return f"arXiv:{m2.group(1)}"

    # 2) 从 model card 文本中查找
    if isinstance(card_data, dict):
        card_text = card_data.get("cardData", card_data)
        if isinstance(card_text, str):
            for pattern in (arxiv_id_pattern, arxiv_url_pattern):
                m = pattern.search(card_text)
                if m:
                    return f"arXiv:{m.group(1)}"

    return None


def extract_license(tags: List[str], model_info: dict) -> str:
    """
    提取开源协议信息。优先 cardData.license > config.license > tags 推断。
    """
    # 优先从 cardData 中获取
    card_data = model_info.get("cardData", {})
    if isinstance(card_data, dict):
        license_ = card_data.get("license", "")
        if license_:
            return str(license_)

    # 其次从 config 中获取
    config = model_info.get("config", {})
    if isinstance(config, dict):
        license_ = config.get("license", "")
        if license_:
            return str(license_)

    # 从 tags 中推断
    license_keywords = [
        "apache-2.0", "mit", "gpl", "bsd", "cc-by", "cc-by-sa",
        "cc-by-nc", "cc-by-nc-sa", "openrail", "bigcode-openrail",
        "llama2", "llama3", "llama3.1", "gemma", "mistral",
        "deepseek", "other", "unknown",
    ]
    for tag in tags:
        tag_lower = str(tag).lower()
        for kw in license_keywords:
            if kw in tag_lower:
                return str(tag)

    return "Not Specified"


def normalize_license(license_str: str) -> str:
    """将许可证名称标准化为常见类别。"""
    if not license_str:
        return "Not Specified"
    mapping = {
        "apache-2.0": "Apache-2.0",  "apache 2.0": "Apache-2.0",
        "mit": "MIT",
        "gpl-3.0": "GPL-3.0",       "gpl": "GPL",
        "bsd": "BSD",
        "cc-by-4.0": "CC-BY-4.0",
        "cc-by-sa-4.0": "CC-BY-SA-4.0",
        "cc-by-nc-4.0": "CC-BY-NC-4.0",
        "cc-by-nc-sa-4.0": "CC-BY-NC-SA-4.0",
        "openrail": "OpenRAIL",
        "bigcode-openrail-m": "BigCode-OpenRAIL",
        "creativeml-openrail-m": "CreativeML-OpenRAIL",
        "llama2": "Llama-2",        "llama3": "Llama-3",
        "llama3.1": "Llama-3.1",
        "gemma": "Gemma",
        "deepseek": "DeepSeek",
        "other": "Other",           "unknown": "Unknown",
    }
    lower = license_str.lower().replace("_", "-").replace(" ", "-")
    for key, value in mapping.items():
        if key in lower:
            return value
    if len(license_str) > 50:
        return license_str[:47] + "..."
    return license_str


# ============================================================
# 第 1 部分：数据爬取
# ============================================================

def fetch_models_by_task(task_name: str, config: dict,
                         top_n: int = TOP_N) -> pd.DataFrame:
    """
    通过 Hugging Face API 爬取指定任务方向下载量排名前 N 的模型。
    """
    print(f"\n{'='*60}")
    print(f"爬取方向: {config['label']} ({task_name})")
    print(f"{'='*60}")

    endpoint = "/models"
    params = {
        "pipeline_tag": config["pipeline_tag"],
        "sort": "downloads",
        "direction": "-1",
        "limit": min(top_n, 100),
        "full": "true",
        "config": "true",
    }

    data = safe_request(endpoint, params=params)
    if data is None:
        print(f"  [WARN] 无法获取 {config['label']} 数据，尝试不带 config...")
        params["full"] = "false"
        params["config"] = "false"
        data = safe_request(endpoint, params=params)

    if data is None:
        print(f"  [FAIL] 爬取失败")
        return pd.DataFrame()

    print(f"  获取到 {len(data)} 条模型记录")

    models = []
    for i, model in enumerate(
        tqdm(data[:top_n], desc=f"  处理 {config['label']}")
    ):
        try:
            model_id = model.get("modelId", model.get("id", ""))
            if not model_id:
                continue

            # 基础信息 —— 兼容 API v1 和 v2 字段名
            downloads = model.get("downloads", model.get("downloadsAllTime",
                                     model.get("allTimeDownloads", 0)))
            likes = model.get("likes", model.get("upvotes", 0))
            last_modified = model.get("lastModified", model.get("last_modified", ""))
            tags = model.get("tags", [])

            # 提取框架信息
            frameworks = []
            framework_keywords = [
                "pytorch", "tensorflow", "jax", "onnx", "safetensors",
                "transformers", "diffusers", "gguf", "mlx", "coreml",
                "tflite", "paddlepaddle", "mindspore",
            ]
            for tag in tags:
                tag_lower = str(tag).lower()
                for fw in framework_keywords:
                    if fw in tag_lower:
                        frameworks.append(str(tag))
                        break

            # 参数量
            size_category, exact_params = parse_size_category(tags)

            # ArXiv 论文
            card_data = model.get("cardData", {})
            arxiv = extract_arxiv(tags, card_data)

            # 许可证
            license_raw = extract_license(tags, model)
            license_normalized = normalize_license(license_raw)

            # 作者
            author = model.get("author", model.get("_id", ""))
            if not author or author == model_id:
                author = model_id.split("/")[0] if "/" in model_id else "Unknown"

            # 模型文件总大小
            siblings = model.get("siblings", [])
            total_size_bytes = sum(
                s.get("size", 0) for s in siblings
                if isinstance(s, dict) and s.get("size")
            )

            models.append({
                "model_id": model_id,
                "task": task_name,
                "pipeline_tag": config["pipeline_tag"],
                "downloads": int(downloads) if downloads else 0,
                "likes": int(likes) if likes else 0,
                "author": author,
                "last_modified": last_modified,
                "size_category": size_category,
                "exact_params_billions": exact_params,
                "frameworks": "; ".join(frameworks) if frameworks else "Not Specified",
                "framework_list": frameworks,
                "license_raw": license_raw,
                "license": license_normalized,
                "arxiv": arxiv or "None",
                "has_paper": arxiv is not None,
                "total_size_bytes": total_size_bytes,
                "tags": "; ".join([str(t) for t in tags[:30]]) if tags else "",
            })
            time.sleep(0.1)

        except Exception as e:
            print(f"  [WARN] 处理模型 {model.get('id', model.get('modelId', '?'))} 时出错: {e}")
            continue

    df = pd.DataFrame(models)
    print(f"  [OK] 成功采集 {len(df)} 条有效记录")
    return df


# ============================================================
# 第 2 部分：数据清洗与分析
# ============================================================

def clean_and_preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据清洗：处理缺失值、异常值缩尾、对数变换。
    """
    if len(df) == 0:
        return df

    print(f"\n{'='*60}")
    task_label = df['task'].iloc[0] if 'task' in df.columns else 'Unknown'
    print(f"数据清洗 - {task_label}")
    print(f"{'='*60}")

    df = df.copy()
    print(f"  原始记录数: {len(df)}")

    # 2.1 缺失值统计与填充
    print("  缺失值统计:")
    for col in ["downloads", "likes", "size_category", "license", "frameworks"]:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            print(f"    {col}: {n_missing} ({n_missing/len(df)*100:.1f}%)")

    df["downloads"] = df["downloads"].fillna(0).astype(int)
    df["likes"]      = df["likes"].fillna(0).astype(int)
    df["size_category"] = df["size_category"].fillna("Unknown")
    df["license"]     = df["license"].fillna("Not Specified")
    df["frameworks"]  = df["frameworks"].fillna("Not Specified")
    df["has_paper"]   = df["has_paper"].fillna(False)
    df["exact_params_billions"] = df["exact_params_billions"].fillna(-1)

    # 2.2 处理 last_modified → 日期（统一为 tz-naive）
    df["last_modified_date"] = pd.to_datetime(df["last_modified"], errors="coerce")
    df["last_modified_date"] = df["last_modified_date"].dt.tz_localize(None)
    now_ts = pd.Timestamp.now()
    df["days_since_update"] = (
        (now_ts - df["last_modified_date"]).dt.days.fillna(365).astype(int)
    )

    # 2.3 剔除下载量为 0 的记录
    zero_downloads = (df["downloads"] == 0).sum()
    if zero_downloads > 0:
        print(f"  移除 {zero_downloads} 条下载量为 0 的记录")
        df = df[df["downloads"] > 0].copy()

    # 2.4 IQR 方法检测并 Winsorize 异常值（缩尾处理）
    for col in ["downloads", "likes"]:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 3 * IQR
        upper = Q3 + 3 * IQR
        outlier_mask = (df[col] < lower) | (df[col] > upper)
        n_outliers = outlier_mask.sum()
        if n_outliers > 0:
            print(f"  {col}: {n_outliers} 个异常值 → IQR 缩尾至 [{int(lower):,}, {int(upper):,}]")
            df.loc[df[col] < lower, col] = int(lower)
            df.loc[df[col] > upper, col] = int(upper)

    # 2.5 对数变换（缩尾后重新计算）
    df["log_downloads"] = np.log1p(df["downloads"])
    df["log_likes"] = np.log1p(df["likes"])

    # 2.6 描述性统计
    print(f"\n  清洗后记录数: {len(df)}")
    print(f"  下载量: min={df['downloads'].min():,}  median={df['downloads'].median():,.0f}  "
          f"mean={df['downloads'].mean():,.0f}  max={df['downloads'].max():,}")
    print(f"  点赞数: min={df['likes'].min():,}  median={df['likes'].median():,.0f}  "
          f"mean={df['likes'].mean():,.0f}  max={df['likes'].max():,}")

    return df


def analyze_correlation(df: pd.DataFrame, task_label: str) -> dict:
    """
    下载量与点赞数的线性相关关系分析（Pearson / Spearman / log-log R²）。
    """
    print(f"\n--- {task_label} 相关性分析 ---")

    r_pearson, p_pearson = pearsonr(df["downloads"], df["likes"])
    print(f"  Pearson r (原始)   = {r_pearson:.4f}, p = {p_pearson:.6f}")

    r_log, p_log = pearsonr(df["log_downloads"], df["log_likes"])
    print(f"  Pearson r (log)    = {r_log:.4f}, p = {p_log:.6f}")

    r_spearman, p_spearman = spearmanr(df["downloads"], df["likes"])
    print(f"  Spearman ρ         = {r_spearman:.4f}, p = {p_spearman:.6f}")

    # 对数-对数线性回归 R²
    X = df["log_downloads"].values.reshape(-1, 1)
    y = df["log_likes"].values
    lr = LinearRegression().fit(X, y)
    r2 = lr.score(X, y)
    print(f"  R² (log-log)       = {r2:.4f}")

    # 定性判断
    abs_r = abs(r_pearson)
    if abs_r < 0.3:
        strength = "弱"
    elif abs_r < 0.5:
        strength = "中等"
    elif abs_r < 0.7:
        strength = "较强"
    else:
        strength = "强"
    direction = "正" if r_pearson > 0 else "负"
    print(f"  结论: {direction}相关，相关性{strength}（|r|={abs_r:.3f}）")

    return {
        "pearson_r": r_pearson,       "pearson_p": p_pearson,
        "pearson_r_log": r_log,       "pearson_p_log": p_log,
        "spearman_rho": r_spearman,   "spearman_p": p_spearman,
        "r2_log": r2,
    }


def analyze_frameworks(df: pd.DataFrame, task_label: str) -> pd.DataFrame:
    """
    分析各支持框架的出现频次与占比。
    """
    print(f"\n--- {task_label} 框架频次分析 ---")

    all_frameworks = []
    for fw_list in df["framework_list"]:
        if isinstance(fw_list, list) and fw_list:
            all_frameworks.extend(fw_list)

    if not all_frameworks:
        print("  无框架数据")
        return pd.DataFrame()

    counter = Counter(all_frameworks)
    fw_df = pd.DataFrame(
        {"framework": k, "count": v}
        for k, v in counter.most_common(20)
    )
    # 占比：出现该框架的模型数 / 总模型数
    fw_df["percentage"] = (fw_df["count"] / len(df) * 100).round(1)

    print(f"  共 {len(counter)} 种框架标签")
    print("  前 10 框架:")
    for _, row in fw_df.head(10).iterrows():
        print(f"    {row['framework']:30s}: {row['count']:4d} ({row['percentage']:5.1f}%)")

    return fw_df


# ============================================================
# 第 3 部分：机器学习建模
# ============================================================

def build_popularity_model(df: pd.DataFrame, task_label: str,
                           target: str = "downloads") -> dict:
    """
    建立 ML 模型，分析决定模型受欢迎程度的核心因素。

    参数:
        df: 清洗后的数据框
        task_label: 任务标签
        target: 目标变量 "downloads" 或 "likes"
    """
    print(f"\n{'='*60}")
    print(f"ML 建模 - {task_label} (目标: {target})")
    print(f"{'='*60}")

    df_model = df.copy()

    # ---- 3.1 特征工程 ----
    y = np.log1p(df_model[target].values)
    print(f"  目标变量 log({target}+1): mean={y.mean():.2f}, std={y.std():.2f}")

    features = pd.DataFrame(index=df_model.index)

    # 是否有论文
    features["has_paper"] = df_model["has_paper"].astype(int)

    # 参数量（连续值，缺失填中位数）
    params = df_model["exact_params_billions"].copy()
    params_valid = params[params >= 0]
    median_params = params_valid.median() if len(params_valid) > 0 else 1.0
    params = params.replace(-1, median_params)
    features["params_billions"] = params

    # 参数量类别（有序编码）
    size_order = {
        "<1B": 0, "1B-7B": 1, "7B-13B": 2,
        "13B-32B": 3, "32B-70B": 4, ">70B": 5, "Unknown": -1,
    }
    features["size_category_encoded"] = (
        df_model["size_category"].map(size_order).fillna(-1).astype(int)
    )

    # 距上次更新天数
    features["days_since_update"] = df_model["days_since_update"].clip(0, 365 * 3)

    # 许可证（Top 10 + Other）
    top_licenses = df_model["license"].value_counts().head(10).index.tolist()
    features["license_simplified"] = df_model["license"].apply(
        lambda x: x if x in top_licenses else "Other"
    )

    # 框架数量
    features["num_frameworks"] = df_model["framework_list"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    # 主要框架
    features["primary_framework"] = df_model["framework_list"].apply(
        lambda x: x[0] if isinstance(x, list) and len(x) > 0 else "None"
    )

    # 模型 ID 长度（复杂度代理）
    features["model_id_length"] = df_model["model_id"].str.len()

    # 是否有 safetensors 格式
    features["has_safetensors"] = (
        df_model["frameworks"].str.contains("safetensors", case=False, na=False)
        .astype(int)
    )

    # ---- 3.2 预处理管道 ----
    numeric_features = [
        "has_paper", "params_billions", "size_category_encoded",
        "days_since_update", "num_frameworks", "model_id_length",
        "has_safetensors",
    ]
    categorical_features = ["license_simplified", "primary_framework"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=15),
             categorical_features),
        ]
    )

    print(f"  数值特征: {numeric_features}")
    print(f"  分类特征: {categorical_features}")

    # ---- 3.3 划分训练 / 测试集 ----
    X_train, X_test, y_train, y_test = train_test_split(
        features, y, test_size=0.25, random_state=42
    )
    print(f"  训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

    # ---- 3.4 三种模型对比 ----
    models = {
        "Linear Regression": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(
                n_estimators=200, max_depth=8, min_samples_leaf=3,
                random_state=42, n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                min_samples_leaf=3, random_state=42,
            )),
        ]),
    }

    results = {}
    for name, pipeline in models.items():
        print(f"\n  --- {name} ---")
        try:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)

            cv_scores = cross_val_score(
                pipeline, features, y, cv=min(5, len(features)),
                scoring="r2", n_jobs=-1,
            )

            print(f"    MSE  = {mse:.4f}")
            print(f"    MAE  = {mae:.4f}")
            print(f"    R²   = {r2:.4f}")
            print(f"    CV R² ({len(cv_scores)}-fold) = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

            results[name] = {
                "mse": mse, "mae": mae, "r2": r2,
                "cv_r2_mean": cv_scores.mean(),
                "cv_r2_std": cv_scores.std(),
                "pipeline": pipeline,
            }
        except Exception as e:
            print(f"    [FAIL] 训练失败: {e}")

    # ---- 3.5 特征重要性（Random Forest） ----
    if "Random Forest" in results:
        imp_pipeline = results["Random Forest"]["pipeline"]
        preprocessor_fitted = imp_pipeline.named_steps["preprocessor"]
        cat_encoder = preprocessor_fitted.named_transformers_["cat"]
        try:
            cat_features_out = list(
                cat_encoder.get_feature_names_out(categorical_features)
            )
        except Exception:
            cat_features_out = categorical_features

        all_feature_names = numeric_features + cat_features_out
        rf = imp_pipeline.named_steps["regressor"]

        if len(all_feature_names) == len(rf.feature_importances_):
            imp_df = pd.DataFrame({
                "feature": all_feature_names,
                "importance": rf.feature_importances_,
            }).sort_values("importance", ascending=False)

            print(f"\n  --- 特征重要性 Top 15 (Random Forest) ---")
            for _, row in imp_df.head(15).iterrows():
                print(f"    {row['feature']:40s} {row['importance']:.4f}")
            results["feature_importance"] = imp_df
        else:
            print(f"    [WARN] 特征名数量不匹配: "
                  f"{len(all_feature_names)} vs {len(rf.feature_importances_)}")

    # ---- 3.6 互信息分析 ----
    print(f"\n  --- 互信息 (Mutual Information) ---")
    mi_features = features.copy()
    for cat_col in categorical_features:
        mi_features[cat_col] = LabelEncoder().fit_transform(
            mi_features[cat_col].astype(str)
        )
    mi_features = mi_features.fillna(0)

    mi_scores = mutual_info_regression(mi_features, y, random_state=42)
    mi_df = pd.DataFrame({
        "feature": mi_features.columns,
        "mi_score": mi_scores,
    }).sort_values("mi_score", ascending=False)
    for _, row in mi_df.iterrows():
        print(f"    {row['feature']:40s} {row['mi_score']:.4f}")
    results["mutual_information"] = mi_df

    return results


# ============================================================
# 第 4 部分：数据可视化
# ============================================================

def _setup_fonts() -> bool:
    """
    配置 matplotlib 中文字体。通过 font_manager 注册系统字体。
    """
    from matplotlib import font_manager

    font_paths = [
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]

    for fp in font_paths:
        if os.path.exists(fp):
            font_manager.fontManager.addfont(fp)
            prop = font_manager.FontProperties(fname=fp)
            font_name = prop.get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            print(f"  中文字体已配置: {font_name} ({fp})")
            return True

    plt.rcParams["axes.unicode_minus"] = False
    print("  [WARN] 未检测到中文字体文件，图表将使用英文标签")
    return False


def create_visualizations(
    all_data: Dict[str, pd.DataFrame],
    corr_results: Dict[str, dict],
    fw_results: Dict[str, pd.DataFrame],
    ml_results: Optional[Dict[str, dict]] = None,
):
    """创建综合分析可视化图表。"""
    print(f"\n{'='*60}")
    print("生成可视化图表")
    print(f"{'='*60}")

    sns.set_style("whitegrid")
    cn_ok = _setup_fonts()
    colors = sns.color_palette("husl", 8)

    task_keys = list(all_data.keys())

    # 中文 / 英文标签映射
    def L(cn, en):
        """根据字体可用性返回中文或英文标签。"""
        return cn if cn_ok else en

    # ---- 4.1 下载量 vs 点赞数散点图（三个方向） ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, task in zip(axes, task_keys):
        df = all_data[task]
        if len(df) == 0:
            ax.set_title(L(f"{TASK_CONFIG[task]['label']}\n(无数据)",
                           f"{task}\n(no data)"), fontsize=12)
            continue
        idx = task_keys.index(task)
        ax.scatter(df["log_downloads"], df["log_likes"],
                   alpha=0.6, s=50, c=[colors[idx % len(colors)]],
                   edgecolors="white", linewidth=0.5)
        # 拟合线
        X = df["log_downloads"].values.reshape(-1, 1)
        lr = LinearRegression().fit(X, df["log_likes"].values)
        x_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
        ax.plot(x_line, lr.predict(x_line), "r--", linewidth=2, alpha=0.8)
        r_val = corr_results.get(task, {}).get("pearson_r_log", 0)
        ax.set_title(f"{TASK_CONFIG[task]['label']}\nr={r_val:.3f}",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("log(Downloads + 1)", fontsize=10)
        ax.set_ylabel("log(Likes + 1)", fontsize=10)
    fig.suptitle(L("下载量与点赞数相关性分析（对数尺度）",
                   "Correlation: Downloads vs Likes (log scale)"),
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, "01_下载量与点赞数相关性散点图.png")

    # ---- 4.2 框架频次对比（三个方向） ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, task in zip(axes, task_keys):
        fw_df = fw_results.get(task)
        if fw_df is None or len(fw_df) == 0:
            ax.set_title(L(f"{TASK_CONFIG[task]['label']}\n(无数据)",
                           f"{task}\n(no data)"), fontsize=12)
            continue
        top10 = fw_df.head(10)
        ax.barh(range(len(top10)), top10["count"].values,
                color=colors[:len(top10)], edgecolor="white")
        ax.set_yticks(range(len(top10)))
        ax.set_yticklabels(top10["framework"].values, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(L("出现频次", "Frequency"), fontsize=10)
        ax.set_title(TASK_CONFIG[task]["label"], fontsize=13, fontweight="bold")
        for i, (count, pct) in enumerate(zip(top10["count"], top10["percentage"])):
            ax.text(count + max(top10["count"]) * 0.02, i,
                    f"{pct}%", va="center", fontsize=8)
    fig.suptitle(L("各方向支持框架频次对比 (Top 10)",
                   "Framework Frequency by Task (Top 10)"),
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, "02_各方向支持框架频次对比.png")

    # ---- 4.3 下载量分布（箱线图 + 小提琴图） ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    download_data = [all_data[t]["log_downloads"].values
                     for t in task_keys if len(all_data[t]) > 0]
    labels = [TASK_CONFIG[t]["label"] for t in task_keys]

    bp = axes[0].boxplot(download_data, labels=labels,
                         patch_artist=True, widths=0.5)
    for patch, color in zip(bp["boxes"], colors[:len(labels)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    axes[0].set_ylabel("log(Downloads + 1)", fontsize=10)
    axes[0].set_title(L("下载量分布（箱线图）", "Downloads Distribution (Boxplot)"),
                      fontsize=13, fontweight="bold")

    vp = axes[1].violinplot(download_data,
                            positions=range(1, len(labels) + 1),
                            showmeans=True, showmedians=True)
    for i, body in enumerate(vp["bodies"]):
        body.set_facecolor(colors[i % len(colors)])
        body.set_alpha(0.6)
    axes[1].set_xticks(range(1, len(labels) + 1))
    axes[1].set_xticklabels(labels, fontsize=10)
    axes[1].set_ylabel("log(Downloads + 1)", fontsize=10)
    axes[1].set_title(L("下载量分布（小提琴图）", "Downloads Distribution (Violin)"),
                      fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "03_下载量分布图.png")

    # ---- 4.4 特征重要性（若存在 ML 结果） ----
    if ml_results:
        for task, result in ml_results.items():
            if "feature_importance" not in result:
                continue
            imp_df = result["feature_importance"].head(15)

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.barh(range(len(imp_df)), imp_df["importance"].values,
                    color=colors[:len(imp_df)], edgecolor="white")
            ax.set_yticks(range(len(imp_df)))
            ax.set_yticklabels(imp_df["feature"].values, fontsize=9)
            ax.invert_yaxis()
            ax.set_xlabel("Feature Importance", fontsize=11)
            ax.set_title(
                L(f"特征重要性排名 - {TASK_CONFIG[task]['label']}\n(Random Forest)",
                  f"Feature Importance - {task}\n(Random Forest)"),
                fontsize=14, fontweight="bold",
            )
            for i, v in enumerate(imp_df["importance"].values):
                ax.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8)
            plt.tight_layout()
            task_slug = task.lower().replace(" ", "_")
            _save_fig(fig, f"04_特征重要性_{task_slug}.png")

    # ---- 4.5 各方向 Top 15 下载量模型 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, task in zip(axes, task_keys):
        df = all_data[task]
        if len(df) == 0:
            ax.set_title(L(f"{TASK_CONFIG[task]['label']}\n(无数据)",
                           f"{task}\n(no data)"), fontsize=12)
            continue
        top15 = df.nlargest(15, "downloads")[["model_id", "downloads"]].copy()
        top15["short_name"] = top15["model_id"].apply(
            lambda x: x[:35] + "..." if len(x) > 35 else x
        )
        ax.barh(range(len(top15)), top15["downloads"].values / 1e6,
                color=colors[:len(top15)], edgecolor="white")
        ax.set_yticks(range(len(top15)))
        ax.set_yticklabels(top15["short_name"].values, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Downloads (Millions)", fontsize=10)
        ax.set_title(f"{TASK_CONFIG[task]['label']}\nTop 15",
                     fontsize=12, fontweight="bold")
        ax.xaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:.0f}M"))
    fig.suptitle(L("各方向下载量 Top 15 模型", "Top 15 Models by Downloads"),
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save_fig(fig, "05_各方向下载量Top15模型.png")

    # ---- 4.6 许可证分布饼图 ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    # 收集全局许可证用于统一图例
    all_licenses_global: List[str] = []
    for df in all_data.values():
        if len(df) > 0:
            all_licenses_global.extend(df["license"].value_counts().head(8).index)
    unique_licenses = list(dict.fromkeys(all_licenses_global))  # 去重保序

    for ax, task in zip(axes, task_keys):
        df = all_data[task]
        if len(df) == 0:
            ax.set_title(L(f"{TASK_CONFIG[task]['label']}\n(无数据)",
                           f"{task}\n(no data)"), fontsize=12)
            continue
        license_counts = df["license"].value_counts()
        threshold = max(0.03 * len(df), 1)
        merged = {}
        others_count = 0
        for lic, cnt in license_counts.items():
            if cnt >= threshold:
                merged[lic] = cnt
            else:
                others_count += cnt
        if others_count > 0:
            merged["Others"] = others_count

        ax.pie(merged.values(), labels=None, autopct="%1.1f%%",
               colors=colors[:len(merged)], startangle=90,
               textprops={"fontsize": 7}, pctdistance=0.75)
        ax.set_title(TASK_CONFIG[task]["label"], fontsize=12, fontweight="bold")

    # 统一图例（使用独立 Patch，不依赖循环内变量）
    license_patches = []
    for i, lic in enumerate(unique_licenses[:10]):
        license_patches.append(
            mpatches.Patch(color=colors[i % len(colors)], label=lic)
        )
    if license_patches:
        fig.legend(handles=license_patches, title="License",
                   loc="lower center", ncol=min(6, len(license_patches)),
                   fontsize=8, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(L("各方向模型开源协议分布", "License Distribution by Task"),
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, "06_各方向开源协议分布.png")


def _save_fig(fig: plt.Figure, filename: str):
    """保存图表并关闭。"""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {path}")


# ============================================================
# 第 5 部分：综合报告
# ============================================================

def generate_report(
    all_data: Dict[str, pd.DataFrame],
    corr_results: Dict[str, dict],
    fw_results: Dict[str, pd.DataFrame],
    ml_results: Dict[str, dict],
    selected_task: str,
) -> str:
    """生成综合 Markdown 分析报告 + JSON 结构化数据。"""
    print(f"\n{'='*60}")
    print("生成分析报告")
    print(f"{'='*60}")

    L = []
    L.append("=" * 70)
    L.append("Hugging Face 开源模型生态数据分析报告")
    L.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append("=" * 70)

    # ---- 一、数据概览 ----
    L.append("\n## 一、数据概览\n")
    for task, df in all_data.items():
        label = TASK_CONFIG[task]["label"]
        L.append(f"### {label} ({task})")
        if len(df) == 0:
            L.append("  (无数据)\n")
            continue
        L.append(f"  - 采集模型数: {len(df)}")
        L.append(f"  - 总下载量: {df['downloads'].sum():,}")
        L.append(f"  - 最高下载量: {df['downloads'].max():,} "
                 f"({df.loc[df['downloads'].idxmax(), 'model_id']})")
        L.append(f"  - 中位下载量: {df['downloads'].median():,.0f}")
        L.append(f"  - 平均点赞数: {df['likes'].mean():,.0f}")
        L.append(f"  - 关联论文比例: {df['has_paper'].mean()*100:.1f}%")
        L.append(f"  - 参数量已知比例: "
                 f"{(df['exact_params_billions'] >= 0).mean()*100:.1f}%")
        L.append("")

    # ---- 二、相关性 ----
    L.append("## 二、下载量与点赞数相关性分析\n")
    L.append("| 方向 | Pearson r (原始) | Pearson r (log) | Spearman ρ | "
             "R² (log) | 结论 |")
    L.append("|------|------------------|-----------------|------------|"
             "----------|------|")
    for task, corr in corr_results.items():
        label = TASK_CONFIG[task]["label"]
        abs_r = abs(corr["pearson_r"])
        if abs_r < 0.3:
            s = "弱"
        elif abs_r < 0.5:
            s = "中等"
        elif abs_r < 0.7:
            s = "较强"
        else:
            s = "强"
        d = "正" if corr["pearson_r"] > 0 else "负"
        L.append(f"| {label} | {corr['pearson_r']:.3f} | "
                 f"{corr['pearson_r_log']:.3f} | {corr['spearman_rho']:.3f} | "
                 f"{corr['r2_log']:.3f} | {d}相关({s}) |")
    L.append("")

    # ---- 三、框架 ----
    L.append("## 三、支持框架分析\n")
    for task, fw_df_ in fw_results.items():
        label = TASK_CONFIG[task]["label"]
        L.append(f"### {label}")
        if fw_df_ is not None and len(fw_df_) > 0:
            for _, row in fw_df_.head(8).iterrows():
                L.append(f"  - {row['framework']}: {row['count']} "
                         f"({row['percentage']}%)")
        else:
            L.append("  (无数据)")
        L.append("")

    # ---- 四、ML 建模 ----
    L.append("## 四、机器学习建模结果\n")
    L.append(f"选定方向: **{TASK_CONFIG[selected_task]['label']}** "
             f"({selected_task})\n")
    L.append(f"样本量: {len(all_data[selected_task])}")
    L.append(f"目标变量: log(downloads + 1)\n")

    if selected_task in ml_results:
        mr = ml_results[selected_task]
        L.append("### 模型性能对比\n")
        L.append("| 模型 | MSE | MAE | R² | CV R² |")
        L.append("|------|-----|-----|----|-------|")
        for model_name, metrics in mr.items():
            if model_name in ("feature_importance", "mutual_information"):
                continue
            if isinstance(metrics, dict) and "mse" in metrics:
                L.append(f"| {model_name} | {metrics['mse']:.4f} | "
                         f"{metrics['mae']:.4f} | {metrics['r2']:.4f} | "
                         f"{metrics['cv_r2_mean']:.4f} ± "
                         f"{metrics['cv_r2_std']:.4f} |")
        L.append("")

        if "feature_importance" in mr:
            L.append("### 特征重要性排名 (Top 10)\n")
            for _, row in mr["feature_importance"].head(10).iterrows():
                L.append(f"  - **{row['feature']}**: {row['importance']:.4f}")
            L.append("")

        if "mutual_information" in mr:
            L.append("### 互信息得分 (Top 10)\n")
            for _, row in mr["mutual_information"].head(10).iterrows():
                L.append(f"  - **{row['feature']}**: {row['mi_score']:.4f}")
            L.append("")

    # ---- 五、策略建议 ----
    L.append("## 五、策略建议（AI 初创团队技术负责人视角）\n")
    L.append(f"基于对 **{TASK_CONFIG[selected_task]['label']}** 方向的深入分析，"
             "以下是提升开源模型社区影响力和下载量的核心策略：\n")

    df_sel = all_data[selected_task]
    suggestions = generate_strategic_suggestions(df_sel, selected_task, ml_results)
    for i, sug in enumerate(suggestions, 1):
        L.append(f"### 策略 {i}: {sug['title']}")
        L.append(f"{sug['content']}")
        L.append("")

    # 写入 TXT
    report_text = "\n".join(L)
    path_txt = os.path.join(OUTPUT_DIR, "analysis_report.txt")
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"  [OK] {path_txt}")

    # 写入 JSON
    json_data = {
        "report_time": datetime.now().isoformat(),
        "data_summary": {
            task: {
                "count": len(df),
                "total_downloads": int(df["downloads"].sum()) if len(df) > 0 else 0,
                "median_downloads": float(df["downloads"].median()) if len(df) > 0 else 0,
                "total_likes": int(df["likes"].sum()) if len(df) > 0 else 0,
                "paper_ratio": float(df["has_paper"].mean()) if len(df) > 0 else 0,
            }
            for task, df in all_data.items()
        },
        "correlations": {
            task: {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                   for k, v in corr.items()}
            for task, corr in corr_results.items()
        },
        "ml_results_summary": {
            selected_task: {
                k: {mk: (float(mv) if isinstance(mv, (np.floating, np.integer)) else mv)
                    for mk, mv in v.items() if mk != "pipeline"}
                for k, v in ml_results.get(selected_task, {}).items()
                if k not in ("feature_importance", "mutual_information")
            }
        } if selected_task in ml_results else {},
        "strategic_suggestions": suggestions,
    }
    path_json = os.path.join(OUTPUT_DIR, "analysis_data.json")
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2, default=str)
    print(f"  [OK] {path_json}")

    return report_text


def generate_strategic_suggestions(
    df: pd.DataFrame, task: str, ml_results: Dict[str, dict]
) -> List[dict]:
    """基于数据分析生成 7 条策略建议。"""
    suggestions = []

    high_thresh = df["downloads"].quantile(0.8)
    low_thresh = df["downloads"].quantile(0.2)
    high = df[df["downloads"] >= high_thresh]
    low = df[df["downloads"] < low_thresh]

    # 1) 论文关联
    paper_high = high["has_paper"].mean()
    paper_low = low["has_paper"].mean()
    suggestions.append({
        "title": "与学术论文深度绑定",
        "content": (
            f"高下载量模型中 **{paper_high*100:.0f}%** 关联了学术论文，"
            f"而低下载量模型仅 **{paper_low*100:.0f}%**。"
            "建议发布模型时同步公开技术报告或 ArXiv 论文，"
            "并在 Hugging Face Model Card 中明确标注 ArXiv ID —— "
            "这不仅提升可信度，还能通过学术引用带来持续的社区关注。"
        ),
    })

    # 2) 框架选择
    fw_list = []
    for fws in high["framework_list"]:
        if isinstance(fws, list):
            fw_list.extend(fws)
    if fw_list:
        top_fw = Counter(fw_list).most_common(3)
        fw_names = "、".join(f[0] for f in top_fw)
        suggestions.append({
            "title": "多框架覆盖与格式标准化",
            "content": (
                f"高下载量模型的 Top 3 框架为: **{fw_names}**。"
                "建议同时提供 **PyTorch 原生权重 + safetensors 格式**"
                "（更安全、加载更快），并在可能时提供 **GGUF / ONNX** 部署格式。"
                "safetensors 已成为社区下载的隐性门槛——缺失该格式会让用户担忧安全性。"
            ),
        })

    # 3) 许可证
    license_high = high["license"].value_counts()
    if len(license_high) > 0:
        top_license = license_high.index[0]
        suggestions.append({
            "title": "选择社区友好的开源许可证",
            "content": (
                f"在 {TASK_CONFIG[task]['label']} 方向，高下载量模型首选的许可证为 "
                f"**{top_license}**。宽松许可证（Apache-2.0、MIT）显著降低商业应用门槛。"
                "建议采用 **Apache-2.0** 或 **MIT**；若需兼顾负责任使用，可考虑 "
                "**OpenRAIL** 系列许可证（开放与安全之间的平衡）。"
            ),
        })

    # 4) 模型规模
    params_high_valid = high["exact_params_billions"]
    params_high_valid = params_high_valid[params_high_valid > 0]
    if len(params_high_valid) > 0:
        median_high = params_high_valid.median()
        suggestions.append({
            "title": "精准的模型规模定位",
            "content": (
                f"高下载量模型的中位参数量约 **{median_high:.1f}B**。"
                "建议提供多规模版本（small / base / large），覆盖端侧部署到云端推理。"
                "小模型降低试用成本，大模型展示技术实力。"
                "**关键**：在 Model Card 中明确标注参数量与推理内存需求，"
                "降低用户的评估门槛。"
            ),
        })

    # 5) 更新维护
    days_high = high["days_since_update"].median()
    days_low = low["days_since_update"].median()
    suggestions.append({
        "title": "建立持续更新与社区互动机制",
        "content": (
            f"高下载量模型距上次更新约 **{days_high:.0f} 天**，"
            f"低下载量模型约 **{days_low:.0f} 天**。建议: "
            "**(a)** 每季度至少一次更新（即使小改进也能维持活跃度）；"
            "**(b)** 在 HF Discussions 积极回应问题；"
            "**(c)** 发布 Colab notebook 示例；"
            "**(d)** 在社交媒体分享 Benchmark 结果与使用案例。"
        ),
    })

    # 6) Model Card
    suggestions.append({
        "title": "打造信息完整的 Model Card",
        "content": (
            "Model Card 是用户的'第一印象'。务必包含: "
            "使用场景说明、输入输出格式示例、性能 Benchmark、已知局限性、"
            "硬件需求、推理代码示例、训练数据来源。"
            "使用 Hugging Face 推荐的 Model Card 模板，以英文为主覆盖全球开发者。"
        ),
    })

    # 7) 差异化
    suggestions.append({
        "title": "差异化技术定位与生态整合",
        "content": (
            "Hugging Face 每日有数百新模型，同质化严重。建议: "
            "**(a)** 瞄准垂直领域（医疗、法律、代码生成）；"
            "**(b)** 提供 LoRA / QLoRA 适配器和量化版本；"
            "**(c)** 深度集成主流框架（Transformers、Diffusers、LangChain 等）；"
            "**(d)** 多语言支持覆盖非英语用户；"
            "**(e)** 上线 HF Spaces 可交互 Demo，让用户零成本体验模型效果。"
        ),
    })

    return suggestions


# ============================================================
# 主流程
# ============================================================

def main():
    """主函数。"""
    print("=" * 70)
    print("Hugging Face 开源模型生态数据分析")
    print("研究方向: 文本生成 | 图像分类 | 文本生成图像")
    print(f"启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if HF_TOKEN:
        print("已检测到 HF_TOKEN，将使用认证请求（更高速率限制）")
    print("=" * 70)

    # ---- 步骤 1: 数据爬取 ----
    print("\n" + "=" * 70)
    print("步骤 1/5: 数据爬取")
    print("=" * 70)

    all_data = {}
    for task_name, config in TASK_CONFIG.items():
        df = fetch_models_by_task(task_name, config, TOP_N)
        all_data[task_name] = df
        csv_path = os.path.join(
            OUTPUT_DIR,
            f"raw_{task_name.lower().replace(' ', '_')}.csv"
        )
        # 保存时把 framework_list 转为字符串（列表无法直接写 CSV）
        save_df = df.copy()
        if "framework_list" in save_df.columns:
            save_df["framework_list"] = save_df["framework_list"].apply(
                lambda x: "; ".join(x) if isinstance(x, list) else str(x)
            )
        save_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"  原始数据已保存: {csv_path}")

    # ---- 步骤 2: 数据清洗与分析 ----
    print("\n" + "=" * 70)
    print("步骤 2/5: 数据清洗与相关性分析")
    print("=" * 70)

    corr_results = {}
    fw_results = {}

    for task_name, df in all_data.items():
        if len(df) == 0:
            print(f"\n  跳过 {task_name}（无数据）")
            continue

        df_clean = clean_and_preprocess(df)
        all_data[task_name] = df_clean

        csv_path = os.path.join(
            OUTPUT_DIR,
            f"clean_{task_name.lower().replace(' ', '_')}.csv"
        )
        save_df = df_clean.copy()
        if "framework_list" in save_df.columns:
            save_df["framework_list"] = save_df["framework_list"].apply(
                lambda x: "; ".join(x) if isinstance(x, list) else str(x)
            )
        save_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        corr_results[task_name] = analyze_correlation(
            df_clean, TASK_CONFIG[task_name]["label"]
        )
        fw_results[task_name] = analyze_frameworks(
            df_clean, TASK_CONFIG[task_name]["label"]
        )

    # ---- 步骤 3: ML 建模 ----
    print("\n" + "=" * 70)
    print("步骤 3/5: 机器学习建模")
    print("=" * 70)

    # 选择最感兴趣的方向: 优先 Text Generation（数据最丰富）
    preferred = ["Text Generation", "Text-to-Image", "Image Classification"]
    selected_task = None
    for pt in preferred:
        if pt in all_data and len(all_data[pt]) >= 30:
            selected_task = pt
            break
    if selected_task is None:
        selected_task = next(
            (t for t, df in all_data.items() if len(df) > 0),
            "Text Generation",
        )

    print(f"\n  选定建模方向: {TASK_CONFIG[selected_task]['label']} "
          f"({selected_task})")
    print(f"  样本量: {len(all_data[selected_task])}")

    ml_results = {}
    if selected_task in all_data and len(all_data[selected_task]) >= 20:
        ml_results[selected_task] = build_popularity_model(
            all_data[selected_task],
            TASK_CONFIG[selected_task]["label"],
            target="downloads",
        )
    else:
        print(f"  [WARN] 样本量不足 ({len(all_data.get(selected_task, []))})，"
              f"跳过 ML 建模")

    # ---- 步骤 4: 可视化 ----
    print("\n" + "=" * 70)
    print("步骤 4/5: 生成可视化图表")
    print("=" * 70)

    create_visualizations(all_data, corr_results, fw_results, ml_results)

    # ---- 步骤 5: 综合报告 ----
    print("\n" + "=" * 70)
    print("步骤 5/5: 生成综合报告")
    print("=" * 70)

    generate_report(all_data, corr_results, fw_results, ml_results, selected_task)

    # ---- 完成 ----
    print("\n" + "=" * 70)
    print("分析完成！")
    print(f"所有输出文件位于: {os.path.abspath(OUTPUT_DIR)}/")
    print("生成的文件:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        size_kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024
        print(f"  📄 {f} ({size_kb:.1f} KB)")
    print("=" * 70)


if __name__ == "__main__":
    main()
