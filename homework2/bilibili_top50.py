# -*- coding: utf-8 -*-
# B站全站排行榜 — 前50视频 + 热门评论
# 数据来源：bilibili

import requests
import json
import os
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed

COOKIE = """
buvid3=D939C886-BF16-0D9C-7FCF-DB935DBFBF3B72047infoc; b_nut=1772338469; _uuid=62221413-BB2B-76BE-373A-21010496614110353005infoc; buvid_fp=adf1d6b2ccfff930f8e42639c6f27d65; rpdid=|(Jlklk|)u)|0J'u~~kJRukk|; theme-avatar-tip-show=SHOWED; DedeUserID=1395224783; DedeUserID__ckMd5=cef9220b3a293fd8; theme-tip-show=SHOWED; hit-dyn-v2=1; LIVE_BUVID=AUTO4817724614583057; CURRENT_QUALITY=80; buvid4=02022523-ABBE-632D-BC4F-0902C1A3A2FG67184-026062918-d7Ym6uFjM2hwtMWgAvKYuQ%3D%3D; bili_ticket=eyJhbGciOiJIUzI1NiIsImtpZCI6InMwMyIsInR5cCI6IkpXVCJ9.eyJleHAiOjE3ODM0MjUzNTIsImlhdCI6MTc4MzE2NjA5MiwicGx0IjotMX0.oVUNuQjQwy5OXk6kQmdwPJiJhUQc-UWTg5WDdqISdYE; bili_ticket_expires=1783425292; SESSDATA=96885159%2C1798806374%2C78c3e%2A72CjB9Y34Dlre6eOcopd-663a1VqH0qPwRg653-wCg9TQ_WI0-L8OPd_O95mkBC70xDIYSVkFtTEtlbkx4czNqaG5NVGR0QUVqWWxUdkZ3TU5OdlN0SXRKeFZBN1ZSc090TGRKeE9jdEZyLW1iQ3ZMclphM0p3dG5GLWozY1JpdUlwQ1l2NnB1NkN3IIEC; bili_jct=9dcb1afeee1332dac1625ff265fdd678; PVID=3; bmg_af_switch=1; bmg_src_def_domain=i2.hdslb.com; bmg_af_sc={"none":{"on":1,"def":"i2.hdslb.com"},"sgp":{"on":1,"def":"i2-sgp.hdslb.com"}}; sid=81fmezqr; CURRENT_FNVAL=4048; bp_t_offset_1395224783=1221948522476077056; home_feed_column=4; browser_resolution=1144-935; b_lsid=B2A49667_19F37B2F011
"""

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://www.bilibili.com/",
    "Cookie": COOKIE.strip().replace("\n", " "),
}

# 三个 API 调用

def fetch_ranking(count=50):
    
    url = "https://api.bilibili.com/x/web-interface/ranking/v2"
    response = requests.get(url, params={"rid": 0, "type": "all"},
                            headers=HEADERS, timeout=15)
    all_videos = response.json()["data"]["list"]
    return all_videos[:count]


def fetch_video_stat(bvid):
    
    url = "https://api.bilibili.com/x/web-interface/view"
    response = requests.get(url, params={"bvid": bvid},
                            headers=HEADERS, timeout=10)
    stat = response.json()["data"]["stat"]
    return {
        "点赞": stat.get("like"),
        "投币": stat.get("coin"),
        "分享": stat.get("share"),
        "收藏": stat.get("favorite"),
    }


def fetch_hot_comments(aid, count=10):
        
    url = "https://api.bilibili.com/x/v2/reply/main"
    result = []
    page = 1
    while len(result) < count:
        response = requests.get(url,params={"oid": aid, "type": 1, "mode": 3, "ps": 10, "pn": page},headers=HEADERS, timeout=10)
        replies = response.json()["data"].get("replies", [])
        if not replies:          # 没有更多了
            break
        for comment in replies:
            if len(result) >= count:
                break
            result.append({
                "用户": comment["member"]["uname"],
                "内容": comment["content"]["message"],
                "点赞": comment["like"],
            })
        page += 1
    return result


# ═══════════════════════════════════════════════════════
# 组装 — 把三个 API 的返回拼成一条完整记录
# ═══════════════════════════════════════════════════════

def build_record(rank, video):
    """传入排名序号 + 排行榜原始数据，补全详情和评论"""
    bvid = video["bvid"]
    aid = video["aid"]

    record = {
        "排名": rank,
        "标题": video["title"],
        "BV号": bvid,
        "UP主": video["owner"]["name"],
        "播放": video["stat"]["view"],
        "弹幕": video["stat"]["danmaku"],
        "回复": video["stat"]["reply"],
        "分区": video["tname"],                      # 排行榜接口自带分区中文名
        **fetch_video_stat(bvid),                    # 补点赞/投币/分享/收藏
        "热门评论": fetch_hot_comments(aid, 10),     # 补评论
    }
    return record


# ═══════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════

def main():
    print("获取排行榜...")
    video_list = fetch_ranking(50)
    print(f"获取到 {len(video_list)} 个视频")

    print("补全详情和评论...")
    records = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        # 每个视频提交一个任务，key 是 future，value 是排名序号
        task_map = {}
        for index, video in enumerate(video_list):
            rank = index + 1
            future = pool.submit(build_record, rank, video)
            task_map[future] = rank

        for future in as_completed(task_map):
            records.append(future.result())

    records.sort(key=lambda record: record["排名"])

    # 保存到 dataset/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "dataset")
    os.makedirs(output_dir, exist_ok=True)

    # CSV — 表格式
    csv_path = os.path.join(output_dir, f"Original_dataset.csv")
    col_names = ["排名", "标题", "BV号", "UP主", "播放", "弹幕", "回复",
                 "点赞", "投币", "分享", "收藏", "分区"]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=col_names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"完成 → {csv_path}")

    # JSON — 含热门评论
    json_path = os.path.join(output_dir, f"Original_dataset.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"完成 → {json_path}")


if __name__ == "__main__":
    main()
