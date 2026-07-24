from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.edge.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException
import time
import csv
import json
import os

# 配置Edge选项
edge_options = Options()
edge_options.add_experimental_option("debuggerAddress", "127.0.0.1:9527")

# 指定msedgedriver路径
service = Service(executable_path=os.path.join(os.path.dirname(__file__), "msedgedriver.exe"))

# 初始化浏览器驱动
driver = webdriver.Edge(options=edge_options, service=service)

def _safe_text(parent, selector, default=""):
    """安全获取元素文本，找不到时返回默认值而不抛异常"""
    try:
        return parent.find_element(By.CSS_SELECTOR, selector).text
    except:
        return default

def crawl_51job(max_pages=5):
    """
    爬取51job当前页面的招聘信息
    运行前请先在Edge调试窗口中手动打开51job搜索结果页（选好关键词和城市）
    :param max_pages: 最大爬取页数
    """
    # 等用户确认页面已就绪
    print("请在Edge调试窗口中确认已打开51job搜索结果页（含城市筛选）")
    input("准备好后按回车开始爬取...")
    time.sleep(1)

    # CSV保存路径
    csv_dir = os.path.join(os.path.dirname(__file__), "dataset")
    os.makedirs(csv_dir, exist_ok=True)
    csv_path = os.path.join(csv_dir, "51job_data.csv")
    try:
        slider = driver.find_element(By.CLASS_NAME, "nc_iconfont")
        if slider:
            from selenium.webdriver.common.action_chains import ActionChains
            actions = ActionChains(driver)
            actions.click_and_hold(slider).move_by_offset(258, 0).release().perform()
            time.sleep(1)
    except:
        pass

    # 创建CSV文件
    if not os.path.exists(csv_path):
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['岗位名称', '岗位薪资', '岗位地区', '经验要求',
                             '学历要求', '岗位标签', '公司名字', 'HR活跃程度'])

    # 爬取多页数据
    for page in range(max_pages):
        print(f"正在爬取第{page+1}页...")

        # 获取当前页所有职位元素
        jobs = driver.find_elements(By.CLASS_NAME, "joblist-item")

        # 提取每个职位信息
        for job in jobs:
            try:
                job_name = _safe_text(job, ".jname")
                salary = _safe_text(job, ".sal")
                area = _safe_text(job, ".area .shrink-0")
                tags = "|".join(t.text for t in job.find_elements(By.CSS_SELECTOR, ".joblist-item-tags .tag"))
                company = _safe_text(job, ".cname").split("\n")[0].strip()
                hr_active = _safe_text(job, ".tip")

                # 从sensorsdata JSON中提取学历和经验要求
                exp_req = ""
                degree_req = ""
                try:
                    sensor_el = job.find_element(By.CSS_SELECTOR, "[sensorsdata]")
                    sensor_data = json.loads(sensor_el.get_attribute("sensorsdata"))
                    exp_req = sensor_data.get("jobYear", "")
                    degree_req = sensor_data.get("jobDegree", "")
                except:
                    pass

                # 写入CSV
                with open(csv_path, 'a', newline='', encoding='utf-8-sig') as f:
                    writer = csv.writer(f)
                    writer.writerow([job_name, salary, area, exp_req, degree_req,
                                     tags, company, hr_active])
            except Exception as e:
                print(f"提取数据出错: {e}")
                continue

        # 翻页：滚动到底部，等待翻页按钮可点击
        try:
            # 滚动到页面底部，确保翻页区域加载
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(1)

            # 等 loading 遮罩消失
            try:
                WebDriverWait(driver, 10).until(
                    EC.invisibility_of_element_located((By.CSS_SELECTOR, ".van-toast--loading"))
                )
            except:
                pass

            next_btn = WebDriverWait(driver, 5).until(
                EC.element_to_be_clickable((By.CLASS_NAME, "btn-next"))
            )
            # 用JS点击，绕过可能遮挡的元素
            driver.execute_script("arguments[0].click();", next_btn)
            time.sleep(3)
        except TimeoutException:
            print("已到达最后一页或翻页失败")
            break

if __name__ == "__main__":
    print("=" * 50)
    print("请在Edge调试窗口中手动操作：")
    print("1. 打开 https://we.51job.com")
    print("2. 搜索职位关键词")
    print("3. 选择目标城市")
    print("4. 确认搜索结果已加载")
    print("=" * 50)

    pages = input("请输入总共要爬取的页数（回车默认50页）：")
    total_pages = int(pages) if pages.strip() else 50

    cities_input = input("请输入要爬取的城市个数（直接回车=1个）：")
    city_count = int(cities_input) if cities_input.strip() else 1

    pages_per_city = total_pages // city_count

    for i in range(city_count):
        if i > 0:
            print(f"\n>>> 请在Edge窗口中手动切换到第{i+1}个城市，准备好后回车...")
            input()
        print(f"【城市 {i+1}/{city_count}】爬取 {pages_per_city} 页")
        crawl_51job(max_pages=pages_per_city)

    print("数据采集完成！")
    driver.quit()