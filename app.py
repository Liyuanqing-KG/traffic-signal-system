from __future__ import annotations
import os
import random
import sys
import threading
import time
import traceback
from collections import defaultdict, deque
from datetime import datetime
import requests
from flask import Flask, Response, jsonify, redirect, render_template_string, request, url_for

# ===================== 可视化库（带错误处理） =====================
try:
    import matplotlib
    matplotlib.use("Agg")  
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    MATPLOTLIB_AVAILABLE = False

if MATPLOTLIB_AVAILABLE:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "Noto Sans CJK SC"]
    plt.rcParams["axes.unicode_minus"] = False

# ===================== 高德配置（支持环境变量覆盖） =====================
WEBSERVICE_KEY = os.getenv("AMAP_WEBSERVICE_KEY", "6cb153b8c564c00f36e3de08b28289df")
JSAPI_KEY = os.getenv("AMAP_JSAPI_KEY", "a8257bbda3e152a1fd0e69a4f0453f36")
SECURITY_CODE = os.getenv("AMAP_SECURITY_CODE", "9b770358eabc5f9d40547bfdefb59621")

# ===================== 路口学习档案 =====================
class IntersectionProfile:
    """每个路口的独立学习档案"""
    def __init__(self, intersection_id: str, lon: float, lat: float, road1: str, road2: str):
        self.id = intersection_id
        self.lon = lon
        self.lat = lat
        self.road1 = road1
        self.road2 = road2
        self.history = {
            "hourly": defaultdict(list),
            "daily": defaultdict(list),
            "monthly": defaultdict(list),
        }
        self.learned_patterns = {
            "hourly_pattern": {},
            "weekly_pattern": {},
            "monthly_pattern": {},
            "trend": 0,
        }
        self.realtime_buffer = deque(maxlen=100)
        self.data_points = 0
        self.last_learning_time = time.time()
        self.learning_interval = 3600
        self.learning_complete = False

    def add_data_point(self, congestion: int | float, timestamp: datetime | None = None) -> None:
        if timestamp is None:
            timestamp = datetime.now()
        data_point = {
            "time": timestamp,
            "congestion": congestion,
            "hour": timestamp.hour,
            "weekday": timestamp.weekday(),
            "month": timestamp.month,
        }
        self.realtime_buffer.append(data_point)
        self.history["hourly"][timestamp.hour].append(float(congestion))
        self.history["daily"][timestamp.weekday()].append(float(congestion))
        self.history["monthly"][timestamp.month].append(float(congestion))
        if self.data_points < 100:
            self.data_points += 1
        if self.data_points >= 30 and not self.learning_complete:
            self.learning_complete = True
            self.learn_patterns()
        elif time.time() - self.last_learning_time > self.learning_interval and self.learning_complete:
            self.learn_patterns()
            self.last_learning_time = time.time()

    def learn_patterns(self) -> None:
        if self.data_points < 30:
            return
        for hour in range(24):
            if self.history["hourly"][hour]:
                avg = sum(self.history["hourly"][hour]) / len(self.history["hourly"][hour])
                self.learned_patterns["hourly_pattern"][hour] = avg
        for weekday in range(7):
            if self.history["daily"][weekday]:
                avg = sum(self.history["daily"][weekday]) / len(self.history["daily"][weekday])
                self.learned_patterns["weekly_pattern"][weekday] = avg
        for month in range(1, 13):
            if self.history["monthly"][month]:
                avg = sum(self.history["monthly"][month]) / len(self.history["monthly"][month])
                self.learned_patterns["monthly_pattern"][month] = avg

    def predict_congestion(self, target_time: datetime | None = None) -> float:
        if target_time is None:
            target_time = datetime.now()
        if self.data_points < 30:
            return 2.0
        hour_pred = float(self.learned_patterns["hourly_pattern"].get(target_time.hour, 2))
        weekday_pred = float(self.learned_patterns["weekly_pattern"].get(target_time.weekday(), 2))
        month_pred = float(self.learned_patterns["monthly_pattern"].get(target_time.month, 2))
        predicted = hour_pred * 0.5 + weekday_pred * 0.3 + month_pred * 0.2
        return min(4.0, max(1.0, round(predicted, 1)))

    def get_learned_insights(self) -> dict:
        if self.data_points < 30:
            return {
                "status": "学习中",
                "progress": f"{self.data_points}/30",
                "percent": int(self.data_points / 30 * 100),
            }
        busiest_hour = (
            max(self.learned_patterns["hourly_pattern"].items(), key=lambda x: x[1])
            if self.learned_patterns["hourly_pattern"]
            else (0, 0)
        )
        busiest_weekday = (
            max(self.learned_patterns["weekly_pattern"].items(), key=lambda x: x[1])
            if self.learned_patterns["weekly_pattern"]
            else (0, 0)
        )
        return {
            "status": "已学习完成",
            "progress": "30/30",
            "percent": 100,
            "busiest_hour": f"{busiest_hour[0]}:00",
            "busiest_hour_level": round(float(busiest_hour[1]), 1),
            "busiest_weekday": ["周一", "周二", "周三", "周四", "周五", "周六", "周日"][int(busiest_weekday[0])],
            "busiest_weekday_level": round(float(busiest_weekday[1]), 1),
        }

# ===================== 全局状态 =====================
state: dict = {
    "city": "",
    "road1": "",
    "road2": "",
    "lon": 0.0,
    "lat": 0.0,
    "cong": 2,
    "phases": [],
    "green": {},
    "profile": None,
    "road_directions": {},
    "monitoring": False,
    "last_error": "",
    "last_update": "",
}
state_lock = threading.RLock()
app = Flask(__name__)

# ===================== 健康检查端点（Render 部署需要） =====================
@app.route("/health", methods=["GET"])
def health_check():
    """健康检查端点 - Render 会定期访问此端点检测服务状态"""
    return jsonify({
        "status": "healthy",
        "service": "traffic-signal-system",
        "timestamp": datetime.now().isoformat()
    })

# ===================== 注册全局模板函数 =====================
def format_congestion_level(level: int | float):
    """格式化拥堵等级显示"""
    levels = {1: "🟢 畅通", 2: "🟡 轻度拥堵", 3: "🟠 中度拥堵", 4: "🔴 严重拥堵"}
    try:
        return levels.get(int(float(level)), f"等级{level}")
    except Exception:
        return f"等级{level}"

# 注册为模板全局函数，所有模板都可以直接使用
app.jinja_env.globals.update(format_congestion_level=format_congestion_level)

last_request_time = 0.0

def rate_limited_request(url: str):
    global last_request_time
    elapsed = time.time() - last_request_time
    if elapsed < 0.5:
        time.sleep(0.5 - elapsed)
    last_request_time = time.time()
    try:
        return requests.get(url, timeout=10)
    except requests.exceptions.RequestException as e:
        class DummyResponse:
            def json(self):
                return {"status": "0", "info": f"REQUEST_FAILED: {e}"}
        return DummyResponse()

# ===================== 获取道路实际方向 =====================
def get_road_actual_direction(lon: float, lat: float, road_name: str, city: str):
    try:
        url = (
            "https://restapi.amap.com/v3/place/text"
            f"?keywords={road_name}&city={city}&types=190301&offset=10&key={WEBSERVICE_KEY}"
        )
        res = rate_limited_request(url).json()
        if res.get("status") == "1" and res.get("pois"):
            pois = res["pois"]
            if len(pois) >= 2:
                lons: list[float] = []
                lats: list[float] = []
                for poi in pois[:5]:
                    if "location" in poi:
                        loc = poi["location"].split(",")
                        lons.append(float(loc[0]))
                        lats.append(float(loc[1]))
                if len(lons) >= 2:
                    lon_range = max(lons) - min(lons)
                    lat_range = max(lats) - min(lats)
                    if abs(lon_range) > abs(lat_range):
                        return "东西向"
                    return "南北向"
            first_poi = pois[0]
            name = first_poi.get("name", "")
            if "南北" in name or "大道" in name:
                return "南北向"
            if "东西" in name:
                return "东西向"
    except Exception:
        pass
    return None

def get_intersection_directions(lon: float, lat: float, road1: str, road2: str, city: str):
    dir1 = get_road_actual_direction(lon, lat, road1, city) or "南北向"
    dir2 = get_road_actual_direction(lon, lat, road2, city) or ("东西向" if dir1 == "南北向" else "南北向")
    if dir1 == dir2:
        dir2 = "东西向" if dir1 == "南北向" else "南北向"
    return {road1: dir1, road2: dir2}

# ===================== 核心函数 =====================
def geocode(city: str, road1: str, road2: str):
    addr = f"{city}{road1}与{road2}交叉口"
    url = f"https://restapi.amap.com/v3/geocode/geo?address={addr}&city={city}&key={WEBSERVICE_KEY}"
    try:
        res = rate_limited_request(url).json()
        if res.get("status") == "1" and res.get("geocodes"):
            location = res["geocodes"][0]["location"]
            lon_s, lat_s = location.split(",")
            return float(lon_s), float(lat_s)
    except Exception:
        pass
    return None, None

def get_realtime_congestion(lon: float, lat: float, profile: IntersectionProfile | None):
    try:
        url = (
            "https://restapi.amap.com/v3/traffic/status/rectangle"
            f"?rectangle={lon-0.01},{lat-0.01};{lon+0.01},{lat+0.01}&key={WEBSERVICE_KEY}"
        )
        res = rate_limited_request(url).json()
        if res.get("status") == "1" and res.get("trafficinfo"):
            traffic = res["trafficinfo"]
            if traffic.get("evaluation"):
                congestion = traffic["evaluation"].get("expedite", 2)
                try:
                    congestion = float(congestion)
                except Exception:
                    congestion = 2.0
                if congestion <= 1.5:
                    cong_level = 1
                elif congestion <= 2.5:
                    cong_level = 2
                elif congestion <= 3.5:
                    cong_level = 3
                else:
                    cong_level = 4
                if profile:
                    profile.add_data_point(cong_level)
                return cong_level
    except Exception:
        pass
    # 回退策略（学习预测/时间模拟）
    if profile and profile.data_points >= 30:
        congestion = int(round(profile.predict_congestion()))
    else:
        hour = datetime.now().hour
        if 7 <= hour <= 9 or 17 <= hour <= 19:
            congestion = random.choice([2, 3, 3, 4])
        elif 11 <= hour <= 13:
            congestion = random.choice([2, 2, 3, 3])
        else:
            congestion = random.choice([1, 1, 2, 2])
    if profile:
        profile.add_data_point(congestion)
    return congestion

def get_traffic_phases_by_direction(road_dirs: dict):
    phases = []
    for road, direction in road_dirs.items():
        if direction == "南北向":
            phases.extend(
                [
                    (f"{road}北向南直行", 2),
                    (f"{road}北向南左转", 2),
                    (f"{road}北向南右转", 2),
                    (f"{road}南向北直行", 2),
                    (f"{road}南向北左转", 2),
                    (f"{road}南向北右转", 2),
                ]
            )
        elif direction == "东西向":
            phases.extend(
                [
                    (f"{road}东向西直行", 2),
                    (f"{road}东向西左转", 2),
                    (f"{road}东向西右转", 2),
                    (f"{road}西向东直行", 2),
                    (f"{road}西向东左转", 2),
                    (f"{road}西向东右转", 2),
                ]
            )
        else:
            phases.extend(
                [
                    (f"{road}{direction}直行", 2),
                    (f"{road}{direction}左转", 2),
                    (f"{road}{direction}右转", 2),
                    (f"{road}反向直行", 2),
                    (f"{road}反向左转", 2),
                    (f"{road}反向右转", 2),
                ]
            )
    return phases

def gen_phase_congestions(base_cong: int):
    s = min(4, max(1, base_cong + random.uniform(-0.5, 0.5)))
    l = min(4, max(1, s + random.uniform(0, 0.5)))
    r = min(4, max(1, base_cong + random.uniform(-0.5, 0)))
    return round(s, 1), round(l, 1), round(r, 1)

def calc_green(cong: int | float):
    mapping = {1: 30, 2: 40, 3: 50, 4: 60}
    try:
        return mapping.get(int(float(cong)), 40)
    except Exception:
        return 40

def predict_future(cong: int | float):
    predictions = [float(cong)]
    for i in range(5):
        hour = (datetime.now().hour + i) % 24
        if 7 <= hour <= 9 or 17 <= hour <= 19:
            change = random.uniform(0, 0.5)
        elif 11 <= hour <= 13:
            change = random.uniform(0, 0.3)
        else:
            change = random.uniform(-0.3, 0.1)
        new_val = predictions[-1] + change
        new_val = min(4.0, max(1.0, new_val))
        predictions.append(round(new_val, 1))
    return predictions

def recompute_phases_and_green(base_cong: int, road_directions: dict):
    phases = get_traffic_phases_by_direction(road_directions)
    updated_phases = []
    for name, _ in phases:
        s, l, r = gen_phase_congestions(base_cong)
        if "直行" in name:
            updated_phases.append((name, s))
        elif "左转" in name:
            updated_phases.append((name, l))
        else:
            updated_phases.append((name, r))
    green_times = {name: calc_green(cong) for name, cong in updated_phases}
    return updated_phases, green_times

# ===================== 配置检查（防止 500） =====================
def ensure_configured(need_phases: bool = False) -> bool:
    with state_lock:
        ok = (
            bool(state.get("city"))
            and bool(state.get("road1"))
            and bool(state.get("road2"))
            and bool(state.get("lon"))
            and bool(state.get("lat"))
        )
        if need_phases:
            ok = ok and bool(state.get("phases")) and bool(state.get("green"))
    return bool(ok)

def require_configured(need_phases: bool = False) -> bool:
    if not ensure_configured(need_phases=need_phases):
        with state_lock:
            state["last_error"] = "请先在首页配置路口（城市/道路1/道路2），保存后再进入该功能。"
        return False
    return True

# ===================== 后台监控线程 =====================
monitor_thread: threading.Thread | None = None

def monitor_loop():
    while True:
        with state_lock:
            if not state.get("monitoring"):
                break
            lon = float(state.get("lon", 0.0))
            lat = float(state.get("lat", 0.0))
            profile: IntersectionProfile | None = state.get("profile")
            road_directions = dict(state.get("road_directions") or {})
        try:
            if lon and lat and road_directions:
                new_cong = get_realtime_congestion(lon, lat, profile)
                new_phases, new_green = recompute_phases_and_green(new_cong, road_directions)
                with state_lock:
                    state["cong"] = new_cong
                    state["phases"] = new_phases
                    state["green"] = new_green
                    state["profile"] = profile
                    state["last_update"] = datetime.now().strftime("%H:%M:%S")
                    state["last_error"] = ""
        except Exception as e:
            with state_lock:
                state["last_error"] = f"{e}"
        time.sleep(2)

# ===================== Web 页面 =====================
BASE_CSS = """
body{background:#0b0f14;color:#e6edf3;padding:18px;font-family:Arial,Helvetica,sans-serif}
a{color:#7ee787;text-decoration:none}
.wrap{max-width:1100px;margin:0 auto}
.card{background:#111823;border:1px solid #1f2a37;border-radius:12px;padding:14px;margin:10px 0}
.row{display:flex;gap:12px;flex-wrap:wrap}
.col{flex:1;min-width:280px}
.title{font-size:18px;margin:0 0 10px 0}
.muted{color:#9fb1c1;font-size:12px}
input,select,button{background:#0b1220;color:#e6edf3;border:1px solid #223044;border-radius:10px;padding:10px 12px}
button{cursor:pointer}
button.primary{background:#1f6feb;border-color:#1f6feb}
button.danger{background:#da3633;border-color:#da3633}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
@media (max-width: 800px){.grid{grid-template-columns:1fr}}
.item{background:#0b1220;border:1px solid #223044;border-radius:10px;padding:10px 12px;border-left:4px solid #2ea043}
.item-name{font-size:12px;color:#9fb1c1}
.item-time{font-size:18px;font-weight:bold;color:#7ee787}
.cong-1{border-left-color:#2ea043}
.cong-2{border-left-color:#d29922}
.cong-3{border-left-color:#f0883e}
.cong-4{border-left-color:#da3633}
.badge{display:inline-block;background:#223044;border:1px solid #2b3b54;color:#c9d1d9;padding:2px 8px;border-radius:999px;font-size:11px;margin-left:8px}
.progress{height:6px;background:#223044;border-radius:999px;overflow:hidden;margin-top:8px}
.progress > div{height:100%;background:#2ea043;width:0%;transition:width .3s}
"""

HOME_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>智能交通信号控制系统 - 网页菜单版</title>
  <style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="title">🧠 智能交通信号控制系统（学习型）</div>
    <div class="muted">先配置路口，然后用按钮进入各功能页。地图功能使用高德 JSAPI。</div>
  </div>
  <div class="row">
    <div class="col">
      <div class="card">
        <div class="title">📋 路口配置</div>
        <form method="post" action="{{ url_for('configure') }}">
          <div class="row">
            <div class="col">
              <div class="muted">城市名称</div>
              <input name="city" value="{{ city or '铜陵市' }}" placeholder="例如：铜陵市" style="width:100%" />
            </div>
            <div class="col">
              <div class="muted">道路1名称</div>
              <input name="road1" value="{{ road1 }}" placeholder="例如：北京中路" style="width:100%" required />
            </div>
            <div class="col">
              <div class="muted">道路2名称</div>
              <input name="road2" value="{{ road2 }}" placeholder="例如：长江西路" style="width:100%" required />
            </div>
          </div>
          <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap">
            <button class="primary" type="submit">✅ 保存并初始化</button>
            <a href="{{ url_for('dashboard') }}"><button type="button">进入功能面板</button></a>
          </div>
        </form>
        {% if msg %}
          <div style="margin-top:10px" class="muted">{{ msg }}</div>
        {% endif %}
      </div>
    </div>
    <div class="col">
      <div class="card">
        <div class="title">📌 当前状态</div>
        <div>📍 {{ city or '-' }} {{ road1 or '-' }} ↔ {{ road2 or '-' }}</div>
        <div class="muted">坐标：{{ lon }}, {{ lat }}</div>
        <div class="muted">方向：{{ dir1 }} / {{ dir2 }}</div>
        <div style="margin-top:10px">
          <span class="badge">拥堵：{{ cong_text }}</span>
          {% if monitoring %}
            <span class="badge">监控中</span>
          {% else %}
            <span class="badge">未监控</span>
          {% endif %}
          {% if last_update %}
            <span class="badge">更新：{{ last_update }}</span>
          {% endif %}
        </div>
        {% if last_error %}
          <div style="margin-top:10px;color:#ffb4a9">⚠️ {{ last_error }}</div>
        {% endif %}
        <div style="margin-top:14px">
          <div class="muted">学习状态：{{ learn_status }}（{{ learn_progress }}）</div>
          <div class="progress"><div style="width:{{ learn_percent }}%"></div></div>
        </div>
      </div>
    </div>
  </div>
  <div class="card">
    <div class="title">🔧 必要说明</div>
    <div class="muted">
      - 如高德 Key 不可用，可设置自己的环境变量：AMAP_WEBSERVICE_KEY / AMAP_JSAPI_KEY / AMAP_SECURITY_CODE<br>
      - 监控线程每 2 秒刷新拥堵、相位和绿灯时间
    </div>
  </div>
</div>
</body>
</html>
"""

DASHBOARD_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>功能面板 - 智能交通信号控制系统</title>
  <style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="title">🎮 功能面板</div>
    <div>📍 {{ city or '-' }} {{ road1 or '-' }} ↔ {{ road2 or '-' }}
      <span class="badge">拥堵：{{ cong_text }}</span>
      <span class="badge">学习：{{ learn_status }}</span>
    </div>
    <div class="muted">坐标：{{ lon }}, {{ lat }} | 方向：{{ dir1 }} / {{ dir2 }}</div>
    <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap">
      <a href="{{ url_for('greens') }}"><button type="button">1️⃣ 所有方向绿灯时间</button></a>
      <a href="{{ url_for('single') }}"><button type="button">2️⃣ 单个方向查询</button></a>
      <a href="{{ url_for('predict') }}"><button type="button">3️⃣ 预测未来30分钟</button></a>
      <a href="{{ url_for('map_view') }}"><button type="button">4️⃣ 地图监控</button></a>
      <a href="{{ url_for('charts') }}"><button type="button">6️⃣ 可视化图表</button></a>
      <a href="{{ url_for('home') }}"><button type="button">↩️ 返回配置</button></a>
    </div>
  </div>
  <div class="card">
    <div class="title">🛰️ 监控控制</div>
    <div class="muted">开始监控后，系统会每 2 秒刷新路况并自动更新页面数据。</div>
    <div style="margin-top:10px;display:flex;gap:10px;flex-wrap:wrap">
      {% if monitoring %}
        <form method="post" action="{{ url_for('stop_monitor') }}">
          <button class="danger" type="submit">⏹️ 停止监控</button>
        </form>
      {% else %}
        <form method="post" action="{{ url_for('start_monitor') }}">
          <button class="primary" type="submit">▶️ 开始监控（进行学习）</button>
        </form>
      {% endif %}
    </div>
    {% if last_update %}
      <div style="margin-top:10px" class="muted">最近更新：{{ last_update }}</div>
    {% endif %}
    {% if last_error %}
      <div style="margin-top:10px;color:#ffb4a9">⚠️ {{ last_error }}</div>
    {% endif %}
  </div>
  <div class="card">
    <div class="title">📡 实时绿灯（自动刷新）</div>
    <div class="grid" id="grid"></div>
    <div class="muted" style="margin-top:10px">提示：此卡片每 2 秒拉取一次 /api/status。</div>
  </div>
</div>
<script>
function congClass(seconds){
  if(seconds<=35) return 'cong-1';
  if(seconds<=45) return 'cong-2';
  if(seconds<=55) return 'cong-3';
  return 'cong-4';
}
async function tick(){
  try{
    const r = await fetch('{{ url_for("api_status") }}');
    const d = await r.json();
    const grid = document.getElementById('grid');
    let html = '';
    const g = d.green || {};
    const keys = Object.keys(g);
    if(keys.length===0){
      html = '<div class="item"><div class="item-name">等待数据...</div><div class="item-time">-</div></div>';
    }else{
      for(const k of keys){
        const sec = g[k];
        html += `<div class="item ${congClass(sec)}"><div class="item-name">🚥 ${k}</div><div class="item-time">⏱️ ${sec} 秒</div></div>`;
      }
    }
    grid.innerHTML = html;
  }catch(e){}
  setTimeout(tick, 2000);
}
tick();
</script>
</body>
</html>
"""

GREENS_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>所有方向绿灯时间</title>
  <style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="title">🚥 所有方向绿灯时间</div>
    <div class="muted">每个相位用拥堵等级映射绿灯秒数。</div>
    <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap">
      <a href="{{ url_for('dashboard') }}"><button type="button">↩️ 返回面板</button></a>
      <a href="{{ url_for('map_view') }}"><button type="button">去地图监控</button></a>
    </div>
  </div>
  <div class="card">
    <div class="grid">
      {% for name, cong in phases %}
        {% set sec = green.get(name, 40) %}
        {% if sec <= 35 %}{% set cls = "cong-1" %}
        {% elif sec <= 45 %}{% set cls = "cong-2" %}
        {% elif sec <= 55 %}{% set cls = "cong-3" %}
        {% else %}{% set cls = "cong-4" %}{% endif %}
        <div class="item {{ cls }}">
          <div class="item-name">🚥 {{ name }}</div>
          <div class="item-time">⏱️ {{ sec }} 秒</div>
          <div class="muted" style="margin-top:5px">拥堵: {{ format_congestion_level(cong) }}</div>
        </div>
      {% endfor %}
    </div>
  </div>
</div>
</body>
</html>
"""

SINGLE_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>单个方向查询</title>
  <style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="title">🔎 查询单个方向绿灯时间</div>
    <div class="muted">选择一个方向，显示拥堵等级、绿灯时间和学习建议（若学习完成）。</div>
    <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap">
      <a href="{{ url_for('dashboard') }}"><button type="button">↩️ 返回面板</button></a>
    </div>
  </div>
  <div class="card">
    <form method="get" action="{{ url_for('single') }}">
      <div class="row">
        <div class="col">
          <div class="muted">方向</div>
          <select name="name" style="width:100%">
            {% for n, _ in phases %}
              <option value="{{ n }}" {% if selected == n %}selected{% endif %}>{{ n }}</option>
            {% endfor %}
          </select>
        </div>
        <div class="col" style="display:flex;align-items:flex-end">
          <button class="primary" type="submit" style="width:100%">查询</button>
        </div>
      </div>
    </form>
  </div>
  {% if result %}
  <div class="card">
    <div class="title">✅ 查询结果</div>
    <div>🚥 {{ result.name }}</div>
    <div class="muted">拥堵等级：{{ result.cong_text }}</div>
    <div class="muted">绿灯时间：{{ result.green }} 秒</div>
    {% if result.suggestion %}
      <div style="margin-top:10px" class="muted">💡 学习建议：{{ result.suggestion }}</div>
    {% endif %}
  </div>
  {% endif %}
</div>
</body>
</html>
"""

PREDICT_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>未来30分钟预测</title>
  <style>{{ css }}</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="title">📈 未来30分钟拥堵预测（每5分钟）</div>
    <div class="muted">整体 + 两条路全部方向相位预测（页面内展示 5/10/15min 三个点，完整逻辑仍是 30min）。</div>
    <div style="margin-top:12px;display:flex;gap:10px;flex-wrap:wrap">
      <a href="{{ url_for('dashboard') }}"><button type="button">↩️ 返回面板</button></a>
    </div>
  </div>
  <div class="card">
    <div class="title">【整体路口】当前 {{ cong_now }}</div>
    <div class="muted">预测：{% for t, v in overall %}<span class="badge">{{ t }}: {{ v }}</span>{% endfor %}</div>
  </div>
  <div class="card">
    <div class="title">【两条路全部方向】</div>
    <div class="grid">
      {% for row in phases %}
        <div class="item">
          <div class="item-name">🚥 {{ row.name }}</div>
          <div class="muted" style="margin-top:6px">
            {% for t, v in row.pred %}
              <span class="badge">{{ t }}: {{ v }}</span>
            {% endfor %}
          </div>
        </div>
      {% endfor %}
    </div>
  </div>
</div>
</body>
</html>
"""

MAP_HTML = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>地图监控</title>
  <style>{{ css }}</style>
  <style>
    #map{width:100%;height:55vh;border-radius:12px;border:1px solid #1f2a37;margin-top:10px}
  </style>
  <script type="text/javascript">
    window._AMapSecurityConfig = { securityJsCode: "{{ security_code }}" };
  </script>
  <script src="https://webapi.amap.com/maps?v=2.0&key={{ jsapi_key }}"></script>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="title">🗺️ 地图监控</div>
    <div>📍 {{ city or '-' }} {{ road1 or '-' }} ↔ {{ road2 or '-' }}</div>
    <div class="muted">坐标：{{ lon }}, {{ lat }} | 方向：{{ dir1 }} / {{ dir2 }}</div>
    <div style="margin