#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
王者荣耀斗地主 AI 控制台 Pro (hok_ddz_gui.pyw)
================================================
纯标准库 tkinter 现代深色控制面板（零第三方依赖、高分屏锐利显示）：
  - 顶部状态栏 + 5 项实时健康遥测卡（YOLO11n / WP+ResNet 20:80 / 当前阈值 / 数据集计数 / 本次运行统计）
  - 三分页极简布局：
      1. 挂机与策略（日常挂机一屏搞定，取消采集训练集自动启用 --hard-only 仅抓疑难集）
      2. 视觉训练与离线评测（一键复测疑难集、一键训练微调、一键跑 1000 局模型/叫牌离线评测）
      3. 路径与环境设置（平时折叠不占主屏，自动识别 core/ tools/ adb/ 分层目录）
  - 底部带过滤栏的彩色实时终端（支持 全部 / 仅决策 / 仅告警 过滤、自动滚屏、一键复制）
"""

from __future__ import annotations

import csv
import ctypes
import json
import os
import hmac
import http.server
import secrets
import queue
import socket
import subprocess
import urllib.parse
import urllib.request
import zipfile
import sys
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

# 开启 Windows High-DPI 锐利渲染
if os.name == "nt":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass

APP_VERSION = "v65.32"
BASE_DIR = Path(__file__).resolve().parent
CORE_DIR = BASE_DIR / "core"
TOOLS_DIR = BASE_DIR / "tools"
CONFIG_FILE = (CORE_DIR / "gui_config.json") if CORE_DIR.is_dir() else (BASE_DIR / "gui_config.json")
if CORE_DIR.is_dir() and (BASE_DIR / "gui_config.json").is_file():
    try:
        if not (CORE_DIR / "gui_config.json").is_file():
            (BASE_DIR / "gui_config.json").replace(CORE_DIR / "gui_config.json")
        else:
            (BASE_DIR / "gui_config.json").unlink(missing_ok=True)
    except Exception:
        pass
CORE_SCRIPT = (CORE_DIR / "hok_ddz_auto.py") if (CORE_DIR / "hok_ddz_auto.py").is_file() else (BASE_DIR / "hok_ddz_auto.py")
YOLO_TRAIN_SCRIPT = (CORE_DIR / "train_yolo_ddz.py") if (CORE_DIR / "train_yolo_ddz.py").is_file() else (BASE_DIR / "train_yolo_ddz.py")
LOGS_DIR = BASE_DIR / "logs"
STATS_FILE = LOGS_DIR / "match_stats.csv"

DEFAULT_ADB_CANDIDATES = [
    str(BASE_DIR / "adb" / "adb.exe"),
    str(BASE_DIR / "adb.exe"),
    "adb",
]

# 现代深色石板色板 (Slate Dark Pro)
C_BG = "#0F172A"         # 主背景
C_CARD = "#1E293B"       # 卡片背景
C_CARD2 = "#162032"      # 次级面板
C_BORDER = "#334155"     # 细边框
C_TEXT = "#F1F5F9"       # 主文字
C_MUTED = "#94A3B8"      # 次文字
C_INPUT = "#0B1220"      # 输入框/终端底色
C_SKY = "#38BDF8"        # 强调蓝
C_GREEN = "#22C55E"      # 成功绿
C_GREEN_H = "#16A34A"
C_RED = "#EF4444"        # 停止/报错红
C_RED_H = "#DC2626"
C_AMBER = "#F59E0B"      # 警告黄
C_BTN = "#334155"        # 次按钮
C_BTN_H = "#475569"

FONT_UI = ("Microsoft YaHei UI", 9)
FONT_UI_B = ("Microsoft YaHei UI", 9, "bold")
FONT_TITLE = ("Microsoft YaHei UI", 13, "bold")
FONT_METRIC = ("Microsoft YaHei UI", 9, "bold")
FONT_MONO = ("Consolas", 10)


def _find_default_adb() -> str:
    for cand in DEFAULT_ADB_CANDIDATES:
        if cand == "adb" or Path(cand).is_file():
            return cand
    return "adb"


def _find_tool(name: str) -> Path:
    for p in (TOOLS_DIR / name, BASE_DIR / name):
        if p.is_file():
            return p
    return TOOLS_DIR / name


def _count_yolo_images(dataset_dir: str) -> tuple[int, int, int]:
    """返回 (train图数, val图数, hard_cases图数)。"""
    p = Path(dataset_dir)
    if not p.is_dir():
        return 0, 0, 0
    exts = {".jpg", ".jpeg", ".png"}

    def _cnt(d: Path) -> int:
        return sum(1 for f in d.iterdir() if f.is_file() and f.suffix.lower() in exts) if d.is_dir() else 0

    return _cnt(p / "images" / "train"), _cnt(p / "images" / "val"), _cnt(p / "hard_cases")


def _probe_models_status(models_dir: str) -> tuple[bool, bool, bool, bool]:
    """返回 (has_yolo, has_wp3, has_res3, has_bid)。"""
    m = Path(models_dir)
    has_yolo = any((m / sub).is_file() for sub in ("yolo/ddz_yolo.pt", "ddz_yolo.pt"))
    roles = ("landlord", "landlord_up", "landlord_down")
    has_wp3 = all(
        any((m / sub).is_file() for sub in (f"wp/{r}.ckpt", f"{r}.ckpt"))
        for r in roles
    )
    has_res3 = all(
        any((m / sub).is_file() for sub in (f"resnet/{r}.ckpt", f"resnet_{r}.ckpt"))
        for r in roles
    )
    has_bid = any((m / sub).is_file() for sub in ("bid/bid_sl.onnx", "bid_sl.onnx"))
    return has_yolo, has_wp3, has_res3, has_bid


_STATS_CACHE_LOCK = threading.Lock()
_STATS_CACHE_KEY: tuple[int, int] | None = None
_STATS_CACHE_VAL: dict[str, int] | None = None


def _read_match_stats() -> dict[str, int]:
    st = {
        "tot": 0, "win": 0,
        "ll_t": 0, "ll_w": 0,
        "fm_t": 0, "fm_w": 0,
        "wp_t": 0, "wp_w": 0,
        "adp_t": 0, "adp_w": 0,
        "cur_streak": 0, "max_streak": 0,
        "bomb_t": 0, "bomb_w": 0,
        "eg_t": 0, "eg_w": 0,
    }
    global _STATS_CACHE_KEY, _STATS_CACHE_VAL
    if not STATS_FILE.is_file():
        with _STATS_CACHE_LOCK:
            _STATS_CACHE_KEY = None
            _STATS_CACHE_VAL = None
        return st
    try:
        fst = STATS_FILE.stat()
        key = (fst.st_mtime_ns, fst.st_size)
        with _STATS_CACHE_LOCK:
            if _STATS_CACHE_KEY == key and _STATS_CACHE_VAL is not None:
                return dict(_STATS_CACHE_VAL)
        with STATS_FILE.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                res = row.get("result", "")
                if res not in ("win", "lose"):
                    continue
                is_w = (res == "win")
                st["tot"] += 1
                if is_w:
                    st["win"] += 1
                    st["cur_streak"] += 1
                    if st["cur_streak"] > st["max_streak"]:
                        st["max_streak"] = st["cur_streak"]
                else:
                    st["cur_streak"] = 0
                rk = row.get("role", "")
                if rk == "landlord":
                    st["ll_t"] += 1
                    if is_w:
                        st["ll_w"] += 1
                elif rk == "farmer":
                    st["fm_t"] += 1
                    if is_w:
                        st["fm_w"] += 1
                md = row.get("mode", "")
                if md == "WP":
                    st["wp_t"] += 1
                    if is_w:
                        st["wp_w"] += 1
                elif md == "ADP":
                    st["adp_t"] += 1
                    if is_w:
                        st["adp_w"] += 1
                try:
                    if int(row.get("bombs") or 0) > 0:
                        st["bomb_t"] += 1
                        if is_w:
                            st["bomb_w"] += 1
                except ValueError:
                    pass
                if str(row.get("endgame") or "").strip() == "1":
                    st["eg_t"] += 1
                    if is_w:
                        st["eg_w"] += 1
        with _STATS_CACHE_LOCK:
            _STATS_CACHE_KEY = key
            _STATS_CACHE_VAL = dict(st)
    except Exception:
        pass
    return st


def _get_local_ips() -> list[str]:
    """获取本机局域网 IP 及 Tailscale (100.x) 异地组网 IP。"""
    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            ips.append(ip)
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    # 优先把 192.168 / 100. (Tailscale) 排在前面
    ips.sort(key=lambda x: (0 if x.startswith("192.168.") else (1 if x.startswith("100.") else 2), x))
    return ips or ["127.0.0.1"]


def _send_push_message(push_type: str, target: str, title: str, content: str) -> tuple[bool, str]:
    """纯标准库发送手机推送（PushPlus 微信 / 飞书 / 钉钉 / 企业微信 / Bark）。"""
    target = target.strip()
    if not target or push_type == "none":
        return False, "未配置推送通道"
    try:
        if push_type == "pushplus":
            url = "https://www.pushplus.plus/send"
            payload = json.dumps({"token": target, "title": title, "content": content, "template": "txt"}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json; charset=utf-8"})
        elif push_type == "feishu":
            payload = json.dumps({"msg_type": "text", "content": {"text": f"{title}\n{content}"}}).encode("utf-8")
            req = urllib.request.Request(target, data=payload, headers={"Content-Type": "application/json; charset=utf-8"})
        elif push_type == "dingtalk":
            payload = json.dumps({"msgtype": "text", "text": {"content": f"{title}\n{content}"}}).encode("utf-8")
            req = urllib.request.Request(target, data=payload, headers={"Content-Type": "application/json; charset=utf-8"})
        elif push_type == "wecom":
            payload = json.dumps({"msgtype": "text", "text": {"content": f"{title}\n{content}"}}).encode("utf-8")
            req = urllib.request.Request(target, data=payload, headers={"Content-Type": "application/json; charset=utf-8"})
        elif push_type == "bark":
            base = target.rstrip("/")
            url = f"{base}/{urllib.parse.quote(title)}/{urllib.parse.quote(content)}"
            req = urllib.request.Request(url, method="GET")
        else:
            return False, f"不支持的推送类型: {push_type}"

        parsed_u = urllib.parse.urlparse(req.full_url)
        if parsed_u.scheme not in ("http", "https") or not parsed_u.netloc:
            return False, "推送地址仅支持 http/https URL"
        with urllib.request.urlopen(req, timeout=8) as resp:
            body = resp.read(4096).decode("utf-8", errors="replace")[:160]
            return True, f"HTTP {resp.status}: {body}"
    except Exception as exc:
        return False, str(exc)


HOK_PACKAGE = "com.tencent.tmgp.sgame"
DEFAULT_MUMU_DIRS = (
    r"C:\Program Files\Netease\MuMu Player 12",
    r"D:\Program Files\Netease\MuMu Player 12",
    r"D:\Netease\MuMu Player 12",
    r"E:\Netease\MuMu Player 12",
)


def _detect_default_mumu_dir() -> str:
    for cand in DEFAULT_MUMU_DIRS:
        if Path(cand).is_dir():
            return cand
    return ""


def _find_mumu_binaries(mumu_dir: str) -> tuple[str | None, str | None]:
    """在 MuMu 12 安装目录下探测 (MuMuManager.exe, 启动主程序.exe)。"""
    roots: list[Path] = []
    if mumu_dir:
        roots.append(Path(mumu_dir))
    for cand in DEFAULT_MUMU_DIRS:
        cp = Path(cand)
        if cp not in roots:
            roots.append(cp)

    mgr_exe: str | None = None
    launch_exe: str | None = None
    for root in roots:
        if not root.is_dir():
            continue
        if mgr_exe is None:
            for rel in ("nx_main/MuMuManager.exe", "shell/MuMuManager.exe", "MuMuManager.exe"):
                fp = root / rel
                if fp.is_file():
                    mgr_exe = str(fp)
                    break
        if launch_exe is None:
            for rel in ("nx_main/MuMuNxMain.exe", "shell/MuMuPlayer.exe", "MuMuNxMain.exe", "MuMuPlayer.exe"):
                fp = root / rel
                if fp.is_file():
                    launch_exe = str(fp)
                    break
        if mgr_exe or launch_exe:
            break
    return mgr_exe, launch_exe


def _parse_landscape_wm_size(output: str) -> tuple[int, int] | None:
    """解析 `adb shell wm size` 输出（优先取 Override size），返回横屏 (宽, 高)。"""
    import re
    matches = re.findall(r"(\d+)\s*x\s*(\d+)", output or "")
    if not matches:
        return None
    a, b = int(matches[-1][0]), int(matches[-1][1])
    if a <= 0 or b <= 0:
        return None
    return (max(a, b), min(a, b))


_MOBILE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1"/>
<title>斗地主 AI 手机监控看板</title>
<style>
  :root{--bg:#0f172a;--card:#1e293b;--card2:#162032;--bd:#334155;--tx:#f1f5f9;--mt:#94a3b8;--sky:#38bdf8;--grn:#4ade80;--amb:#fbbf24;--red:#f87171;}
  *{box-sizing:border-box;margin:0;padding:0;}
  body{background:var(--bg);color:var(--tx);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;padding:10px;max-width:860px;margin:0 auto;}
  .top{display:flex;justify-content:space-between;align-items:center;background:var(--card2);border:1px solid var(--bd);border-radius:10px;padding:10px 12px;margin-bottom:8px;}
  .title{font-weight:700;font-size:15px;}
  .pill{font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;background:var(--card);border:1px solid var(--bd);}
  .grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:8px;}
  @media(min-width:600px){.grid{grid-template-columns:repeat(4,1fr);}}
  .kpi{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:8px 10px;}
  .kpi .k{font-size:11px;color:var(--mt);}
  .kpi .v{font-size:15px;font-weight:700;margin-top:2px;}
  .bar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;background:var(--card2);border:1px solid var(--bd);border-radius:10px;padding:8px 10px;margin-bottom:8px;}
  button{border:none;border-radius:7px;padding:6px 12px;font-size:12px;font-weight:700;cursor:pointer;color:#fff;background:#334155;}
  button.start{background:#22c55e;color:#052e16;}
  button.stop{background:#ef4444;}
  button.warn{background:#b45309;}
  button.mumu{background:#7c3aed;}
  button.active{background:#0284c7;}
  .term{background:#0b1220;border:1px solid var(--bd);border-radius:10px;padding:10px;height:62vh;overflow-y:auto;font-family:ui-monospace,Consolas,monospace;font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-all;}
  .green{color:var(--grn);}.cyan{color:var(--sky);}.yellow{color:var(--amb);}.red{color:var(--red);}
  .gate{display:none;position:fixed;inset:0;background:rgba(15,23,42,.95);align-items:center;justify-content:center;z-index:99;}
  .gate-box{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:20px;width:88%;max-width:340px;text-align:center;}
  .gate-box input{width:100%;padding:9px 10px;margin:12px 0;border-radius:7px;border:1px solid var(--bd);background:#0b1220;color:var(--tx);font-size:14px;}
  .pv-wrap{position:relative;display:inline-block;max-width:100%;user-select:none;-webkit-user-select:none;}
  .pv-dot{position:absolute;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;border:2px solid #38bdf8;background:rgba(56,189,248,.35);pointer-events:none;animation:pvr .65s ease-out forwards;}
  @keyframes pvr{0%{transform:scale(.5);opacity:1;}100%{transform:scale(1.9);opacity:0;}}
</style>
</head>
<body>
<div class="top">
  <div>
    <div class="title">🃏 斗地主 AI 实时看板</div>
    <div id="sub" style="font-size:11px;color:#94a3b8;margin-top:2px;">连接中...</div>
  </div>
  <div id="pill" class="pill">● 连接中</div>
</div>
<div class="grid">
  <div class="kpi"><div class="k">累计总胜率</div><div id="k_all" class="v">--</div></div>
  <div class="kpi"><div class="k">地主胜率</div><div id="k_ll" class="v">--</div></div>
  <div class="kpi"><div class="k">农民胜率</div><div id="k_fm" class="v">--</div></div>
  <div class="kpi"><div class="k">连胜 / 本次</div><div id="k_st" class="v">--</div></div>
</div>
<div class="bar">
  <button class="start" onclick="act('start')">▶ 启动</button>
  <button class="stop" onclick="act('stop')">■ 停止</button>
  <button class="warn" onclick="act('restart_game')">🔄 重启王者</button>
  <button class="mumu" onclick="act('restart_mumu')">🖥 重启MuMu</button>
  <button id="btn_pv" onclick="togglePv()">📷 实时画面</button>
  <button id="f_all" class="active" onclick="setF('all')">全部</button>
  <button id="f_play" onclick="setF('play')">仅决策</button>
  <button id="f_warn" onclick="setF('warn')">仅告警</button>
  <label style="font-size:12px;color:#94a3b8;margin-left:auto;"><input type="checkbox" id="ascroll" checked/> 自动滚底</label>
</div>
<div id="pv_box" style="display:none;background:var(--card2);border:1px solid var(--bd);border-radius:10px;padding:8px;margin-bottom:8px;text-align:center;">
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;margin-bottom:6px;font-size:12px;color:#94a3b8;">
    <label style="color:#f1f5f9;font-weight:700;"><input type="checkbox" id="allow_tap"/> 👆 开启点图远程点击</label>
    <span id="tap_tip">关闭中（防误触）</span>
    <button style="padding:3px 9px;font-size:11px;" onclick="refreshPv(true)">🔄 刷新画面</button>
  </div>
  <div id="pv_wrap" class="pv-wrap">
    <img id="pv_img" style="max-width:100%;border-radius:6px;display:block;margin:0 auto;cursor:crosshair;" onclick="onPvClick(event)" alt="实时画面"/>
  </div>
</div>
<div id="term" class="term"></div>
<div id="gate" class="gate">
  <div class="gate-box">
    <div style="font-weight:700;font-size:15px;">🔒 请输入访问口令</div>
    <input id="tok_in" type="password" placeholder="在电脑控制台设置的口令"/>
    <button class="active" style="width:100%;padding:9px;" onclick="saveTok()">进入看板</button>
  </div>
</div>
<script>
let flt='all', showPv=false, pvBusy=false, pvCtrl=null, pvUrl='', tok=new URLSearchParams(location.search).get('token')||localStorage.getItem('ddz_tok')||'';
if(tok){localStorage.setItem('ddz_tok',tok);if(location.search.includes('token='))history.replaceState(null,'',location.pathname);}
function saveTok(){tok=document.getElementById('tok_in').value.trim();localStorage.setItem('ddz_tok',tok);document.getElementById('gate').style.display='none';poll();}
function setF(f){flt=f;['all','play','warn'].forEach(k=>document.getElementById('f_'+k).classList.toggle('active',k===f));poll();}
function togglePv(){showPv=!showPv;document.getElementById('pv_box').style.display=showPv?'block':'none';document.getElementById('btn_pv').classList.toggle('active',showPv);if(showPv){document.getElementById('tap_tip').textContent='正在加载实时画面...';refreshPv(true);}}
function authHdr(){return tok?{'Authorization':'Bearer '+tok}:{};}
async function refreshPv(forceFresh){
  if(!showPv)return;
  if(pvBusy){
    if(!forceFresh)return;
    try{if(pvCtrl)pvCtrl.abort();}catch(_){}
  }
  const myCtrl=(typeof AbortController!=='undefined')?new AbortController():null;
  pvCtrl=myCtrl;
  pvBusy=true;
  if(forceFresh)document.getElementById('tap_tip').textContent='正在刷新画面...';
  const timer=myCtrl?setTimeout(()=>{try{myCtrl.abort();}catch(_){}},8000):null;
  try{
    const u='/api/screenshot?t='+Date.now()+(forceFresh?'&fresh=1':'');
    const opts={headers:authHdr(),cache:'no-store'};
    if(myCtrl)opts.signal=myCtrl.signal;
    const r=await fetch(u,opts);
    if(r.status===401){document.getElementById('gate').style.display='flex';return;}
    if(!r.ok){document.getElementById('tap_tip').textContent='暂无画面 (HTTP '+r.status+')';return;}
    const b=await r.blob();
    const objUrl=URL.createObjectURL(b);
    const imgEl=document.getElementById('pv_img');
    imgEl.src=objUrl;
    if(pvUrl){try{URL.revokeObjectURL(pvUrl);}catch(_){}}
    pvUrl=objUrl;
    const now=new Date();
    const ts=String(now.getHours()).padStart(2,'0')+':'+String(now.getMinutes()).padStart(2,'0')+':'+String(now.getSeconds()).padStart(2,'0');
    const allow=document.getElementById('allow_tap').checked;
    document.getElementById('tap_tip').textContent=(allow?'可点图遥控 · ':'防误触 · ')+'更新 '+ts;
  }catch(e){
    if(!(e&&e.name==='AbortError'&&pvCtrl!==myCtrl)){
      document.getElementById('tap_tip').textContent=(e&&e.name==='AbortError')?'拉取超时，可点刷新重试':'拉取失败: '+(e&&e.message?e.message:'网络错误');
    }
  }finally{
    if(timer)clearTimeout(timer);
    if(pvCtrl===myCtrl){pvCtrl=null;pvBusy=false;}
  }
}
async function onPvClick(e){
  const allow=document.getElementById('allow_tap').checked;
  const tip=document.getElementById('tap_tip');
  if(!allow){tip.textContent='请先勾选「开启点图远程点击」';return;}
  const img=document.getElementById('pv_img');
  const r=img.getBoundingClientRect();
  if(r.width<=0||r.height<=0)return;
  const nx=Math.min(1,Math.max(0,(e.clientX-r.left)/r.width));
  const ny=Math.min(1,Math.max(0,(e.clientY-r.top)/r.height));
  const dot=document.createElement('div'); dot.className='pv-dot';
  dot.style.left=(nx*100).toFixed(2)+'%'; dot.style.top=(ny*100).toFixed(2)+'%';
  document.getElementById('pv_wrap').appendChild(dot); setTimeout(()=>dot.remove(),700);
  tip.textContent='已点击 ('+(nx*100).toFixed(1)+'%, '+(ny*100).toFixed(1)+'%)';
  try{
    await fetch('/api/tap',{method:'POST',headers:Object.assign({'Content-Type':'application/json'},authHdr()),body:JSON.stringify({nx,ny})});
    setTimeout(()=>refreshPv(true),650);
  }catch(err){tip.textContent='点击发送失败';}
}
function esc(s){return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
async function act(a){
  if(a==='stop' && !confirm('确定远程停止当前挂机任务？')) return;
  if(a==='restart_game' && !confirm('确定通过 ADB 强杀并重启王者荣耀？')) return;
  if(a==='restart_mumu' && !confirm('确定重启整个 MuMu 模拟器并重新拉起王者荣耀？（耗时约 40-60 秒）')) return;
  await fetch('/api/action',{method:'POST',headers:Object.assign({'Content-Type':'application/json'},authHdr()),body:JSON.stringify({action:a})});
  setTimeout(poll,300);
}
async function poll(){
  try{
    const r=await fetch('/api/state?filter='+flt,{headers:authHdr()});
    if(r.status===401){document.getElementById('gate').style.display='flex';return;}
    const d=await r.json();
    const pill=document.getElementById('pill');
    pill.textContent=d.status; pill.style.color=d.running?'#4ade80':'#94a3b8';
    document.getElementById('sub').textContent='运行时长 '+d.timer+' · 模式 '+d.mode;
    const s=d.stats;
    document.getElementById('k_all').textContent=s.tot?( (s.win/s.tot*100).toFixed(1)+'% ('+s.win+'胜'+(s.tot-s.win)+'负)' ):'0 局';
    document.getElementById('k_ll').textContent=s.ll_t?( (s.ll_w/s.ll_t*100).toFixed(1)+'% ('+s.ll_w+'/'+s.ll_t+')' ):'--';
    document.getElementById('k_fm').textContent=s.fm_t?( (s.fm_w/s.fm_t*100).toFixed(1)+'% ('+s.fm_w+'/'+s.fm_t+')' ):'--';
    const bm=s.bomb_t?(' · 炸'+(s.bomb_w/s.bomb_t*100).toFixed(0)+'%'):''; const eg=s.eg_t?(' · 残'+(s.eg_w/s.eg_t*100).toFixed(0)+'%'):''; document.getElementById('k_st').textContent=s.cur_streak+'连胜(高'+s.max_streak+')'+bm+eg;
    const term=document.getElementById('term');
    const html=d.logs.map(x=>x[1]?('<span class="'+x[1]+'">'+esc(x[0])+'</span>'):esc(x[0])).join('');
    if(term.innerHTML!==html){
      term.innerHTML=html;
      if(document.getElementById('ascroll').checked) term.scrollTop=term.scrollHeight;
    }
  }catch(e){document.getElementById('pill').textContent='● 断开重连中';}
}
poll(); setInterval(poll, 1500); setInterval(()=>refreshPv(false), 1200);
</script>
</body>
</html>"""


class FlatButton(tk.Button):
    """扁平现代风格按钮（带悬停变色）。"""

    def __init__(
        self,
        parent: tk.Misc,
        text: str,
        command,
        bg: str = C_BTN,
        hover_bg: str = C_BTN_H,
        fg: str = C_TEXT,
        font=FONT_UI_B,
        padx: int = 12,
        pady: int = 5,
        width: int | None = None,
        state: str = "normal",
    ) -> None:
        self._bg_normal = bg
        self._bg_hover = hover_bg
        kw = dict(
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=hover_bg,
            activeforeground=fg,
            disabledforeground="#64748B",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=font,
            padx=padx,
            pady=pady,
            state=state,
        )
        if width is not None:
            kw["width"] = width
        super().__init__(parent, **kw)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, _e=None) -> None:
        if str(self["state"]) != "disabled":
            self.configure(bg=self._bg_hover)

    def _on_leave(self, _e=None) -> None:
        self.configure(bg=self._bg_normal)


class DDZLauncherApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"王者荣耀斗地主 AI 控制台 Pro ({APP_VERSION})")
        _sw = self.root.winfo_screenwidth()
        _sh = self.root.winfo_screenheight()
        _w = min(max(1060, int(_sw * 0.80)), max(900, _sw - 60))
        _h = min(max(820, int(_sh * 0.86)), max(680, _sh - 80))
        _x = max(0, (_sw - _w) // 2)
        _y = max(0, (_sh - _h) // 2 - 16)
        self.root.geometry(f"{_w}x{_h}+{_x}+{_y}")
        self.root.minsize(min(940, _sw - 80), min(680, _sh - 100))
        self.root.configure(bg=C_BG)

        self.proc: subprocess.Popen | None = None
        self.proc_kind: str = "bot"
        self.proc_start_t: float = 0.0
        self.log_queue: queue.Queue[str] = queue.Queue(maxsize=5000)
        self.ui_cmd_queue: queue.Queue = queue.Queue()
        self._io_pool = ThreadPoolExecutor(max_workers=2)
        self._push_pool = ThreadPoolExecutor(max_workers=2)
        self._log_kind: str = "bot"
        self._telemetry_after_id: str | None = None
        self.log_buffer: list[tuple[str, str | None]] = []  # (line, tag)
        self.log_fp = None
        self.log_path: Path | None = None

        # 本次运行实时计数
        self.stat_games = 0
        self.stat_turns = 0
        self.stat_hard_new = 0

        # 基础与策略状态变量
        self.var_adb = tk.StringVar(value=_find_default_adb())
        self.var_device = tk.StringVar(value="127.0.0.1:16384")
        self.var_templates = tk.StringVar(value=str(BASE_DIR / "templates"))
        self.var_models = tk.StringVar(value=str(BASE_DIR / "models"))
        self.var_yolo_dir = tk.StringVar(value=str(BASE_DIR / "yolo_dataset"))

        self.var_use_douzero = tk.BooleanVar(value=True)
        self.var_model_mode = tk.StringVar(value="wp")  # wp | adp
        self.var_mode = tk.StringVar(value="auto")      # dry-run | auto
        self.var_allow_bid = tk.BooleanVar(value=True)
        self.var_no_double = tk.BooleanVar(value=True)
        self.var_use_ocr = tk.BooleanVar(value=False)
        self.var_dump_yolo = tk.BooleanVar(value=False)
        self.var_auto_continue = tk.BooleanVar(value=True)
        self.var_window = tk.StringVar(value="")
        self.var_interval = tk.StringVar(value="0.2")
        self.var_freeze_sec = tk.StringVar(value="180")
        self.var_freeze_auto_restart = tk.BooleanVar(value=False)
        self.var_mumu_dir = tk.StringVar(value=_detect_default_mumu_dir())
        self._restart_lock = threading.Lock()
        self._reset_restart_delay()
        self.var_rest_every_min = tk.StringVar(value="0")
        self.var_rest_dur_min = tk.StringVar(value="15")
        self.var_health_warn_extra = tk.StringVar(value="0")
        self.var_bid_call_th = tk.StringVar(value="0.00")
        self.var_bid_grab_th = tk.StringVar(value="0.00")
        self.var_resnet_weight = tk.StringVar(value="0.90")
        self._cached_wm_size: tuple[int, int] | None = None
        self._state_lock = threading.Lock()
        self._snap: dict = {
            "web_token": "",
            "status_text": "● 待机中",
            "model_mode": "wp",
            "adb": "adb",
            "device": "127.0.0.1:16384",
            "mumu_dir": "",
            "push_type": "none",
            "push_target": "",
            "push_on_match": True,
            "push_on_error": True,
            "running": False,
            "proc_start_t": 0.0,
            "stat_turns": 0,
        }

        # YOLO 训练与评测参数
        self.var_yolo_epochs = tk.StringVar(value="40")
        self.var_yolo_batch = tk.StringVar(value="8")
        self.var_yolo_imgsz = tk.StringVar(value="640")
        self.var_yolo_max = tk.StringVar(value="500")
        self.var_yolo_fix_labels = tk.BooleanVar(value=True)
        self.var_yolo_finetune = tk.BooleanVar(value=True)

        # 日志过滤状态
        self.var_log_filter = tk.StringVar(value="all")  # all | play | warn
        self.var_auto_scroll = tk.BooleanVar(value=True)

        # 手机远程监控（推送 + 网页看板）
        self.var_push_type = tk.StringVar(value="none")  # none | pushplus | feishu | dingtalk | wecom | bark
        self.var_push_target = tk.StringVar(value="")
        self.var_push_on_match = tk.BooleanVar(value=True)
        self.var_push_on_error = tk.BooleanVar(value=True)
        self.var_web_enabled = tk.BooleanVar(value=False)
        self.var_web_port = tk.StringVar(value="8765")
        self.var_web_token = tk.StringVar(value="")
        self.web_server: http.server.ThreadingHTTPServer | None = None

        self._load_config()
        self._configure_styles()
        self._build_ui()
        self._sync_thread_snap()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_logs()
        self._refresh_telemetry()
        if self.var_web_enabled.get():
            self._start_web_server(silent=True)

    def _load_config(self) -> None:
        if not CONFIG_FILE.is_file():
            return
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            saved_adb = data.get("adb", self.var_adb.get())
            if saved_adb and not Path(saved_adb).is_file():
                for cand_adb in DEFAULT_ADB_CANDIDATES:
                    if cand_adb != "adb" and Path(cand_adb).is_file():
                        saved_adb = cand_adb
                        break
            self.var_adb.set(saved_adb)
            self.var_device.set(data.get("device", self.var_device.get()))
            self.var_templates.set(data.get("templates", self.var_templates.get()))
            self.var_models.set(data.get("models", self.var_models.get()))
            self.var_yolo_dir.set(data.get("yolo_dir", self.var_yolo_dir.get()))
            self.var_use_douzero.set(bool(data.get("use_douzero", True)))
            self.var_model_mode.set(data.get("model_mode", "wp"))
            self.var_mode.set(data.get("mode", "auto"))
            self.var_allow_bid.set(bool(data.get("allow_bid", True)))
            self.var_no_double.set(bool(data.get("no_double", True)))
            self.var_use_ocr.set(bool(data.get("use_ocr", False)))
            self.var_dump_yolo.set(bool(data.get("dump_yolo", False)))
            self.var_auto_continue.set(bool(data.get("auto_continue", True)))
            self.var_window.set(data.get("window", ""))
            self.var_interval.set(str(data.get("interval", "0.2")))
            self.var_freeze_sec.set(str(data.get("freeze_watchdog_sec", "180")))
            self.var_freeze_auto_restart.set(bool(data.get("freeze_auto_restart", False)))
            saved_mumu = str(data.get("mumu_dir", "")).strip()
            self.var_mumu_dir.set(saved_mumu or _detect_default_mumu_dir())
            self.var_rest_every_min.set(str(data.get("rest_every_min", "0")))
            self.var_rest_dur_min.set(str(data.get("rest_duration_min", "15")))
            self.var_health_warn_extra.set(str(data.get("health_warn_extra_games", "0")))
            _def_ct, _def_gt = ("0.16", "0.26") if self.var_model_mode.get() == "adp" else ("0.00", "0.00")
            self.var_bid_call_th.set(str(data.get("bid_call_th", _def_ct)))
            self.var_bid_grab_th.set(str(data.get("bid_grab_th", _def_gt)))
            self.var_resnet_weight.set(str(data.get("resnet_weight", "0.90")))
            self.var_yolo_epochs.set(str(data.get("yolo_epochs", "40")))
            self.var_yolo_batch.set(str(data.get("yolo_batch", "8")))
            self.var_yolo_imgsz.set(str(data.get("yolo_imgsz", "640")))
            self.var_yolo_max.set(str(data.get("yolo_max", "500")))
            self.var_push_type.set(str(data.get("push_type", "none")))
            self.var_push_target.set(str(data.get("push_target", "")))
            self.var_push_on_match.set(bool(data.get("push_on_match", True)))
            self.var_push_on_error.set(bool(data.get("push_on_error", True)))
            self.var_web_enabled.set(bool(data.get("web_enabled", False)))
            self.var_web_port.set(str(data.get("web_port", "8765")))
            self.var_web_token.set(str(data.get("web_token", "")))
        except Exception:
            pass

    def _on_mode_change(self) -> None:
        if self.var_model_mode.get() == "adp":
            self.var_bid_call_th.set("0.16")
            self.var_bid_grab_th.set("0.26")
        else:
            self.var_bid_call_th.set("0.00")
            self.var_bid_grab_th.set("0.00")
        self._save_config()

    def _reset_bid_thresh(self) -> None:
        self._on_mode_change()

    def _apply_bid_thresh(self) -> None:
        try:
            ct = float(self.var_bid_call_th.get().strip())
            gt = float(self.var_bid_grab_th.get().strip())
            self.var_bid_call_th.set(f"{ct:.2f}")
            self.var_bid_grab_th.set(f"{gt:.2f}")
            self._save_config()
        except Exception:
            pass

    def _save_config(self) -> None:
        data = {
            "adb": self.var_adb.get().strip(),
            "device": self.var_device.get().strip(),
            "templates": self.var_templates.get().strip(),
            "models": self.var_models.get().strip(),
            "yolo_dir": self.var_yolo_dir.get().strip(),
            "use_douzero": self.var_use_douzero.get(),
            "model_mode": self.var_model_mode.get(),
            "mode": self.var_mode.get(),
            "allow_bid": self.var_allow_bid.get(),
            "no_double": self.var_no_double.get(),
            "use_ocr": self.var_use_ocr.get(),
            "dump_yolo": self.var_dump_yolo.get(),
            "auto_continue": self.var_auto_continue.get(),
            "window": self.var_window.get().strip(),
            "interval": self.var_interval.get().strip(),
            "freeze_watchdog_sec": self.var_freeze_sec.get().strip(),
            "freeze_auto_restart": self.var_freeze_auto_restart.get(),
            "mumu_dir": self.var_mumu_dir.get().strip(),
            "rest_every_min": self.var_rest_every_min.get().strip(),
            "rest_duration_min": self.var_rest_dur_min.get().strip(),
            "health_warn_extra_games": self.var_health_warn_extra.get().strip(),
            "bid_call_th": self.var_bid_call_th.get().strip(),
            "bid_grab_th": self.var_bid_grab_th.get().strip(),
            "resnet_weight": self.var_resnet_weight.get().strip(),
            "yolo_epochs": self.var_yolo_epochs.get().strip(),
            "yolo_batch": self.var_yolo_batch.get().strip(),
            "yolo_imgsz": self.var_yolo_imgsz.get().strip(),
            "yolo_max": self.var_yolo_max.get().strip(),
            "push_type": self.var_push_type.get().strip(),
            "push_target": self.var_push_target.get().strip(),
            "push_on_match": self.var_push_on_match.get(),
            "push_on_error": self.var_push_on_error.get(),
            "web_enabled": self.var_web_enabled.get(),
            "web_port": self.var_web_port.get().strip(),
            "web_token": self.var_web_token.get().strip(),
        }
        try:
            CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
            CONFIG_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        self._update_mode_hints()
        self._sync_thread_snap()

    def _sync_thread_snap(self, status_text: str | None = None) -> None:
        """仅在主线程调用：将 Tk 变量与运行态同步到线程安全纯字典快照，杜绝子线程触碰 Tcl/Tk。"""
        running = self.proc is not None and self.proc.poll() is None
        with self._state_lock:
            self._snap["web_token"] = self.var_web_token.get().strip()
            self._snap["model_mode"] = self.var_model_mode.get()
            self._snap["adb"] = self.var_adb.get().strip() or "adb"
            self._snap["device"] = self.var_device.get().strip()
            self._snap["mumu_dir"] = self.var_mumu_dir.get().strip()
            self._snap["push_type"] = self.var_push_type.get().strip()
            self._snap["push_target"] = self.var_push_target.get().strip()
            self._snap["push_on_match"] = bool(self.var_push_on_match.get())
            self._snap["push_on_error"] = bool(self.var_push_on_error.get())
            self._snap["running"] = running
            self._snap["proc_start_t"] = self.proc_start_t
            self._snap["stat_turns"] = self.stat_turns
            if status_text is not None:
                self._snap["status_text"] = status_text

    def _get_snap(self) -> dict:
        with self._state_lock:
            return dict(self._snap)

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure("TFrame", background=C_BG)
        style.configure("Card.TFrame", background=C_CARD)
        style.configure("TLabel", background=C_CARD, foreground=C_TEXT, font=FONT_UI)
        style.configure("Muted.TLabel", background=C_CARD, foreground=C_MUTED, font=FONT_UI)
        style.configure("TNotebook", background=C_BG, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=C_CARD2,
            foreground=C_MUTED,
            padding=(16, 7),
            font=FONT_UI_B,
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", C_CARD), ("active", C_BORDER)],
            foreground=[("selected", C_SKY), ("active", C_TEXT)],
        )
        style.configure(
            "Dark.TEntry",
            fieldbackground=C_INPUT,
            foreground=C_TEXT,
            insertcolor=C_TEXT,
            bordercolor=C_BORDER,
            lightcolor=C_BORDER,
            darkcolor=C_BORDER,
            padding=4,
        )
        style.configure(
            "Dark.TCombobox",
            fieldbackground=C_INPUT,
            background=C_CARD,
            foreground=C_TEXT,
            arrowcolor=C_TEXT,
            bordercolor=C_BORDER,
            lightcolor=C_BORDER,
            darkcolor=C_BORDER,
            padding=3,
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", C_INPUT)],
            foreground=[("readonly", C_TEXT)],
            background=[("readonly", C_CARD)],
        )
        style.configure(
            "Dark.TCheckbutton",
            background=C_CARD,
            foreground=C_TEXT,
            font=FONT_UI,
            indicatorbackground=C_INPUT,
            indicatorforeground=C_SKY,
        )
        style.map("Dark.TCheckbutton", background=[("active", C_CARD)], foreground=[("active", C_SKY)])
        style.configure(
            "Dark.TRadiobutton",
            background=C_CARD,
            foreground=C_TEXT,
            font=FONT_UI,
            indicatorbackground=C_INPUT,
            indicatorforeground=C_SKY,
        )
        style.map("Dark.TRadiobutton", background=[("active", C_CARD)], foreground=[("active", C_SKY)])

    def _build_ui(self) -> None:
        # ==================== 1. 顶部标题与状态栏 ====================
        hdr = tk.Frame(self.root, bg=C_CARD2, highlightthickness=1, highlightbackground=C_BORDER)
        hdr.pack(fill="x", padx=12, pady=(10, 6))

        left_h = tk.Frame(hdr, bg=C_CARD2)
        left_h.pack(side="left", padx=14, pady=10)
        tk.Label(left_h, text="🃏 王者荣耀斗地主 AI 控制台", bg=C_CARD2, fg=C_TEXT, font=FONT_TITLE).pack(anchor="w")
        tk.Label(
            left_h,
            text=f"{APP_VERSION}  ·  30ms 抓图  ·  全自动回房  ·  点图遥控  ·  定时休息  ·  一键重启",
            bg=C_CARD2,
            fg=C_MUTED,
            font=("Microsoft YaHei UI", 8),
        ).pack(anchor="w", pady=(2, 0))

        right_h = tk.Frame(hdr, bg=C_CARD2)
        right_h.pack(side="right", padx=14, pady=10)
        self.lbl_timer = tk.Label(right_h, text="00:00:00", bg=C_CARD2, fg=C_MUTED, font=("Consolas", 11, "bold"))
        self.lbl_timer.pack(side="right", padx=(10, 0))
        self.lbl_status_pill = tk.Label(
            right_h,
            text="● 待机中",
            bg="#1E293B",
            fg=C_MUTED,
            font=FONT_UI_B,
            padx=12,
            pady=4,
            highlightthickness=1,
            highlightbackground=C_BORDER,
        )
        self.lbl_status_pill.pack(side="right")

        # ==================== 2. 5 项实时健康遥测卡 ====================
        strip = tk.Frame(self.root, bg=C_BG)
        strip.pack(fill="x", padx=12, pady=(0, 6))
        for i in range(5):
            strip.columnconfigure(i, weight=1, uniform="kpi")

        def _make_kpi(col: int, title: str, init_val: str, color: str = C_TEXT) -> tk.Label:
            card = tk.Frame(strip, bg=C_CARD, highlightthickness=1, highlightbackground=C_BORDER)
            card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 4, 0 if col == 4 else 4))
            tk.Label(card, text=title, bg=C_CARD, fg=C_MUTED, font=("Microsoft YaHei UI", 8)).pack(anchor="w", padx=10, pady=(6, 0))
            val_lbl = tk.Label(card, text=init_val, bg=C_CARD, fg=color, font=FONT_METRIC)
            val_lbl.pack(anchor="w", padx=10, pady=(2, 7))
            return val_lbl

        self.kpi_vision = _make_kpi(0, "视觉引擎", "检测中...", C_SKY)
        self.kpi_brain = _make_kpi(1, "决策大脑", "检测中...", C_SKY)
        self.kpi_policy = _make_kpi(2, "当前策略与阈值", "WP · 0.00/0.00", C_GREEN)
        self.kpi_dataset = _make_kpi(3, "样本 / 疑难集", "0 / 0", C_TEXT)
        self.kpi_session = _make_kpi(4, "累计总胜率", "暂无战绩", C_TEXT)

        # ==================== 2.5 实时战绩统计条 ====================
        stat_bar = tk.Frame(self.root, bg=C_CARD2, highlightthickness=1, highlightbackground=C_BORDER)
        stat_bar.pack(fill="x", padx=12, pady=(0, 6))
        stat_btns = tk.Frame(stat_bar, bg=C_CARD2)
        stat_btns.pack(side="right", padx=(6, 8), pady=4)
        FlatButton(stat_btns, "🗑 重置", self.reset_stats, padx=8, pady=2, font=("Microsoft YaHei UI", 8)).pack(side="right", padx=(4, 0))
        FlatButton(stat_btns, "📊 战绩CSV", self.open_stats_csv, bg="#0F766E", hover_bg="#115E59", padx=8, pady=2, font=("Microsoft YaHei UI", 8)).pack(side="right", padx=4)
        self.lbl_stats_detail = tk.Label(
            stat_bar,
            text="🏆 累计战绩：0 局  |  地主：--  |  农民：--  |  连胜：0 (高 0)",
            bg=C_CARD2,
            fg=C_TEXT,
            font=FONT_UI,
            justify="left",
            anchor="w",
        )
        self.lbl_stats_detail.pack(side="left", fill="x", expand=True, padx=(12, 4), pady=5)
        stat_bar.bind("<Configure>", lambda e: self.lbl_stats_detail.configure(wraplength=max(320, e.width - 190)))

        # ==================== 3. 三分页功能控制区 ====================
        nb = ttk.Notebook(self.root)
        nb.pack(fill="x", padx=12, pady=(0, 6))

        tab_play = tk.Frame(nb, bg=C_CARD, highlightthickness=1, highlightbackground=C_BORDER)
        tab_lab = tk.Frame(nb, bg=C_CARD, highlightthickness=1, highlightbackground=C_BORDER)
        tab_cfg = tk.Frame(nb, bg=C_CARD, highlightthickness=1, highlightbackground=C_BORDER)
        tab_mob = tk.Frame(nb, bg=C_CARD, highlightthickness=1, highlightbackground=C_BORDER)
        nb.add(tab_play, text="  🎮 挂机与策略  ")
        nb.add(tab_lab, text="  🧪 训练与离线评测  ")
        nb.add(tab_mob, text="  📱 手机远程监控  ")
        nb.add(tab_cfg, text="  ⚙ 路径与环境设置  ")

        self._build_tab_play(tab_play)
        self._build_tab_lab(tab_lab)
        self._build_tab_mob(tab_mob)
        self._build_tab_cfg(tab_cfg)

        # ==================== 4. 实时日志终端 ====================
        log_box = tk.Frame(self.root, bg=C_CARD, highlightthickness=1, highlightbackground=C_BORDER)
        log_box.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        log_bar = tk.Frame(log_box, bg=C_CARD2)
        log_bar.pack(fill="x")
        tk.Label(log_bar, text="📟 实时识别、决策与评测终端", bg=C_CARD2, fg=C_TEXT, font=FONT_UI_B).pack(side="left", padx=10, pady=6)

        for val, lab in (("all", "全部"), ("play", "仅决策"), ("warn", "仅告警")):
            ttk.Radiobutton(
                log_bar,
                text=lab,
                variable=self.var_log_filter,
                value=val,
                style="Dark.TRadiobutton",
                command=self._rerender_logs,
            ).pack(side="left", padx=6)

        FlatButton(log_bar, "🧹 清空", self.clear_logs, padx=8, pady=2, font=("Microsoft YaHei UI", 8)).pack(side="right", padx=(4, 8), pady=4)
        FlatButton(log_bar, "📋 复制", self.copy_logs, padx=8, pady=2, font=("Microsoft YaHei UI", 8)).pack(side="right", padx=4, pady=4)
        FlatButton(log_bar, "📂 日志目录", self.open_logs_dir, padx=8, pady=2, font=("Microsoft YaHei UI", 8)).pack(side="right", padx=4, pady=4)
        ttk.Checkbutton(
            log_bar,
            text="自动滚屏",
            variable=self.var_auto_scroll,
            style="Dark.TCheckbutton",
        ).pack(side="right", padx=8)

        self.txt_log = scrolledtext.ScrolledText(
            log_box,
            wrap="word",
            font=FONT_MONO,
            bg=C_INPUT,
            fg="#E2E8F0",
            insertbackground=C_TEXT,
            relief="flat",
            bd=0,
            padx=8,
            pady=6,
            state="disabled",
        )
        self.txt_log.pack(fill="both", expand=True, padx=4, pady=4)
        self.txt_log.tag_config("green", foreground="#4ADE80")
        self.txt_log.tag_config("yellow", foreground="#FBBF24")
        self.txt_log.tag_config("cyan", foreground="#38BDF8")
        self.txt_log.tag_config("red", foreground="#F87171")

        self._update_mode_hints()

    def _build_tab_play(self, parent: tk.Frame) -> None:
        # Row 1A：设备连接
        r1a = tk.Frame(parent, bg=C_CARD)
        r1a.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(r1a, text="ADB 设备:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r1a, textvariable=self.var_device, style="Dark.TEntry", width=19).pack(side="left", padx=(6, 8))
        FlatButton(r1a, "⚡ 一键连MuMu", self.connect_mumu, bg="#0284C7", hover_bg="#0369A1", padx=10, pady=3).pack(side="left", padx=(0, 6))
        FlatButton(r1a, "🔍 查设备", self.check_adb, padx=10, pady=3).pack(side="left", padx=(0, 14))
        tk.Label(r1a, text="轮询(秒):", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r1a, textvariable=self.var_interval, style="Dark.TEntry", width=6).pack(side="left", padx=(4, 0))

        # Row 1B：极速抓图（独立成行，绝不裁切）
        r1b = tk.Frame(parent, bg=C_CARD)
        r1b.pack(fill="x", padx=12, pady=4)
        tk.Label(r1b, text="极速抓图(填MuMu/留空ADB):", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r1b, textvariable=self.var_window, style="Dark.TEntry", width=16).pack(side="left", padx=(6, 8))
        FlatButton(r1b, "⚡ 填MuMu", self._fill_mumu_window, bg="#0F766E", hover_bg="#115E59", padx=10, pady=2).pack(side="left", padx=(0, 6))
        FlatButton(r1b, "🚀 测速对齐", self.run_fast_cap_test, bg="#0284C7", hover_bg="#0369A1", padx=10, pady=2).pack(side="left", padx=(0, 12))
        tk.Label(r1b, text="冻结告警(秒):", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r1b, textvariable=self.var_freeze_sec, style="Dark.TEntry", width=5).pack(side="left", padx=(4, 0))

        # Row 2A：运行模式
        r2a = tk.Frame(parent, bg=C_CARD)
        r2a.pack(fill="x", padx=12, pady=4)
        tk.Label(r2a, text="运行模式:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Radiobutton(r2a, text="全自动出牌 (自动点击)", variable=self.var_mode, value="auto", style="Dark.TRadiobutton", command=self._save_config).pack(side="left", padx=(6, 14))
        ttk.Radiobutton(r2a, text="仅推荐不点击 (试跑)", variable=self.var_mode, value="dry-run", style="Dark.TRadiobutton", command=self._save_config).pack(side="left")

        # Row 2B：策略目标 + 可自定义叫/抢地主阈值（运行中实时热生效）
        r2b = tk.Frame(parent, bg=C_CARD)
        r2b.pack(fill="x", padx=12, pady=4)
        tk.Label(r2b, text="策略目标:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Radiobutton(r2b, text="WP 排位上星", variable=self.var_model_mode, value="wp", style="Dark.TRadiobutton", command=self._on_mode_change).pack(side="left", padx=(6, 12))
        ttk.Radiobutton(r2b, text="ADP 赢豆冲分", variable=self.var_model_mode, value="adp", style="Dark.TRadiobutton", command=self._on_mode_change).pack(side="left", padx=(0, 14))
        tk.Label(r2b, text="叫地主阈值:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ent_ct = ttk.Entry(r2b, textvariable=self.var_bid_call_th, style="Dark.TEntry", width=6)
        ent_ct.pack(side="left", padx=(4, 8))
        ent_ct.bind("<Return>", lambda _e: self._apply_bid_thresh())
        ent_ct.bind("<FocusOut>", lambda _e: self._apply_bid_thresh())
        tk.Label(r2b, text="抢地主阈值:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ent_gt = ttk.Entry(r2b, textvariable=self.var_bid_grab_th, style="Dark.TEntry", width=6)
        ent_gt.pack(side="left", padx=(4, 8))
        ent_gt.bind("<Return>", lambda _e: self._apply_bid_thresh())
        ent_gt.bind("<FocusOut>", lambda _e: self._apply_bid_thresh())
        FlatButton(r2b, "应用", self._apply_bid_thresh, bg="#2563EB", hover_bg="#1D4ED8", padx=8, pady=1, font=("Microsoft YaHei UI", 8, "bold")).pack(side="left", padx=(0, 6))
        FlatButton(r2b, "恢复推荐", self._reset_bid_thresh, padx=8, pady=1, font=("Microsoft YaHei UI", 8)).pack(side="left")

        # Row 3A & 3B：功能开关（两行排布，提示语绝不截断）
        r3a = tk.Frame(parent, bg=C_CARD)
        r3a.pack(fill="x", padx=12, pady=3)
        ttk.Checkbutton(r3a, text="启用 DouZero+ResNet", variable=self.var_use_douzero, style="Dark.TCheckbutton", command=self._save_config).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(r3a, text="自动叫/抢地主", variable=self.var_allow_bid, style="Dark.TCheckbutton", command=self._save_config).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(r3a, text="不消耗加倍卡", variable=self.var_no_double, style="Dark.TCheckbutton", command=self._save_config).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(r3a, text="🔁 局末自动继续", variable=self.var_auto_continue, style="Dark.TCheckbutton", command=self._save_config).pack(side="left")
        tk.Label(r3a, text="   ResNet权重:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left", padx=(10, 4))
        cb_rw = ttk.Combobox(
            r3a,
            textvariable=self.var_resnet_weight,
            values=("1.00", "0.95", "0.90", "0.85", "0.80", "0.70", "0.50", "0.00"),
            width=5,
            state="readonly",
            style="Dark.TCombobox",
        )
        cb_rw.pack(side="left")
        cb_rw.bind("<<ComboboxSelected>>", lambda _e: self._save_config())

        r3b = tk.Frame(parent, bg=C_CARD)
        r3b.pack(fill="x", padx=12, pady=3)
        ttk.Checkbutton(r3b, text="📸 攒 YOLO 训练集", variable=self.var_dump_yolo, style="Dark.TCheckbutton", command=self._save_config).pack(side="left", padx=(0, 10))
        self.lbl_hard_hint = tk.Label(r3b, text="", bg=C_CARD, fg=C_GREEN, font=("Microsoft YaHei UI", 8, "bold"))
        self.lbl_hard_hint.pack(side="left")

        # Row 3C：防卡死一键自救（重启游戏 / 重启 MuMu + 可选看门狗自动重启）
        r3c = tk.Frame(parent, bg=C_CARD)
        r3c.pack(fill="x", padx=12, pady=3)
        tk.Label(r3c, text="防卡死自救:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left", padx=(0, 6))
        FlatButton(r3c, "🔄 重启王者", self.restart_game, bg="#B45309", hover_bg="#92400E", padx=10, pady=2).pack(side="left", padx=(0, 6))
        FlatButton(r3c, "🖥 重启MuMu", self.restart_mumu, bg="#7C3AED", hover_bg="#6D28D9", padx=10, pady=2).pack(side="left", padx=(0, 12))
        ttk.Checkbutton(r3c, text="严重卡死自动重启MuMu (3级联防兜底)", variable=self.var_freeze_auto_restart, style="Dark.TCheckbutton", command=self._save_config).pack(side="left")

        # Row 3D：定时休息节奏（打完本局安全暂停，到点自动续局）
        r3d = tk.Frame(parent, bg=C_CARD)
        r3d.pack(fill="x", padx=12, pady=3)
        tk.Label(r3d, text="定时休息(0=关): 连续挂机", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r3d, textvariable=self.var_rest_every_min, style="Dark.TEntry", width=5).pack(side="left", padx=(4, 4))
        tk.Label(r3d, text="分钟后，休息", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r3d, textvariable=self.var_rest_dur_min, style="Dark.TEntry", width=4).pack(side="left", padx=(4, 4))
        tk.Label(r3d, text="分钟（局间安全暂停，防久挂弹休息提示）", bg=C_CARD, fg=C_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")

        # Row 3E：健康系统预警后多打几把再局间静候 15 分钟强退（支持运行中实时热生效）
        r3e = tk.Frame(parent, bg=C_CARD)
        r3e.pack(fill="x", padx=12, pady=3)
        tk.Label(r3e, text="健康预警后等强退 (-1=关, 0=打完本把即停): 再多打", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        cb_hw = ttk.Combobox(
            r3e,
            textvariable=self.var_health_warn_extra,
            values=("-1", "0", "1", "2", "3", "4", "5", "6", "7", "8", "10"),
            width=4,
            state="readonly",
            style="Dark.TCombobox",
        )
        cb_hw.pack(side="left", padx=(4, 4))
        cb_hw.bind("<<ComboboxSelected>>", lambda _e: self._save_config())
        tk.Label(r3e, text="把后停在局间等 15 分强退（防局中被踢）", bg=C_CARD, fg=C_MUTED, font=("Microsoft YaHei UI", 8)).pack(side="left")

        # Row 4：主控动作栏
        r4 = tk.Frame(parent, bg=C_CARD)
        r4.pack(fill="x", padx=12, pady=(8, 10))
        self.btn_start = FlatButton(r4, "▶  启动挂机助手", self.start_bot, bg=C_GREEN, hover_bg=C_GREEN_H, fg="#052E16", padx=18, pady=6, font=("Microsoft YaHei UI", 10, "bold"))
        self.btn_start.pack(side="left", padx=(0, 8))
        self.btn_stop = FlatButton(r4, "■  停止运行", self.stop_proc, bg=C_RED, hover_bg=C_RED_H, fg="#FFFFFF", padx=14, pady=6, font=("Microsoft YaHei UI", 10, "bold"), state="disabled")
        self.btn_stop.pack(side="left", padx=(0, 10))

        FlatButton(r4, "📂 疑难集", self.open_hard_dir, padx=10, pady=6).pack(side="right", padx=(6, 0))
        FlatButton(r4, "🎯 复测疑难集", self.run_hard_cases_test, bg="#0284C7", hover_bg="#0369A1", padx=10, pady=6).pack(side="right", padx=(6, 0))
        FlatButton(r4, "📕 翻车错题本", self.run_review_upsets, bg="#B45309", hover_bg="#92400E", padx=10, pady=6).pack(side="right", padx=(6, 0))

    def _build_tab_lab(self, parent: tk.Frame) -> None:
        # YOLO 参数分两行，避免宽屏外溢出
        r1a = tk.Frame(parent, bg=C_CARD)
        r1a.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(r1a, text="YOLO11n 训练参数:", bg=C_CARD, fg=C_SKY, font=FONT_UI_B).pack(side="left", padx=(0, 10))
        for lab, var in (("采集上限:", self.var_yolo_max), ("轮数:", self.var_yolo_epochs), ("Batch:", self.var_yolo_batch), ("尺寸:", self.var_yolo_imgsz)):
            tk.Label(r1a, text=lab, bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
            ttk.Entry(r1a, textvariable=var, style="Dark.TEntry", width=6).pack(side="left", padx=(4, 12))

        r1b = tk.Frame(parent, bg=C_CARD)
        r1b.pack(fill="x", padx=12, pady=3)
        ttk.Checkbutton(r1b, text="自动补标(--fix-labels)", variable=self.var_yolo_fix_labels, style="Dark.TCheckbutton").pack(side="left", padx=(0, 16))
        ttk.Checkbutton(r1b, text="基于现有权重微调", variable=self.var_yolo_finetune, style="Dark.TCheckbutton").pack(side="left")

        r2 = tk.Frame(parent, bg=C_CARD)
        r2.pack(fill="x", padx=12, pady=6)
        self.btn_yolo_preview = FlatButton(r2, "👁 抽检20张", self.run_yolo_preview, padx=11, pady=5)
        self.btn_yolo_preview.pack(side="left", padx=(0, 8))
        self.btn_yolo_train = FlatButton(r2, "🚀 训练 + 导ONNX", self.run_yolo_train, bg="#7C3AED", hover_bg="#6D28D9", padx=12, pady=5)
        self.btn_yolo_train.pack(side="left", padx=(0, 8))
        self.btn_test_hard = FlatButton(r2, "🎯 疑难集复测", self.run_hard_cases_test, bg="#0284C7", hover_bg="#0369A1", padx=11, pady=5)
        self.btn_test_hard.pack(side="left", padx=(0, 8))
        FlatButton(r2, "🖼 画框效果图", self.open_hard_vis_dir, padx=11, pady=5).pack(side="left")

        # 离线评测区
        r3 = tk.Frame(parent, bg=C_CARD)
        r3.pack(fill="x", padx=12, pady=(6, 10))
        tk.Label(r3, text="离线评测:", bg=C_CARD, fg=C_SKY, font=FONT_UI_B).pack(side="left", padx=(0, 8))
        self.btn_bench_ens = FlatButton(r3, "⚔ 双模型复式(1000局)", self.run_bench_ensemble, bg="#0F766E", hover_bg="#115E59", padx=11, pady=5)
        self.btn_bench_ens.pack(side="left", padx=(0, 8))
        self.btn_bench_bid = FlatButton(r3, "📊 叫牌模拟(1500局)", self.run_bench_bid, bg="#B45309", hover_bg="#92400E", padx=11, pady=5)
        self.btn_bench_bid.pack(side="left", padx=(0, 8))
        FlatButton(r3, "♟ 残局压测(30局)", self.run_bench_endgame, bg="#0284C7", hover_bg="#0369A1", padx=11, pady=5).pack(side="left")

    def _build_tab_cfg(self, parent: tk.Frame) -> None:
        parent.columnconfigure(1, weight=1)

        def _row(r: int, label: str, var: tk.StringVar, is_file: bool = False, open_cmd=None) -> None:
            tk.Label(parent, text=label, bg=C_CARD, fg=C_MUTED, font=FONT_UI, width=16, anchor="w").grid(row=r, column=0, sticky="w", padx=(12, 6), pady=4)
            ttk.Entry(parent, textvariable=var, style="Dark.TEntry").grid(row=r, column=1, sticky="ew", padx=4, pady=4)

            def _browse() -> None:
                if is_file:
                    path = filedialog.askopenfilename(title=f"选择 {label}", filetypes=[("可执行文件", "*.exe"), ("所有文件", "*.*")])
                else:
                    path = filedialog.askdirectory(title=f"选择 {label}")
                if path:
                    var.set(path)
                    self._save_config()

            FlatButton(parent, "浏览...", _browse, padx=10, pady=2).grid(row=r, column=2, padx=4, pady=4)
            if open_cmd is not None:
                FlatButton(parent, "📂 打开", open_cmd, padx=10, pady=2).grid(row=r, column=3, padx=(4, 12), pady=4)

        _row(0, "ADB 程序路径:", self.var_adb, is_file=True)
        _row(1, "牌面模板目录:", self.var_templates, is_file=False)
        _row(2, "模型根目录:", self.var_models, is_file=False, open_cmd=self.open_models_dir)
        _row(3, "YOLO 数据集目录:", self.var_yolo_dir, is_file=False, open_cmd=self.open_yolo_dir)
        _row(4, "MuMu 安装目录:", self.var_mumu_dir, is_file=False)

        r4 = tk.Frame(parent, bg=C_CARD)
        r4.grid(row=5, column=0, columnspan=4, sticky="ew", padx=12, pady=(4, 8))
        ttk.Checkbutton(r4, text="启用 RapidOCR 兜底（通常无需开启）", variable=self.var_use_ocr, style="Dark.TCheckbutton", command=self._save_config).pack(side="left")
        FlatButton(r4, "📂 打开项目根目录", lambda: self._open_path(BASE_DIR), padx=12, pady=3).pack(side="right", padx=(6, 0))
        FlatButton(r4, f"💾 备份快照 ({APP_VERSION})", self.backup_snapshot, bg="#0F766E", hover_bg="#115E59", padx=12, pady=3).pack(side="right")

    def _build_tab_mob(self, parent: tk.Frame) -> None:
        # 方案 1：微信/飞书/钉钉/Bark 推送
        r1 = tk.Frame(parent, bg=C_CARD)
        r1.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(r1, text="方案1 · 推送:", bg=C_CARD, fg=C_SKY, font=FONT_UI_B).pack(side="left", padx=(0, 6))
        for val, lab in (("none", "关闭"), ("pushplus", "PushPlus微信"), ("feishu", "飞书"), ("dingtalk", "钉钉"), ("wecom", "企业微信"), ("bark", "Bark")):
            ttk.Radiobutton(r1, text=lab, variable=self.var_push_type, value=val, style="Dark.TRadiobutton", command=self._save_config).pack(side="left", padx=4)

        r2 = tk.Frame(parent, bg=C_CARD)
        r2.pack(fill="x", padx=12, pady=4)
        tk.Label(r2, text="Token/Webhook:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r2, textvariable=self.var_push_target, style="Dark.TEntry", width=34).pack(side="left", padx=(6, 8), fill="x", expand=True)
        ttk.Checkbutton(r2, text="每局推", variable=self.var_push_on_match, style="Dark.TCheckbutton", command=self._save_config).pack(side="left", padx=3)
        ttk.Checkbutton(r2, text="报错/冻结推", variable=self.var_push_on_error, style="Dark.TCheckbutton", command=self._save_config).pack(side="left", padx=3)
        FlatButton(r2, "📨 测试", self.test_push_now, bg="#0284C7", hover_bg="#0369A1", padx=10, pady=3).pack(side="left", padx=(6, 0))

        # 方案 2：手机网页实时日志看板（拆分两行，绝不挤出边界）
        r3a = tk.Frame(parent, bg=C_CARD)
        r3a.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(r3a, text="方案2 · 网页看板:", bg=C_CARD, fg=C_SKY, font=FONT_UI_B).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(r3a, text="🌐 启用手机网页看板", variable=self.var_web_enabled, style="Dark.TCheckbutton", command=self._toggle_web_server).pack(side="left", padx=(0, 12))
        tk.Label(r3a, text="端口:", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r3a, textvariable=self.var_web_port, style="Dark.TEntry", width=7).pack(side="left", padx=(4, 12))
        tk.Label(r3a, text="口令(选填):", bg=C_CARD, fg=C_MUTED, font=FONT_UI).pack(side="left")
        ttk.Entry(r3a, textvariable=self.var_web_token, style="Dark.TEntry", width=14, show="*").pack(side="left", padx=(4, 0))

        r3b = tk.Frame(parent, bg=C_CARD)
        r3b.pack(fill="x", padx=12, pady=(2, 4))
        FlatButton(r3b, "🔄 应用/重启看板", self._restart_web_server, padx=10, pady=3).pack(side="left", padx=(0, 8))
        FlatButton(r3b, "📋 复制访问链接", self.copy_web_url, bg="#0F766E", hover_bg="#115E59", padx=10, pady=3).pack(side="left")

        r4 = tk.Frame(parent, bg=C_CARD)
        r4.pack(fill="x", padx=12, pady=(2, 10))
        self.lbl_web_url = tk.Label(
            r4,
            text="未启动（勾选「启用手机网页看板」后，同 Wi-Fi 或 Tailscale 5G 异地均可浏览器看日志）",
            bg=C_CARD,
            fg=C_MUTED,
            font=("Microsoft YaHei UI", 8),
            justify="left",
            anchor="w",
        )
        self.lbl_web_url.pack(fill="x", expand=True)
        r4.bind("<Configure>", lambda e: self.lbl_web_url.configure(wraplength=max(360, e.width - 16)))

    def _trigger_push_async(self, title: str, content: str, verbose: bool = False) -> None:
        snap = self._get_snap()
        ptype = snap["push_type"]
        target = snap["push_target"]
        if ptype == "none" or not target:
            if verbose:
                self.log_queue.put("[手机推送] 请先选择推送渠道并填入 Token / Webhook 地址。\n")
            return

        def _worker() -> None:
            ok, msg = _send_push_message(ptype, target, title, content)
            if verbose or not ok:
                prefix = "[手机推送成功]" if ok else "[手机推送失败]"
                self.log_queue.put(f"{prefix} ({ptype}) {msg}\n")

        try:
            self._push_pool.submit(_worker)
        except RuntimeError:
            pass

    def test_push_now(self) -> None:
        self._save_config()
        st = _read_match_stats()
        tot = st["tot"]
        wp_s = f"{st['win'] / tot * 100:.1f}% ({st['win']}胜{tot - st['win']}负)" if tot else "暂无记录"
        self._trigger_push_async("斗地主 AI 推送测试", f"连接正常！当前累计 {tot} 局，总胜率 {wp_s}。", verbose=True)

    def _current_web_urls(self) -> list[str]:
        port = self.var_web_port.get().strip() or "8765"
        return [f"http://{ip}:{port}" for ip in _get_local_ips()]

    def copy_web_url(self) -> None:
        urls = self._current_web_urls()
        url = urls[0]
        tok = self.var_web_token.get().strip()
        if tok:
            url = f"{url}/?token={urllib.parse.quote(tok)}"
        self.root.clipboard_clear()
        self.root.clipboard_append(url)
        self._append_log(f"[网页看板] 已复制访问地址到剪贴板：{url}\n")

    def _toggle_web_server(self) -> None:
        self._save_config()
        if self.var_web_enabled.get():
            self._start_web_server(silent=False)
        else:
            self._stop_web_server()

    def _restart_web_server(self) -> None:
        self._save_config()
        self._stop_web_server()
        if self.var_web_enabled.get():
            self._start_web_server(silent=False)
        else:
            self.var_web_enabled.set(True)
            self._save_config()
            self._start_web_server(silent=False)

    def _start_web_server(self, silent: bool = False) -> None:
        self._stop_web_server()
        try:
            port = int(self.var_web_port.get().strip() or "8765")
        except ValueError:
            port = 8765
            self.var_web_port.set("8765")

        # 若未设置口令，自动生成 16 位随机访问口令（防同局域网无密码操控模拟器）
        if not self.var_web_token.get().strip():
            auto_tok = secrets.token_urlsafe(12)[:16]
            self.var_web_token.set(auto_tok)
            self._save_config()
            masked = auto_tok[:2] + "****" + auto_tok[-2:]
            self._append_log(f"[网页看板安全] 未设置访问口令，已自动生成强口令 ({masked})，请点「📋 复制访问链接」获取完整地址。\n")
        else:
            self._sync_thread_snap()

        app = self
        max_post_bytes = 65536
        auth_lock = threading.Lock()
        auth_fails: dict[str, list[float]] = {}
        tap_state = {"last_t": 0.0}
        cap_lock = threading.Lock()
        cap_cache: dict = {"t": 0.0, "raw": b"", "mime": "image/jpeg"}
        conn_sem = threading.BoundedSemaphore(16)

        class _BoundedServer(http.server.ThreadingHTTPServer):
            daemon_threads = True
            def process_request(self, request, client_address) -> None:
                if not conn_sem.acquire(blocking=False):
                    try:
                        request.close()
                    except Exception:
                        pass
                    return
                try:
                    super().process_request(request, client_address)
                except Exception:
                    conn_sem.release()
                    try:
                        request.close()
                    except Exception:
                        pass

            def process_request_thread(self, request, client_address) -> None:
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    conn_sem.release()

        class _Handler(http.server.BaseHTTPRequestHandler):
            timeout = 10

            def log_message(self, format: str, *args) -> None:
                return

            def end_headers(self) -> None:
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Referrer-Policy", "no-referrer")
                super().end_headers()

            def _check_auth(self, query: dict[str, list[str]]) -> int:
                ip = self.client_address[0] if self.client_address else "unknown"
                now_t = time.monotonic()
                with auth_lock:
                    hist = [t for t in auth_fails.get(ip, []) if now_t - t < 60.0]
                    if hist:
                        auth_fails[ip] = hist
                    else:
                        auth_fails.pop(ip, None)
                    if len(hist) >= 5:
                        return 429
                need = app._get_snap()["web_token"]
                if not need:
                    return 401
                auth_hdr = self.headers.get("Authorization", "")
                got = auth_hdr[7:].strip() if auth_hdr.startswith("Bearer ") else (query.get("token") or [""])[0]
                if hmac.compare_digest(got, need):
                    with auth_lock:
                        auth_fails.pop(ip, None)
                    return 200
                with auth_lock:
                    if ip not in auth_fails and len(auth_fails) >= 1024:
                        oldest_ip = next(iter(auth_fails))
                        auth_fails.pop(oldest_ip, None)
                    auth_fails.setdefault(ip, []).append(now_t)
                return 401

            def _read_post_body(self) -> tuple[int, str]:
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    return 400, ""
                if length < 0:
                    return 400, ""
                if length > max_post_bytes:
                    return 413, ""
                raw = self.rfile.read(length) if length > 0 else b"{}"
                return 200, raw.decode("utf-8", errors="replace")

            def _send_json(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/":
                    raw = _MOBILE_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if parsed.path == "/api/state":
                    ac = self._check_auth(q)
                    if ac != 200:
                        self._send_json(ac, {"error": "rate_limited" if ac == 429 else "unauthorized"})
                        return
                    flt = (q.get("filter") or ["all"])[0]
                    with app._state_lock:
                        buf = list(app.log_buffer[-260:])
                        snap = dict(app._snap)
                    out_logs = []
                    for line, tag in buf:
                        if flt == "play" and not (tag in ("green", "cyan") or any(k in line for k in ("推荐动作", ">>>", "检测到", "叫地主", "抢地主", "=== ", "[战绩统计]"))):
                            continue
                        if flt == "warn" and tag not in ("yellow", "red"):
                            continue
                        out_logs.append([line, tag or ""])
                    running = bool(snap["running"])
                    el = int(time.perf_counter() - float(snap["proc_start_t"])) if running else 0
                    h, rem = divmod(max(0, el), 3600)
                    m, s = divmod(rem, 60)
                    self._send_json(200, {
                        "running": running,
                        "status": snap["status_text"],
                        "timer": f"{h:02d}:{m:02d}:{s:02d}",
                        "mode": "ADP" if snap["model_mode"] == "adp" else "WP",
                        "turns": snap["stat_turns"],
                        "stats": _read_match_stats(),
                        "logs": out_logs,
                    })
                    return
                if parsed.path == "/api/screenshot":
                    ac = self._check_auth(q)
                    if ac != 200:
                        self._send_json(ac, {"error": "rate_limited" if ac == 429 else "unauthorized"})
                        return
                    want_fresh = (q.get("fresh") or ["0"])[0] == "1"
                    pv_file = LOGS_DIR / "latest_frame.jpg"
                    raw = b""
                    mime = "image/jpeg"
                    file_age = 9999.0
                    if pv_file.is_file():
                        try:
                            file_age = max(0.0, time.time() - pv_file.stat().st_mtime)
                        except OSError:
                            file_age = 9999.0
                    # 挂机运行中且 latest_frame.jpg 较新时直接读 ~28KB 轻图；停机/休眠/过期时按需 ADB 现抓并压缩为轻图 JPEG
                    max_age = 1.2 if want_fresh else 3.0
                    if pv_file.is_file() and file_age <= max_age:
                        try:
                            raw = pv_file.read_bytes()
                        except OSError:
                            raw = b""
                    if not raw:
                        with cap_lock:
                            now_m = time.monotonic()
                            if (not want_fresh) and (now_m - cap_cache["t"]) < 1.0 and cap_cache["raw"]:
                                raw, mime = cap_cache["raw"], cap_cache["mime"]
                            else:
                                snap = app._get_snap()
                                adb_exe = snap["adb"] or "adb"
                                dev = snap["device"]
                                base = [adb_exe, "-s", dev] if dev else [adb_exe]
                                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                                try:
                                    r_cap = subprocess.run(
                                        base + ["exec-out", "screencap", "-p"],
                                        capture_output=True,
                                        timeout=5.0,
                                        creationflags=flags,
                                    )
                                    if r_cap.returncode == 0 and r_cap.stdout.startswith(b"\x89PNG"):
                                        raw = r_cap.stdout
                                        mime = "image/png"
                                        # 绝不直接往手机 Tailscale 传 3MB 原图 PNG：电脑端 8ms 压成 800px 轻图 JPEG (~25~35KB)
                                        try:
                                            import cv2 as _cv2
                                            import numpy as _np
                                            _arr = _np.frombuffer(raw, dtype=_np.uint8)
                                            _im = _cv2.imdecode(_arr, _cv2.IMREAD_COLOR)
                                            if _im is not None and _im.shape[1] > 0:
                                                if _im.shape[1] > 800:
                                                    _sc = 800.0 / float(_im.shape[1])
                                                    _im = _cv2.resize(_im, (800, max(1, int(_im.shape[0] * _sc))), interpolation=_cv2.INTER_AREA)
                                                _ok_j, _enc_j = _cv2.imencode(".jpg", _im, [int(_cv2.IMWRITE_JPEG_QUALITY), 62])
                                                if _ok_j:
                                                    raw = _enc_j.tobytes()
                                                    mime = "image/jpeg"
                                        except Exception:
                                            pass
                                        cap_cache["t"] = now_m
                                        cap_cache["raw"] = raw
                                        cap_cache["mime"] = mime
                                except Exception:
                                    pass
                    if not raw and pv_file.is_file():
                        try:
                            raw = pv_file.read_bytes()
                            mime = "image/jpeg"
                        except OSError:
                            raw = b""
                    if not raw:
                        self._send_json(503, {"error": "frame_unavailable"})
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", mime)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(parsed.query)
                if parsed.path == "/api/action":
                    ac = self._check_auth(q)
                    if ac != 200:
                        self._send_json(ac, {"error": "rate_limited" if ac == 429 else "unauthorized"})
                        return
                    code, body = self._read_post_body()
                    if code != 200:
                        self._send_json(code, {"error": "invalid_body_size"})
                        return
                    try:
                        act = json.loads(body).get("action", "")
                    except Exception:
                        self._send_json(400, {"error": "bad_json"})
                        return
                    if act == "start":
                        app.ui_cmd_queue.put(lambda: app.start_bot(reset_auto_restart=True, interactive=False))
                    elif act == "stop":
                        app.ui_cmd_queue.put(app.stop_proc)
                    elif act == "restart_game":
                        app.ui_cmd_queue.put(app.restart_game)
                    elif act == "restart_mumu":
                        app.ui_cmd_queue.put(app.restart_mumu)
                    else:
                        self._send_json(400, {"error": "unknown_action"})
                        return
                    self._send_json(200, {"ok": True, "action": act})
                    return
                if parsed.path == "/api/tap":
                    ac = self._check_auth(q)
                    if ac != 200:
                        self._send_json(ac, {"error": "rate_limited" if ac == 429 else "unauthorized"})
                        return
                    now_t = time.monotonic()
                    with auth_lock:
                        if (now_t - tap_state["last_t"]) < 0.15:
                            self._send_json(429, {"error": "tap_too_fast"})
                            return
                        tap_state["last_t"] = now_t
                    code, body = self._read_post_body()
                    if code != 200:
                        self._send_json(code, {"error": "invalid_body_size"})
                        return
                    try:
                        payload = json.loads(body)
                        nx = float(payload.get("nx", -1))
                        ny = float(payload.get("ny", -1))
                    except Exception:
                        self._send_json(400, {"error": "bad_payload"})
                        return
                    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                        self._send_json(400, {"error": "out_of_range"})
                        return
                    app.remote_tap_norm(nx, ny)
                    self._send_json(200, {"ok": True, "nx": nx, "ny": ny})
                    return
                self.send_response(404)
                self.end_headers()

        try:
            srv = _BoundedServer(("0.0.0.0", port), _Handler)
            self.web_server = srv
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            urls = "  |  ".join(self._current_web_urls())
            self.lbl_web_url.configure(text=f"● 看板已启动：{urls}   （手机浏览器打开即可；异地 5G 配 Tailscale 访问 100.x 地址）", fg=C_GREEN)
            if not silent:
                self._append_log(f"[网页看板] 已启动手机实时监控：{urls}\n")
        except Exception as exc:
            self.lbl_web_url.configure(text=f"● 启动失败：{exc}", fg=C_RED)
            self._append_log(f"[网页看板失败] {exc}\n")

    def _stop_web_server(self) -> None:
        if self.web_server is not None:
            try:
                self.web_server.shutdown()
                self.web_server.server_close()
            except Exception:
                pass
            self.web_server = None
        if hasattr(self, "lbl_web_url"):
            self.lbl_web_url.configure(text="未启动（勾选「启用手机网页看板」后，同 Wi-Fi 或安装 Tailscale 5G 异地均可浏览器实时看日志）", fg=C_MUTED)

    def _update_mode_hints(self) -> None:
        if not hasattr(self, "lbl_hard_hint"):
            return
        if self.var_dump_yolo.get():
            self.lbl_hard_hint.configure(text="（全量采集：train + hard_cases）", fg=C_AMBER)
        else:
            self.lbl_hard_hint.configure(text="✓ 已自动开启：仅捕获疑难集 (hard_cases)", fg=C_GREEN)

        _ct_s = self.var_bid_call_th.get().strip() or ("0.16" if self.var_model_mode.get() == "adp" else "0.00")
        _gt_s = self.var_bid_grab_th.get().strip() or ("0.26" if self.var_model_mode.get() == "adp" else "0.00")
        if self.var_model_mode.get() == "adp":
            self.kpi_policy.configure(text=f"ADP · {_ct_s}/{_gt_s}", fg=C_AMBER)
        else:
            self.kpi_policy.configure(text=f"WP · {_ct_s}/{_gt_s}", fg=C_GREEN)

    def _classify_line(self, line: str) -> str | None:
        if any(k in line for k in ("Traceback", "Error", "失败", "Exception", "[错误]", "[故障熔断]", "[画面冻结告警]", "[登录过期告警]")):
            return "red"
        if any(k in line for k in ("警告", "遮挡", "安全保护", "校验", "跳过", "异常", "未确认", "记牌器冲突", "余牌不符", "hard_cases", "[强制下线冷却]")):
            return "yellow"
        if any(k in line for k in (">>> 自动", "成功加载", "已加载", "已连接设备", "[YOLO采集]", "导出成功", "connected to", "推荐甜点", "[战绩统计]", "[看门狗恢复]", "[一键重启完成]", "[定时休息结束]", "[强制下线恢复]")):
            return "green"
        if any(k in line for k in ("轮到出牌", "叫/抢地主", "加倍阶段", "Epoch", "=== ", "[疑难集实测报告]", "[评测引擎", "[显存维护]", "[一键重启]", "[自动导航]", "[远程点图]", "[定时休息]", "[健康预警接管]", "[健康预警待机]", "[健康预警倒计时]", "[健康预警超时解除]", "[健康预警解除]", "[非对局空转自愈]")):
            return "cyan"
        return None

    def _match_filter(self, line: str, tag: str | None) -> bool:
        flt = self.var_log_filter.get()
        if flt == "all":
            return True
        if flt == "play":
            return tag in ("green", "cyan") or any(k in line for k in ("推荐动作", ">>>", "检测到", "叫地主", "抢地主", "=== "))
        if flt == "warn":
            return tag in ("yellow", "red")
        return True

    def _append_log(self, line: str) -> None:
        if self.log_fp is not None:
            try:
                self.log_fp.write(line)
                self.log_fp.flush()
                if self.log_fp.tell() > 20 * 1024 * 1024:
                    self._open_log_file(self._log_kind)
            except Exception:
                pass

        # 实时解析挂机计数
        if ">>> 自动" in line:
            self.stat_turns += 1
        if "自动点击继续下一局" in line:
            self.stat_games += 1
        if "[疑难集]" in line or "hard_" in line and "已保存" in line:
            self.stat_hard_new += 1
        if "[战绩统计] 本局:" in line:
            self._reset_restart_delay()
            if self.var_push_on_match.get():
                self._trigger_push_async("斗地主战绩播报", line.strip(), verbose=False)
        if "[画面冻结告警]" in line:
            if self.var_push_on_error.get():
                self._trigger_push_async("MuMu 画面疑似冻结卡死", line.strip(), verbose=False)
            if "(第3次)" in line and self.var_freeze_auto_restart.get():
                self._trigger_watchdog_auto_restart(direct_mumu=True)
        if "[看门狗自愈-失败]" in line:
            if self.var_push_on_error.get():
                self._trigger_push_async("看门狗重拉游戏失败，升级重启 MuMu", line.strip(), verbose=False)
            if self.var_freeze_auto_restart.get():
                self._trigger_watchdog_auto_restart(direct_mumu=True)
        if "[非对局空转自愈]" in line and self.var_push_on_error.get():
            self._trigger_push_async("非对局空转超 25 分钟，已自动重启王者", line.strip(), verbose=False)
        if "[看门狗恢复]" in line:
            self._reset_restart_delay()
            if self.var_push_on_error.get():
                self._trigger_push_async("MuMu 画面已恢复正常", line.strip(), verbose=False)
        if "[登录过期告警]" in line and self.var_push_on_error.get():
            self._trigger_push_async("王者荣耀 QQ 登录已过期，请扫码", line.strip(), verbose=False)
        if "[定时休息]" in line and (self.var_push_on_match.get() or self.var_push_on_error.get()):
            self._trigger_push_async("斗地主助手进入定时休息", line.strip(), verbose=False)
        if "[定时休息结束]" in line and (self.var_push_on_match.get() or self.var_push_on_error.get()):
            self._trigger_push_async("斗地主助手已恢复挂机", line.strip(), verbose=False)
        if "[强制下线冷却]" in line and (self.var_push_on_match.get() or self.var_push_on_error.get()):
            self._trigger_push_async("健康系统强制下线 15 分钟（已自动计时重连）", line.strip(), verbose=False)
        if "[强制下线恢复]" in line and (self.var_push_on_match.get() or self.var_push_on_error.get()):
            self._trigger_push_async("强制下线冷却结束，已重拉王者荣耀", line.strip(), verbose=False)

        tag = self._classify_line(line)
        with self._state_lock:
            self.log_buffer.append((line, tag))
            if len(self.log_buffer) > 2000:
                self.log_buffer = self.log_buffer[-1500:]
            self._snap["stat_turns"] = self.stat_turns

        if self._match_filter(line, tag):
            self.txt_log.configure(state="normal")
            self.txt_log.insert("end", line, tag)
            try:
                total_lines = int(self.txt_log.index("end-1c").split(".")[0])
                if total_lines > 1500:
                    self.txt_log.delete("1.0", f"{total_lines - 1200}.0")
            except Exception:
                pass
            if self.var_auto_scroll.get():
                self.txt_log.see("end")
            self.txt_log.configure(state="disabled")

    def _rerender_logs(self) -> None:
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        for line, tag in self.log_buffer:
            if self._match_filter(line, tag):
                self.txt_log.insert("end", line, tag)
        if self.var_auto_scroll.get():
            self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def _poll_logs(self) -> None:
        try:
            while True:
                fn = self.ui_cmd_queue.get_nowait()
                try:
                    fn()
                except Exception as exc:
                    self._append_log(f"[后台指令异常] {exc}\n")
        except queue.Empty:
            pass
        try:
            for _ in range(200):
                line = self.log_queue.get_nowait()
                self._append_log(line)
        except queue.Empty:
            pass

        if self.proc is not None:
            if self.proc.poll() is not None:
                self._on_proc_exited(self.proc.returncode)
            else:
                el = int(time.perf_counter() - self.proc_start_t)
                h, rem = divmod(el, 3600)
                m, s = divmod(rem, 60)
                self.lbl_timer.configure(text=f"{h:02d}:{m:02d}:{s:02d}", fg=C_SKY)

        self.root.after(80, self._poll_logs)

    def _refresh_telemetry(self) -> None:
        has_yolo, has_wp3, has_res3, has_bid = _probe_models_status(self.var_models.get().strip())
        if has_yolo:
            self.kpi_vision.configure(text="YOLO11n 就绪", fg=C_GREEN)
        else:
            self.kpi_vision.configure(text="传统模板回退", fg=C_AMBER)

        if has_wp3 and has_res3:
            bid_s = "+叫牌AI" if has_bid else ""
            try:
                _rw_p = int(round(max(0.0, min(1.0, float(self.var_resnet_weight.get().strip() or "0.90"))) * 100))
            except Exception:
                _rw_p = 90
            self.kpi_brain.configure(text=f"WP+ResNet {100-_rw_p}:{_rw_p}{bid_s}", fg=C_GREEN)
        elif has_wp3:
            self.kpi_brain.configure(text="单 DouZero-WP", fg=C_AMBER)
        else:
            self.kpi_brain.configure(text="启发式引擎", fg=C_RED)

        tr_n, va_n, hard_n = _count_yolo_images(self.var_yolo_dir.get().strip())
        self.kpi_dataset.configure(
            text=f"训 {tr_n} · 验 {va_n} · 疑难 {hard_n}",
            fg=C_AMBER if hard_n > 0 else C_TEXT,
        )
        st = _read_match_stats()
        tot = st["tot"]
        if tot > 0:
            wp_all = st["win"] / tot * 100.0
            c_wp = C_GREEN if wp_all >= 55.0 else (C_SKY if wp_all >= 50.0 else C_AMBER)
            self.kpi_session.configure(text=f"{wp_all:.1f}% ({st['win']}/{tot})", fg=c_wp)
            ll_s = f"{st['ll_w'] / st['ll_t'] * 100:.1f}% ({st['ll_w']}/{st['ll_t']})" if st["ll_t"] else "--"
            fm_s = f"{st['fm_w'] / st['fm_t'] * 100:.1f}% ({st['fm_w']}/{st['fm_t']})" if st["fm_t"] else "--"
            mode_parts = []
            if st["wp_t"]:
                mode_parts.append(f"WP {st['wp_w'] / st['wp_t'] * 100:.1f}%")
            if st["adp_t"]:
                mode_parts.append(f"ADP {st['adp_w'] / st['adp_t'] * 100:.1f}%")
            md_txt = f"  |  {' / '.join(mode_parts)}" if mode_parts else ""
            bm_s = f"  |  炸弹局：{st['bomb_w'] / st['bomb_t'] * 100:.0f}%({st['bomb_w']}/{st['bomb_t']})" if st["bomb_t"] else ""
            eg_s = f"  |  残局：{st['eg_w'] / st['eg_t'] * 100:.0f}%({st['eg_w']}/{st['eg_t']})" if st["eg_t"] else ""
            self.lbl_stats_detail.configure(
                text=f"🏆 {tot}局  |  地主：{ll_s}  |  农民：{fm_s}{bm_s}{eg_s}  |  连胜：{st['cur_streak']}(高{st['max_streak']}){md_txt}"
            )
        else:
            self.kpi_session.configure(text=f"0 局 · {self.stat_turns} 手", fg=C_MUTED)
            self.lbl_stats_detail.configure(
                text=f"🏆 累计战绩：0 局  |  地主：--  |  农民：--  |  连胜：0 (最高 0)  |  本次出牌：{self.stat_turns} 手"
            )
        if self._telemetry_after_id is not None:
            try:
                self.root.after_cancel(self._telemetry_after_id)
            except Exception:
                pass
        self._telemetry_after_id = self.root.after(2500, self._refresh_telemetry)

    def clear_logs(self) -> None:
        with self._state_lock:
            self.log_buffer.clear()
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def copy_logs(self) -> None:
        content = self.txt_log.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(content)
        self._append_log("[提示] 已复制当前终端日志到剪贴板。\n")

    @staticmethod
    def _python_exe() -> str:
        cur = Path(sys.executable)
        if cur.name.lower() == "pythonw.exe":
            cand = cur.with_name("python.exe")
            if cand.is_file():
                return str(cand)
        return sys.executable

    def _open_log_file(self, kind: str) -> None:
        self._log_kind = kind
        self._close_log_file()
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            old_logs = sorted(LOGS_DIR.glob("*.log"), key=lambda f: f.stat().st_mtime)
            for old_f in old_logs[:-29]:
                old_f.unlink(missing_ok=True)
            self.log_path = LOGS_DIR / f"{kind}_{time.strftime('%Y%m%d_%H%M%S')}.log"
            self.log_fp = self.log_path.open("a", encoding="utf-8")
        except Exception:
            self.log_fp = None
            self.log_path = None

    def _close_log_file(self) -> None:
        if self.log_fp is not None:
            try:
                self.log_fp.flush()
                self.log_fp.close()
            except Exception:
                pass
            self.log_fp = None

    @staticmethod
    def _open_path(target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def open_logs_dir(self) -> None:
        self._open_path(LOGS_DIR)

    def open_stats_csv(self) -> None:
        if not STATS_FILE.is_file():
            messagebox.showinfo("暂无战绩", r"还没有生成对局战绩记录，挂机打完一局结算后会自动创建 logs\match_stats.csv。")
            return
        if os.name == "nt":
            os.startfile(str(STATS_FILE))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(STATS_FILE)])

    def reset_stats(self) -> None:
        if not STATS_FILE.is_file():
            return
        if messagebox.askyesno("重置战绩", r"确定要清空累计战绩 (logs\match_stats.csv) 重新开始统计吗？"):
            try:
                STATS_FILE.unlink(missing_ok=True)
                self._refresh_telemetry()
                self._append_log("[战绩统计] 已清空历史战绩记录。\n")
            except Exception as exc:
                messagebox.showerror("清空失败", str(exc))

    def backup_snapshot(self) -> None:
        """一键打包当前代码、配置与战绩到 archive/ 方便随时回滚。"""
        self._save_config()
        arch_dir = BASE_DIR / "archive"
        arch_dir.mkdir(parents=True, exist_ok=True)
        snap_path = arch_dir / f"snapshot_{APP_VERSION}_{time.strftime('%Y%m%d_%H%M%S')}.zip"
        targets = [
            (BASE_DIR / "hok_ddz_gui.pyw", "hok_ddz_gui.pyw"),
            (CORE_SCRIPT, f"core/{CORE_SCRIPT.name}"),
            (YOLO_TRAIN_SCRIPT, f"core/{YOLO_TRAIN_SCRIPT.name}"),
            (CONFIG_FILE, "core/gui_config.json"),
            (STATS_FILE, "logs/match_stats.csv"),
        ]
        try:
            cnt = 0
            with zipfile.ZipFile(snap_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for src_p, arc_name in targets:
                    if src_p.is_file():
                        zf.write(src_p, arc_name)
                        cnt += 1
            self._append_log(f"[版本快照] 已备份 {cnt} 个核心文件至：{snap_path}\n")
            messagebox.showinfo("快照备份成功", f"已备份 {cnt} 个核心文件（含配置与战绩）至：\n{snap_path}")
        except Exception as exc:
            messagebox.showerror("备份失败", str(exc))

    def open_models_dir(self) -> None:
        self._open_path(Path(self.var_models.get().strip() or str(BASE_DIR / "models")))

    def open_yolo_dir(self) -> None:
        self._open_path(Path(self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset")))

    def open_hard_dir(self) -> None:
        self._open_path(Path(self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset")) / "hard_cases")

    def open_hard_vis_dir(self) -> None:
        self._open_path(Path(self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset")) / "hard_cases_vis")

    def connect_mumu(self) -> None:
        adb_exe = self.var_adb.get().strip() or "adb"
        addr = self.var_device.get().strip() or "127.0.0.1:16384"
        if ":" not in addr:
            addr = "127.0.0.1:16384"
            self.var_device.set(addr)
        self._save_config()
        self.lbl_status_pill.configure(text=f"● 连接中 {addr}...", fg=C_SKY)

        def _worker() -> None:
            try:
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                res = subprocess.run([adb_exe, "connect", addr], capture_output=True, text=True, timeout=6, creationflags=flags)
                out = (res.stdout + "\n" + res.stderr).strip()
                self.log_queue.put(f"[连接模拟器 {addr}]\n{out}\n\n")
                ok = "connected" in out.lower()
                def _ui_done() -> None:
                    self.lbl_status_pill.configure(text=f"● 已连接 {addr}" if ok else "● 连接失败", fg=C_GREEN if ok else C_RED)
                    self._sync_thread_snap(status_text=self.lbl_status_pill.cget("text"))
                self.ui_cmd_queue.put(_ui_done)
            except Exception as exc:
                err_msg = str(exc)
                self.log_queue.put(f"[连接失败] {err_msg}\n")
                self.ui_cmd_queue.put(lambda m=err_msg: messagebox.showerror("连接失败", f"执行 adb connect 失败：{m}"))

        self._io_pool.submit(_worker)


    def _adb_base_cmd(self) -> list[str]:
        adb_exe = self.var_adb.get().strip() or "adb"
        dev = self.var_device.get().strip()
        cmd = [adb_exe]
        if dev:
            cmd.extend(["-s", dev])
        return cmd

    def _run_restart_game_sync(self, auto_triggered: bool = False) -> tuple[bool, str]:
        snap = self._get_snap()
        adb_exe = snap["adb"] or "adb"
        dev = snap["device"] or "127.0.0.1:16384"
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        tag = "[自动自救]" if auto_triggered else "[一键重启]"
        self.log_queue.put(f"{tag} 正在通过 ADB 重启王者荣耀 ({dev})...\n")
        try:
            if ":" in dev:
                subprocess.run([adb_exe, "connect", dev], capture_output=True, text=True, timeout=8, creationflags=creationflags)
            base = [adb_exe, "-s", dev] if dev else [adb_exe]
            r_stop = subprocess.run(
                base + ["shell", "am", "force-stop", HOK_PACKAGE],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12,
                creationflags=creationflags,
            )
            if r_stop.returncode != 0:
                err = (r_stop.stderr or r_stop.stdout or f"exit {r_stop.returncode}").strip()
                self.log_queue.put(f"[一键重启失败] ADB 强杀游戏失败：{err}\n")
                return False, err
            time.sleep(2.0)
            r_start = subprocess.run(
                base + ["shell", "monkey", "-p", HOK_PACKAGE, "-c", "android.intent.category.LAUNCHER", "1"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=creationflags,
            )
            if r_start.returncode != 0:
                err = (r_start.stderr or r_start.stdout or f"exit {r_start.returncode}").strip()
                self.log_queue.put(f"[一键重启失败] ADB 拉起游戏失败：{err}\n")
                return False, err
            msg = "已重新拉起王者荣耀（若对局中将弹重连提示，否则请在大厅进入斗地主房间）"
            self.log_queue.put(f"[一键重启完成] {msg}\n")
            return True, msg
        except Exception as exc:
            self.log_queue.put(f"[一键重启失败] {exc}\n")
            return False, str(exc)

    def _run_restart_mumu_sync(self, auto_triggered: bool = False, launch_game: bool = True) -> tuple[bool, str]:
        snap = self._get_snap()
        adb_exe = snap["adb"] or "adb"
        dev = snap["device"] or "127.0.0.1:16384"
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        tag = "[自动自救]" if auto_triggered else "[一键重启]"
        mgr_exe, launch_exe = _find_mumu_binaries(snap["mumu_dir"])
        if not mgr_exe and not launch_exe:
            msg = "未找到 MuMu 12 程序，请先在「路径与环境设置」指定 MuMu 安装目录。"
            self.log_queue.put(f"[一键重启失败] {msg}\n")
            return False, msg

        try:
            def _is_mumu_device_running() -> bool:
                if os.name != "nt":
                    return True
                try:
                    tl = subprocess.run(
                        ["tasklist"],
                        capture_output=True,
                        text=True,
                        encoding="gbk",
                        errors="replace",
                        timeout=6,
                        creationflags=creationflags,
                    )
                    low = (tl.stdout or "").lower()
                    return ("mumunxdevice.exe" in low) or ("mumuplayer.exe" in low)
                except Exception:
                    return False

            def _detect_vm_index(mgr: str, target_dev: str) -> str:
                want_port = ""
                if ":" in target_dev:
                    want_port = target_dev.rsplit(":", 1)[-1].strip()
                try:
                    ri = subprocess.run(
                        [mgr, "info", "-v", "all"],
                        cwd=str(Path(mgr).parent),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=10,
                        creationflags=creationflags,
                    )
                    raw = (ri.stdout or "").strip()
                    if raw:
                        info = json.loads(raw)
                        if isinstance(info, dict):
                            if "index" in info:
                                return str(info["index"])
                            first_idx = None
                            for k, v in info.items():
                                if isinstance(v, dict):
                                    idx_s = str(v.get("index", k))
                                    if first_idx is None:
                                        first_idx = idx_s
                                    if want_port and str(v.get("adb_port", "")) == want_port:
                                        return idx_s
                            if first_idx is not None:
                                return first_idx
                except Exception:
                    pass
                return "0"

            launched_ok = False
            if mgr_exe:
                mgr_cwd = str(Path(mgr_exe).parent)
                vm_idx = _detect_vm_index(mgr_exe, dev)
                self.log_queue.put(f"{tag} 正在通过 MuMuManager 关闭并重拉实例 #{vm_idx} ({mgr_exe})...\n")
                try:
                    subprocess.run(
                        [mgr_exe, "control", "-v", vm_idx, "shutdown"],
                        cwd=mgr_cwd,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=15,
                        creationflags=creationflags,
                    )
                except Exception:
                    pass
                time.sleep(3.5)
                if os.name == "nt" and _is_mumu_device_running():
                    subprocess.run(
                        ["taskkill", "/F", "/IM", "MuMuNxDevice.exe", "/IM", "MuMuVMMHeadless.exe"],
                        capture_output=True,
                        timeout=10,
                        creationflags=creationflags,
                    )
                    time.sleep(2.5)
                r = subprocess.run(
                    [mgr_exe, "control", "-v", vm_idx, "launch"],
                    cwd=mgr_cwd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                    creationflags=creationflags,
                )
                r_out = ((r.stdout or "") + " " + (r.stderr or "")).strip()
                time.sleep(4.5)
                if _is_mumu_device_running():
                    launched_ok = True
                else:
                    self.log_queue.put(f"{tag} MuMuManager launch 后未检测到模拟器进程(rc={r.returncode} {r_out[:120]})，自动回退直接启动主程序...\n")

            if (not launched_ok) and launch_exe:
                self.log_queue.put(f"{tag} 正在直接拉起 MuMu 主程序 ({launch_exe})...\n")
                try:
                    if os.name == "nt" and hasattr(os, "startfile"):
                        os.startfile(launch_exe)
                    else:
                        subprocess.Popen([launch_exe], cwd=str(Path(launch_exe).parent))
                except Exception:
                    subprocess.Popen([launch_exe], cwd=str(Path(launch_exe).parent))

            # 轮询等待安卓系统启动完成并自动重连 ADB（最多 75 秒）
            self.log_queue.put(f"{tag} 等待 MuMu 启动并重连 ADB ({dev})...\n")
            booted = False
            t_end = time.perf_counter() + 75.0
            time.sleep(8.0)
            while time.perf_counter() < t_end:
                try:
                    if ":" in dev:
                        subprocess.run([adb_exe, "connect", dev], capture_output=True, text=True, timeout=6, creationflags=creationflags)
                    base = [adb_exe, "-s", dev] if dev else [adb_exe]
                    rb = subprocess.run(
                        base + ["shell", "getprop", "sys.boot_completed"],
                        capture_output=True,
                        text=True,
                        timeout=6,
                        creationflags=creationflags,
                    )
                    if rb.returncode == 0 and rb.stdout.strip() == "1":
                        booted = True
                        break
                except Exception:
                    pass
                time.sleep(3.0)

            if not booted:
                msg = "MuMu 已触发重启，但 75 秒内未等到 ADB 就绪，请稍后手动点「⚡ 一键连MuMu」。"
                self.log_queue.put(f"[一键重启失败] {msg}\n")
                return False, msg

            self.log_queue.put(f"{tag} MuMu 启动完成且 ADB 已重连！\n")
            if launch_game:
                time.sleep(3.0)
                ok_g, msg_g = self._run_restart_game_sync(auto_triggered=auto_triggered)
                if ok_g:
                    return True, "MuMu 与王者荣耀均已重启就绪，请检查大厅/重连提示并进入斗地主房间。"
                return False, f"MuMu 已重启就绪，但拉起王者荣耀失败：{msg_g}"
            msg = "MuMu 模拟器已重启并重新连接 ADB。"
            self.log_queue.put(f"[一键重启完成] {msg}\n")
            return True, msg
        except Exception as exc:
            self.log_queue.put(f"[一键重启失败] {exc}\n")
            return False, str(exc)

    def restart_game(self) -> None:
        self._save_config()
        if not self._restart_lock.acquire(blocking=False):
            self._append_log("[一键重启] 已有重启任务正在执行，请稍候...\n")
            return

        def _worker() -> None:
            try:
                ok, msg = self._run_restart_game_sync(auto_triggered=False)
                if self._get_snap()["push_on_error"]:
                    title = "王者荣耀已重启" if ok else "王者荣耀重启失败"
                    self._trigger_push_async(title, msg, verbose=False)
            finally:
                self._restart_lock.release()

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_bot_for_reboot(self) -> bool:
        """仅在主线程调用：若当前正在挂机，先优雅暂停助手以防 MuMu 重启期间触发误报崩溃。"""
        if self.proc is not None and self.proc.poll() is None and self.proc_kind == "bot":
            self._append_log("[一键重启] 检测到挂机助手运行中，先暂停助手，待 MuMu 重启就绪后自动拉起...\n")
            self.stop_proc()
            return True
        return False

    def restart_mumu(self) -> None:
        self._save_config()
        if not self._restart_lock.acquire(blocking=False):
            self._append_log("[一键重启] 已有重启任务正在执行，请稍候...\n")
            return
        try:
            was_running_bot = self._stop_bot_for_reboot()
            with self._state_lock:
                self._cached_wm_size = None

            def _worker() -> None:
                try:
                    ok, msg = self._run_restart_mumu_sync(auto_triggered=False, launch_game=True)
                    if ok and was_running_bot:
                        self.log_queue.put("[一键重启完成] MuMu 与王者已就绪，自动重新启动挂机助手接管回房...\n")
                        self.ui_cmd_queue.put(lambda: self.start_bot(reset_auto_restart=True, interactive=False))
                    if self._get_snap()["push_on_error"]:
                        title = "MuMu 模拟器已重启就绪" if ok else "MuMu 重启未完全就绪"
                        self._trigger_push_async(title, msg, verbose=False)
                finally:
                    self._restart_lock.release()

            threading.Thread(target=_worker, daemon=True).start()
        except Exception:
            self._restart_lock.release()
            raise

    def _reset_restart_delay(self) -> None:
        self._restart_after = 0.0
        self._restart_attempts = 0

    def _trigger_watchdog_auto_restart(self, direct_mumu: bool = False) -> None:
        # 仅处理在运行的挂机进程。连续故障每次至少间隔 10、20、30 分钟。
        now = time.monotonic()
        if now < self._restart_after or self.proc_kind != "bot" or self.proc is None or self.proc.poll() is not None:
            return
        if not self._restart_lock.acquire(blocking=False):
            return
        try:
            target_proc = self.proc
            was_running_bot = (target_proc is not None and target_proc.poll() is None and self.proc_kind == "bot")

            def _worker() -> None:
                try:
                    if direct_mumu:
                        self.log_queue.put("[一键重启] 底层 1/2 级自愈未恢复，3 级联防接管：直接重启整个 MuMu 模拟器...\n")
                        ok, msg = False, ""
                    else:
                        self.log_queue.put("[一键重启] 冻结看门狗触发自动自救：先尝试 ADB 重启王者...\n")
                        ok, msg = self._run_restart_game_sync(auto_triggered=True)
                    if not ok:
                        if not direct_mumu:
                            self.log_queue.put("[一键重启] ADB 重启王者无响应，自动升级为重启整个 MuMu 模拟器...\n")
                        if was_running_bot:
                            done_ev = threading.Event()
                            def _stop_if_same() -> None:
                                try:
                                    if self.proc is target_proc and self.proc.poll() is None:
                                        self.stop_proc()
                                finally:
                                    done_ev.set()
                            self.ui_cmd_queue.put(_stop_if_same)
                            done_ev.wait(timeout=4.0)
                        with self._state_lock:
                            self._cached_wm_size = None
                        ok, msg = self._run_restart_mumu_sync(auto_triggered=True, launch_game=True)
                        if ok and was_running_bot:
                            self.log_queue.put("[一键重启完成] MuMu 重启就绪，自动重新拉起挂机助手接管回房...\n")
                            self.ui_cmd_queue.put(lambda: self.start_bot(reset_auto_restart=False, interactive=False))
                    if self._get_snap()["push_on_error"]:
                        title = "看门狗自动重启完成" if ok else "看门狗自动重启失败"
                        self._trigger_push_async(title, msg, verbose=False)
                finally:
                    self._restart_lock.release()

            threading.Thread(target=_worker, daemon=True).start()
            self._restart_attempts += 1
            self._restart_after = now + min(1800.0, 600.0 * self._restart_attempts)
        except Exception:
            self._restart_lock.release()
            raise

    def remote_tap_norm(self, nx: float, ny: float) -> None:
        """通过 ADB 异步点击模拟器归一化坐标 (nx, ny)，用于手机网页看板远程救场。"""
        nx = max(0.0, min(1.0, float(nx)))
        ny = max(0.0, min(1.0, float(ny)))

        def _worker() -> None:
            snap = self._get_snap()
            adb_exe = snap["adb"] or "adb"
            dev = snap["device"]
            base = [adb_exe, "-s", dev] if dev else [adb_exe]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            try:
                with self._state_lock:
                    cached_sz = self._cached_wm_size
                if cached_sz is None:
                    r_sz = subprocess.run(
                        base + ["shell", "wm", "size"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=6,
                        creationflags=creationflags,
                    )
                    parsed = _parse_landscape_wm_size(r_sz.stdout)
                    if parsed is not None:
                        with self._state_lock:
                            self._cached_wm_size = parsed
                        cached_sz = parsed
                w, h = cached_sz or (2200, 1000)
                px = max(1, min(w - 1, int(round(nx * w))))
                py = max(1, min(h - 1, int(round(ny * h))))
                r_tap = subprocess.run(
                    base + ["shell", "input", "tap", str(px), str(py)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=6,
                    creationflags=creationflags,
                )
                if r_tap.returncode == 0:
                    self.log_queue.put(f"[远程点图] 已点击模拟器 ({px}, {py}) [norm=({nx:.3f}, {ny:.3f})]\n")
                else:
                    err = (r_tap.stderr or r_tap.stdout or f"exit {r_tap.returncode}").strip()
                    self.log_queue.put(f"[远程点图失败] {err}\n")
            except Exception as exc:
                self.log_queue.put(f"[远程点图失败] {exc}\n")

        try:
            self._io_pool.submit(_worker)
        except RuntimeError:
            pass

    def check_adb(self) -> None:
        adb_exe = self.var_adb.get().strip() or "adb"
        self.lbl_status_pill.configure(text="● 检测设备中...", fg=C_SKY)

        def _worker() -> None:
            try:
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                res = subprocess.run([adb_exe, "devices"], capture_output=True, text=True, timeout=5, creationflags=flags)
                out = res.stdout.strip() or res.stderr.strip()
                self.log_queue.put(f"[ADB 检测]\n{out}\n\n")
                ok = "\tdevice" in res.stdout
                def _ui_done() -> None:
                    self.lbl_status_pill.configure(text="● 设备在线" if ok else "● 未检测到设备", fg=C_GREEN if ok else C_RED)
                    self._sync_thread_snap(status_text=self.lbl_status_pill.cget("text"))
                self.ui_cmd_queue.put(_ui_done)
            except Exception as exc:
                err_msg = str(exc)
                self.log_queue.put(f"[ADB 检测失败] {err_msg}\n")
                self.ui_cmd_queue.put(lambda m=err_msg: messagebox.showerror("ADB 路径错误", f"无法运行 ADB：{m}\n请到「路径与环境设置」重新选择 adb.exe。"))

        self._io_pool.submit(_worker)

    def _set_running_ui(self, running: bool, status_text: str = "", color: str = C_GREEN) -> None:
        state_idle = "disabled" if running else "normal"
        for btn in (self.btn_start, self.btn_yolo_preview, self.btn_yolo_train, self.btn_test_hard, self.btn_bench_ens, self.btn_bench_bid):
            btn.configure(state=state_idle)
        self.btn_stop.configure(state="normal" if running else "disabled")
        pill_txt = f"● {status_text}" if status_text else None
        if pill_txt:
            self.lbl_status_pill.configure(text=pill_txt, fg=color)
        if not running:
            self.lbl_timer.configure(fg=C_MUTED)
        self._sync_thread_snap(status_text=pill_txt)

    def _launch_subprocess(self, cmd: list[str], title: str, kind: str, status_text: str, interactive: bool = True) -> None:
        if self.proc is not None and self.proc.poll() is None:
            if interactive:
                messagebox.showwarning("任务运行中", "请先点击「■ 停止运行」结束当前任务。")
            else:
                self._append_log("[提示] 已有任务正在运行，跳过重复启动。\n")
            return
        self._save_config()
        self.proc_kind = kind
        self.proc_start_t = time.perf_counter()
        if kind == "bot":
            self.stat_games = 0
            self.stat_turns = 0
            self.stat_hard_new = 0
        self._open_log_file(kind)
        log_tip = f"日志：{self.log_path}\n" if self.log_path else ""
        self._append_log(f"=== {title} ===\n命令：{' '.join(cmd)}\n{log_tip}\n")
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}

        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(BASE_DIR),
                env=env,
                creationflags=creationflags,
            )
        except Exception as exc:
            self._close_log_file()
            if interactive:
                messagebox.showerror("启动失败", str(exc))
            else:
                self._append_log(f"[启动失败] {exc}\n")
            return

        self._set_running_ui(True, status_text, C_GREEN)
        proc_stdout = self.proc.stdout

        def _reader() -> None:
            if proc_stdout is None:
                return
            try:
                for line in proc_stdout:
                    try:
                        self.log_queue.put(line, timeout=0.2)
                    except queue.Full:
                        pass
            finally:
                try:
                    proc_stdout.close()
                except Exception:
                    pass

        threading.Thread(target=_reader, daemon=True).start()

    def start_bot(self, reset_auto_restart: bool = True, interactive: bool = True) -> None:
        if reset_auto_restart:
            self._reset_restart_delay()
        if not CORE_SCRIPT.is_file():
            if interactive:
                messagebox.showerror("缺少主程序", f"未找到 {CORE_SCRIPT}")
            else:
                self._append_log(f"[缺少主程序] 未找到 {CORE_SCRIPT}\n")
            return
        cmd = [
            self._python_exe(),
            "-u",
            str(CORE_SCRIPT),
            "--adb-path", self.var_adb.get().strip() or "adb",
            "--templates", self.var_templates.get().strip() or str(BASE_DIR / "templates"),
            "--interval", self.var_interval.get().strip() or "0.2",
        ]
        dev = self.var_device.get().strip()
        if dev:
            cmd.extend(["--device", dev])
        if self.var_use_douzero.get():
            model_dir = self.var_models.get().strip()
            if model_dir:
                cmd.extend(["--douzero-dir", model_dir, "--model-mode", self.var_model_mode.get()])
        cmd.append("--auto" if self.var_mode.get() == "auto" else "--dry-run")
        if not self.var_allow_bid.get():
            cmd.append("--no-bid")
        if self.var_no_double.get():
            cmd.append("--no-double")
        if self.var_use_ocr.get():
            cmd.append("--use-ocr")
        if self.var_auto_continue.get():
            cmd.append("--auto-continue")

        yolo_dir = self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset")
        if self.var_dump_yolo.get():
            cmd.extend(["--dump-yolo", yolo_dir])
            ymax = self.var_yolo_max.get().strip()
            if ymax.isdigit() and int(ymax) > 0:
                cmd.extend(["--yolo-max", ymax])
        else:
            cmd.extend(["--dump-yolo", yolo_dir, "--hard-only"])
        if self.var_window.get().strip():
            cmd.extend(["--window", self.var_window.get().strip()])
        fz_s = self.var_freeze_sec.get().strip()
        try:
            fz_v = float(fz_s)
            if fz_v >= 0:
                cmd.extend(["--freeze-watchdog", str(fz_v)])
        except Exception:
            pass
        try:
            re_v = float(self.var_rest_every_min.get().strip() or "0")
            rd_v = float(self.var_rest_dur_min.get().strip() or "15")
            if re_v >= 0:
                cmd.extend(["--rest-every-min", str(re_v), "--rest-duration-min", str(max(1.0, rd_v))])
        except Exception:
            pass
        try:
            hw_v = int(self.var_health_warn_extra.get().strip() or "0")
            cmd.extend(["--health-warn-extra-games", str(hw_v)])
        except Exception:
            pass
        try:
            ct_v = float(self.var_bid_call_th.get().strip())
            gt_v = float(self.var_bid_grab_th.get().strip())
            cmd.extend(["--bid-call-th", str(ct_v), "--bid-grab-th", str(gt_v)])
        except Exception:
            pass
        try:
            rw_v = max(0.0, min(1.0, float(self.var_resnet_weight.get().strip() or "0.90")))
            cmd.extend(["--resnet-weight", str(rw_v)])
        except Exception:
            pass

        mode_tag = "ADP" if self.var_model_mode.get() == "adp" else "WP"
        dump_tag = "·采集中" if self.var_dump_yolo.get() else "·疑难留底"
        self._launch_subprocess(cmd, f"启动助手 ({mode_tag}{dump_tag})", "bot", f"运行中 · {mode_tag}{dump_tag}", interactive=interactive)

    def run_yolo_preview(self) -> None:
        if not YOLO_TRAIN_SCRIPT.is_file():
            messagebox.showerror("缺少脚本", f"未找到 {YOLO_TRAIN_SCRIPT}")
            return
        yolo_dir = self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset")
        cmd = [self._python_exe(), "-u", str(YOLO_TRAIN_SCRIPT), "--dataset", yolo_dir, "--preview", "20"]
        self._launch_subprocess(cmd, "生成 YOLO 标注抽检预览图", "yolo", "生成预览图中...")

    def run_yolo_train(self) -> None:
        if not YOLO_TRAIN_SCRIPT.is_file():
            messagebox.showerror("缺少脚本", f"未找到 {YOLO_TRAIN_SCRIPT}")
            return
        yolo_dir = self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset")
        tr_n, va_n, _ = _count_yolo_images(yolo_dir)
        if tr_n + va_n < 10:
            if not messagebox.askyesno("样本较少", f"当前仅有 {tr_n + va_n} 张图，确定要继续训练吗？"):
                return
        cmd = [
            self._python_exe(),
            "-u",
            str(YOLO_TRAIN_SCRIPT),
            "--dataset", yolo_dir,
            "--train",
            "--export",
            "--epochs", self.var_yolo_epochs.get().strip() or "40",
            "--batch", self.var_yolo_batch.get().strip() or "8",
            "--imgsz", self.var_yolo_imgsz.get().strip() or "640",
        ]
        if self.var_yolo_fix_labels.get():
            cmd.append("--fix-labels")
        if self.var_yolo_finetune.get():
            pt = Path(self.var_models.get().strip() or str(BASE_DIR / "models")) / "yolo" / "ddz_yolo.pt"
            if pt.is_file():
                cmd.extend(["--model", str(pt)])
        self._launch_subprocess(cmd, "启动 YOLO11n 训练与 ONNX 导出", "yolo", "YOLO 训练中...")

    def run_hard_cases_test(self) -> None:
        script = _find_tool("test_hard_cases.py")
        if not script.is_file():
            messagebox.showerror("缺少工具", f"未找到 {script}")
            return
        yolo_dir = Path(self.var_yolo_dir.get().strip() or str(BASE_DIR / "yolo_dataset"))
        models_dir = Path(self.var_models.get().strip() or str(BASE_DIR / "models"))
        cmd = [
            self._python_exe(),
            "-u",
            str(script),
            "--dir", str(yolo_dir / "hard_cases"),
            "--yolo", str(models_dir / "yolo" / "ddz_yolo.pt"),
            "--templates", self.var_templates.get().strip() or str(BASE_DIR / "templates"),
            "--vis-dir", str(yolo_dir / "hard_cases_vis"),
        ]
        self._launch_subprocess(cmd, "运行 YOLO11n 疑难集对比复测", "tool", "疑难集复测中...")

    def run_bench_ensemble(self) -> None:
        script = _find_tool("bench_ensemble.py")
        if not script.is_file():
            messagebox.showerror("缺少工具", f"未找到 {script}")
            return
        cmd = [
            self._python_exe(),
            "-u",
            str(script),
            "--models", self.var_models.get().strip() or str(BASE_DIR / "models"),
            "--pairs", "500",
        ]
        self._launch_subprocess(cmd, "双模型集成权重复式评测 (1000局)", "tool", "模型评测中...")

    def run_bench_bid(self) -> None:
        script = _find_tool("bench_bid.py")
        if not script.is_file():
            messagebox.showerror("缺少工具", f"未找到 {script}")
            return
        cmd = [
            self._python_exe(),
            "-u",
            str(script),
            "--models", self.var_models.get().strip() or str(BASE_DIR / "models"),
            "--deals", "500",
        ]
        self._launch_subprocess(cmd, "叫/抢地主阈值反事实模拟 (1500局)", "tool", "叫牌模拟中...")

    def _fill_mumu_window(self) -> None:
        self.var_window.set("MuMu")
        self._save_config()
        self._append_log("[极速抓图] 已填入窗口关键词 MuMu（20~30ms 原生抓图，窗口最小化时自动回退 ADB）。\n")

    def run_fast_cap_test(self) -> None:
        script = _find_tool("test_fast_capture.py")
        if not script.is_file():
            messagebox.showerror("缺少工具", f"未找到 {script}")
            return
        win_kw = self.var_window.get().strip() or "MuMu"
        cmd = [
            self._python_exe(), "-u", str(script),
            "--window", win_kw,
            "--device", self.var_device.get().strip() or "127.0.0.1:16384",
            "--adb", self.var_adb.get().strip() or _find_default_adb(),
        ]
        self._launch_subprocess(cmd, f"原生极速抓图测速与对齐自检 ({win_kw})", "tool", "抓图自检中...")

    def run_review_upsets(self) -> None:
        script = _find_tool("review_upsets.py")
        if not script.is_file():
            messagebox.showerror("缺少工具", f"未找到 {script}")
            return
        cmd = [self._python_exe(), "-u", str(script), "--last", "10"]
        self._launch_subprocess(cmd, "翻车错题本一键复盘", "tool", "错题复盘中...")

    def run_bench_endgame(self) -> None:
        script = _find_tool("bench_endgame.py")
        if not script.is_file():
            messagebox.showerror("缺少工具", f"未找到 {script}")
            return
        cmd = [self._python_exe(), "-u", str(script), "--cases", "30", "--budget", "900"]
        self._launch_subprocess(cmd, "45-bit Alpha-Beta 残局精算压测 (30局)", "tool", "残局压测中...")

    def stop_proc(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=1)
                except Exception:
                    pass
        self._on_proc_exited(0, manual=True)

    def _on_proc_exited(self, code: int | None, manual: bool = False) -> None:
        kind = self.proc_kind
        self.proc = None
        if manual:
            self._set_running_ui(False, "已手动停止", C_MUTED)
            self._append_log("=== 已手动停止运行 ===\n\n")
        elif code == 0:
            msg = "任务完成" if kind in ("yolo", "tool") else "程序正常退出"
            self._set_running_ui(False, msg, C_GREEN)
            self._append_log(f"=== {msg} ===\n\n")
        elif code == 2:
            self._set_running_ui(False, "已故障熔断暂停", C_RED)
            self._append_log("=== 已触发故障熔断并安全暂停 ===\n\n")
            if self.var_push_on_error.get():
                tail = "".join(x[0] for x in self.log_buffer[-6:])
                self._trigger_push_async("斗地主助手已触发故障熔断", tail[-300:], verbose=False)
        else:
            self._set_running_ui(False, f"异常退出 ({code})", C_RED)
            self._append_log(f"=== 程序已退出 (退出码 {code}) ===\n\n")
            if self.var_push_on_error.get():
                tail = "".join(x[0] for x in self.log_buffer[-6:])
                self._trigger_push_async(f"斗地主助手异常退出 ({code})", tail[-300:], verbose=False)
        self._close_log_file()

    def _on_close(self) -> None:
        self._save_config()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=1)
                except Exception:
                    pass
        self._stop_web_server()
        self._close_log_file()
        for _pool in (self._io_pool, self._push_pool):
            try:
                _pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    DDZLauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()