# KNEO Pi 邊緣運算跌倒偵測與 LINE 求救系統

本專案為邊緣運算課程期末專題，使用 **KNEO Pi（內建 Kneron KL730 NPU）** 搭配 USB 攝影機，在邊緣端即時執行全身 17 關鍵點姿態估計（`YOLOv8n-pose`），並於板端 ARM CPU 進行多特徵跌倒判別、15 秒防誤報倒數與 LINE Messaging API 求救通知。

---

## 核心特色

- **全邊緣端即時推論（保護隱私）**：影像全程於 KNEO Pi 本地端執行，不需上傳原始影片至雲端；KL730 NPU 實測端對端推論平均 **`49.6 ms`（`20.1 FPS`）**，100% 網路層於 NPU 執行（0 層退回 CPU）。
- **多特徵跌倒偵測與雙路徑觸發**：結合軀幹傾角、包圍盒寬高比、高度壓縮比與重心垂直驟降速度，同時具備「動態急跌（1.2 秒）」與「靜態倒地保護（2.0 秒）」雙路徑，搭配目標中心鎖定避免背景路人干擾。
- **15 秒互動式防誤報緩衝（舉手／起身取消）**：確認跌倒後啟動 15 秒求救倒數；期間若當事人**舉手維持 1.8 秒（抗單幀閃爍）**或**自行起身維持 1.5 秒**即自動取消求救；若倒數期間被遮擋則持續倒數不中斷。
- **免安裝筆電網頁 Demo 儀表板**：KNEO Pi 內建零 Flask 依賴之 HTTP 伺服器（綁定 `0.0.0.0`，換網路 IP 變動自動顯示新網址），筆電開瀏覽器即可觀看即時骨架串流（MJPEG）、大型 15 秒倒數條，並於觸發跌倒時自動播放 `Alarm10.wav` 與中文語音倒數。
- **LINE Messaging API 推播與冷卻保護**：採用 `X-Line-Retry-Key` 防重複送出、背景非同步推播不阻塞攝影機、內建 `--dry-run` 測試模式與冷卻期（預設 60 秒）節省免費帳號額度。

---

## 實測與驗證數據

| 驗證項目 | 實測結果 |
|---|---|
| 切尾 ONNX vs 原始 ONNX 浮點等價驗證 | 邊界框誤差 `≤ 0.0001 px`、**17 關鍵點誤差 `0.0000 px`** |
| KL730 Toolchain（`v0.25.0`）編譯評估 | `cpu_node: N/A`（0 層退回 CPU）、純 NPU 理論 `2.95 ms / 339.17 FPS` |
| KNEO Pi 實機端對端推論（含前處理、USB、NPU、CPU 解碼） | 平均 **`49.6 ms`（`20.1 FPS`）**，區間 `47.5～55.8 ms` |
| 自動化單元與整合測試（`pytest`） | **20 / 20 全數通過**（涵蓋姿態解碼、跌倒狀態機、LINE 推播、網頁端點） |

---

## 快速開始（Quick Start）

### 1. 本機開發與測試（Docker）
```powershell
docker build -t fall-guard-dev -f Dockerfile.dev .
docker run --rm -v "${PWD}:/data" -w /data fall-guard-dev pytest -v
```

### 2. 匯出、裁切並編譯 KL730 NEF 模型
```powershell
# 1) 匯出與裁切 YOLOv8n-pose (320x320, opset=11)
docker run --rm -v "${PWD}:/data" -w /data fall-guard-dev python npu/export_pose_onnx.py --imgsz 320 --opset 11
docker run --rm -v "${PWD}:/data" -w /data fall-guard-dev python npu/cut_yolov8_pose.py models/yolov8n_pose_320.onnx npu/yolov8n_pose_320_cut.onnx

# 2) 放入 10~100 張自行拍攝之校正圖至 calib/（不進 Git），執行 INT8 量化與編譯
docker run --rm -v "${PWD}:/data" -w /data kneron/toolchain:v0.25.0 bash -c \
  'export PATH=/workspace/miniconda/envs/onnx1.13/bin:$PATH; python npu/compile_pose_nef.py --imgsz 320'
```

### 3. KNEO Pi 板端設定與啟動
```bash
# 準備設定檔（填入自己的 LINE Messaging API 憑證；.env 不會進 Git）
cp config.example.yaml config.yaml
cp .env.example .env
chmod 600 .env

# 建立板端虛擬環境（沿用系統 OpenCV、NumPy 與 Kneron PLUS kp，切勿執行 pacman -Syu）
bash deploy/setup_pi.sh

# Dry-Run 測試模式（不消耗 LINE 免費額度，開瀏覽器看 http://<KNEO_PI_IP>:8080/）
.venv/bin/python -m fall_guard --dry-run --stream 8080

# 正式運作模式（啟用 LINE Messaging API 求救與冷卻期）
.venv/bin/python -m fall_guard --stream 8080
```

---

## 專案目錄與技術文件

```text
.
├── README.md
├── .env.example / config.example.yaml   # 設定範本（不含真實金鑰）
├── Dockerfile.dev                       # PC 端開發與測試容器
├── assets/Alarm10.wav                   # 跌倒警示音檔
├── docs/                                # 完整系統設計與部署文件
│   ├── DEVELOPMENT_PLAN.md              # 開發計畫、里程碑與驗收表
│   ├── ARCHITECTURE.md                  # 系統架構、HTTP/LINE 協定與資安規範
│   ├── FALL_ALGORITHM.md                # 17 關鍵點解碼與跌倒／取消演算法
│   └── MODEL_AND_DEPLOY.md              # YOLOv8n-pose 轉 NEF 與板端部署指南
├── npu/                                 # 模型匯出、9 頭裁切、校正抽幀與 NEF 編譯腳本
├── fall_guard/                          # 主程式套件（NPU/CPU 推論、狀態機、網頁、LINE）
├── deploy/                              # KNEO Pi 初始化與 PC 部署腳本
├── tools/                               # LINE 單次連線測試工具
└── tests/                               # 20 項 pytest 單元與整合測試
```

---

## 資安與隱私聲明

> [!CAUTION]
> 1. **零金鑰提交**：本儲存庫不含任何 `LINE_CHANNEL_ACCESS_TOKEN`、`LINE_TO`、`IMGBB_API_KEY` 或板端密碼；所有憑證皆隔離於被 `.gitignore` 排除的本機 `.env`。
> 2. **零未授權影像**：校正集 `calib/`、預覽截圖 `snapshots/`、權重與 `.nef` 皆已由 `.gitignore` 排除，不上傳至 GitHub。
> 3. **區網限用**：即時監控網頁（預設 Port `8080`）無密碼驗證，請僅於信任的區域網路或個人熱點內使用。

---

## AI 工具使用說明

本專案於開發過程中搭配 AI 助理工具（Antigravity）協助以下工作，最終所有系統設計、板端實測、參數調校與 Demo 驗收皆由作者完成與驗證：
- 系統架構討論與開發文件撰寫整理
- `YOLOv8n-pose` 切尾腳本、CPU 後處理、跌倒狀態機、網頁儀表板與 `pytest` 單元測試程式輔助撰寫與除錯
- KNEO Pi 實機環境排錯（如系統預裝套件相容性與工具鏈設定）

---

## 參考資料

- [Ultralytics YOLOv8 Pose](https://docs.ultralytics.com/tasks/pose/)
- [Kneron KNEO Pi Documentation](https://kneron.github.io/kneopi-documentation/)
- [LINE Messaging API Reference](https://developers.line.biz/en/reference/messaging-api/)
- [kneo-roi-line-alert](https://github.com/kobocawaee/kneo-roi-line-alert)（課程參考範例架構：KL730 切模型流程、LINE Messaging API 推播與 USB 攝影機自動偵測）
