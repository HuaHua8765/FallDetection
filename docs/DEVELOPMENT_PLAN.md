# 專案開發計畫與執行步驟（DEVELOPMENT_PLAN）

本文件規劃「KNEO Pi 邊緣運算跌倒偵測與 LINE 求救系統」從環境準備、模型轉檔、演算法實作、板端部署到現場 Demo 驗收的完整執行步驟。

---

## 1. 專案目標與核心需求

1. **邊緣端即時關鍵點推論**：將 `YOLOv8n-pose` 轉換並量化為 KL730 可執行的 `.nef` 模型，部署至 KNEO Pi NPU 執行。
2. **CPU 端跌倒與取消演算法**：依據連續影格的 17 個全身關鍵點變化判別跌倒；跌倒成立後啟動 **15 秒倒數**，期間偵測到**舉手維持 1.5～2 秒**或**自行起身站立**即取消求救。
3. **LINE Messaging API 求救通知**：倒數滿 15 秒未取消時自動推播求救訊息，並具備**冷卻時間（Cooldown）**與 `--dry-run` 測試模式。
4. **筆電即時監控與聲音警報**：KNEO Pi 全程串流標註後的辨識畫面至筆電瀏覽器；進入跌倒倒數時，筆電自動播放 `Alarm10.wav` 並以語音播報提示與倒數。
5. **資安與隱私合規**：所有 API 金鑰與未經授權的影像檔案均嚴格隔離於 GitHub 與報告之外。

---

## 2. 預計專案目錄藍圖（`Code/`）

為避免與 `example/` 內的範例校正圖、大檔權重或舊專案混雜，正式專案開發與 GitHub 推送皆以 `Code/` 為根目錄：

```text
Code/
├── README.md                     # 專案首頁與文件導覽
├── .gitignore                    # 排除 .env、config.yaml、模型大檔、calib/、snapshots/
├── .env.example                  # 環境變數範本（不含真實金鑰）
├── config.example.yaml           # 系統與演算法參數範本
├── requirements.txt              # 板端與基本執行相依套件
├── requirements-dev.txt          # PC 端開發、匯出模型與 pytest 相依套件
├── assets/
│   └── Alarm10.wav               # 跌倒警報音檔（從 example/Alarm10.wav 複製）
├── docs/
│   ├── DEVELOPMENT_PLAN.md       # 本文件：開發階段與驗收清單
│   ├── ARCHITECTURE.md           # 系統架構、API 協定與資安隱私規範
│   ├── FALL_ALGORITHM.md         # 跌倒偵測與舉手取消演算法規格
│   └── MODEL_AND_DEPLOY.md       # YOLOv8n-pose 轉 NEF 與 KNEO Pi 部署手冊
├── npu/
│   ├── export_pose_onnx.py       # 匯出 YOLOv8n-pose ONNX（opset=11/12）
│   ├── cut_yolov8_pose.py        # 裁切 NPU 不支援之後處理層（保留 9 個原始 Head 輸出）
│   ├── capture_calib.py          # 在板端或 PC 拍攝場地校正圖（不入 Git）
│   └── compile_pose_nef.py       # 於 kneron/toolchain:v0.25.0 內量化編譯成 pose_730.nef
├── fall_guard/                   # 主程式套件
│   ├── __init__.py
│   ├── __main__.py               # CLI 入口：python -m fall_guard
│   ├── app.py                    # 主迴圈：攝影機 -> NPU/CPU 推論 -> 狀態機 -> 串流/LINE
│   ├── camera.py                 # 攝影機開啟與自動重連（沿用 example/camera.py）
│   ├── config.py                 # YAML + .env 載入與驗證
│   ├── pose_post.py              # YOLOv8n-pose 切尾輸出之 CPU 解碼 + NMS
│   ├── detector.py               # 偵測器介面（kneron_nef / cut_onnx 雙後端）
│   ├── fall_logic.py             # 多特徵跌倒判別、舉手／起身偵測、15 秒狀態機與冷卻
│   ├── visualizer.py             # 繪製 17 關鍵點骨架、狀態橫幅與倒數視覺疊圖
│   ├── notifier.py               # LINE Messaging API 推播（比照 example/notifier.py）
│   └── web_server.py             # HTTP 伺服器：儀表板網頁、/stream、/api/status、音檔
├── deploy/
│   └── setup_pi.sh               # KNEO Pi 一鍵環境初始化（沿用系統 OpenCV 與 kp）
├── tools/
│   └── send_test_message.py      # 獨立測試 LINE Messaging API 推播工具
├── tests/
│   ├── test_pose_post.py         # 姿態解碼單元測試
│   ├── test_fall_logic.py        # 跌倒、舉手取消、起身取消、冷卻、遮擋狀態機測試
│   └── test_notifier.py          # LINE 推播與 dry-run 模擬測試（不消耗額度）
├── models/                       # （不入 Git）放置 pose_730.nef、kp_firmware.tar、*.onnx
├── calib/                        # （不入 Git）校正集圖片
└── snapshots/                    # （不入 Git）本機跌倒紀錄截圖
```

---

## 3. 分階段執行步驟與驗收標準

### Phase 0：專案初始化與規劃文件確認（目前階段）
- **任務**：
  1. 確立系統架構、模型路線（`YOLOv8n-pose`）、筆電網頁儀表板與演算法規格。
  2. 完成 `docs/` 下四份 `.md` 文件與專案 `README.md`。
  3. 建立 `.gitignore`、`.env.example`、`config.example.yaml` 與基本目錄結構。
- **驗收標準**：文件與規格經審閱確認，團隊／開發者對每一階段介面與參數達成共識。

---

### Phase 1：模型匯出、裁切與 KL730 NEF 編譯（PC + Docker）
- **任務**：
  1. 在 PC 建立開發環境（`ultralytics`, `onnx`, `onnxruntime`），下載 `yolov8n-pose.pt` 並匯出固定輸入尺寸的 ONNX（建議先以 `320×320` 建立基準，視準確度可再測 `416×416`）。
  2. 撰寫 `npu/cut_yolov8_pose.py`，保留 3 個尺度的 `box (cv2)`、`cls (cv3)`、`kpt (cv4)` 共 9 個原始卷積輸出，裁除 DFL Softmax、Sigmoid 與張量重排後處理。
  3. 撰寫 `fall_guard/pose_post.py`，於 PC 端以 `onnxruntime` / OpenCV DNN 驗證「原始 ONNX」與「切尾 ONNX + CPU 解碼」的骨架座標完全一致。
  4. 拍攝約 80～100 張實際測試環境的校正圖（涵蓋站立、彎腰、坐姿、躺地、舉手、空景；僅由本人入鏡，不進 Git）。
  5. 啟動 Docker `kneron/toolchain:v0.25.0` 執行 `npu/compile_pose_nef.py`，完成量化分析（BIE）與編譯（`pose_730.nef`），並用模擬器比對浮點 vs 量化後的關鍵點分數與座標偏差。
- **驗收標準**：
  - `km.evaluate()` 顯示主體卷積層全數於 NPU 執行（無異常 CPU fallback）。
  - 量化模擬器輸出的關鍵點誤差在可接受範圍內（人體骨架位置正確、關鍵點信心度無嚴重崩跌）。

---

### Phase 2：跌倒偵測與 15 秒狀態機開發（PC 離線驗證）
- **任務**：
  1. 實作 `fall_guard/detector.py` 的 `cut_onnx` 後端，讓筆電無須連接 KNEO Pi 也能使用相同前／後處理進行演算法開發。
  2. 實作 `fall_guard/fall_logic.py`：
     - 軀幹傾角、質心／髖部垂直下降速度、包圍盒寬高比與低位高度判斷。
     - 跌倒持續防抖（避免瞬時誤判）與 15 秒倒數狀態機。
     - **舉手取消**（單手或雙手手腕高於肩／頭部並持續 `1.5～2.0` 秒）與**起身取消**（恢復直立姿態持續 `1.5～2.0` 秒）。
     - 關鍵點短暫遺失寬限期（Grace Period）與冷卻期（Cooldown）。
  3. 撰寫 `tests/test_fall_logic.py`，以合成關鍵點軌跡覆蓋所有邊界情境（慢坐、彎腰撿物、快速跌倒、跌倒舉手、跌倒起身、跌倒 15 秒未動作、冷卻中再次倒地、短暫遮擋）。
  4. 用筆電攝影機或預錄測試影片進行實際調參。
- **驗收標準**：
  - `pytest` 全部通過。
  - 實測日常動作（走路、坐椅子、彎腰）誤報率極低，刻意模擬倒地可穩定觸發倒數，舉手／起身可在 2 秒內取消。

---

### Phase 3：KNEO Pi 板端 NPU 部署與效能實測
- **前置原則**：**未經確認不更動 KNEO Pi 內任何既有檔案**；所有部署一律先確認當下 `KNEO_PI_IP`（支援手動設定），並獨立放置於 `~/kneo-fall-guard`。
- **任務**：
  1. 確認板端當前 IP 後，將專案程式碼、`models/pose_730.nef` 與 `example/kp_firmware.tar` 複製到 KNEO Pi 獨立目錄 `~/kneo-fall-guard`。
  2. 執行 `bash deploy/setup_pi.sh` 建立 `--system-site-packages` 虛擬環境（保留板子預裝的 `kp` 與系統 `cv2`，**絕不執行 `pacman -Syu`**）。
  3. 實作並驗證 `KneronNpuBackend`（沿用 `example/kneo-line-bidirectional/.../npu_detector.py` 的向量化 `_NpuInputConverter` 與 `generic_data_inference_send/receive`）。
  4. 量測並記錄以下效能指標（作為期末報告數據）：
     - 單張影格耗時：前處理 / NPU 推論 / CPU 姿態解碼 / 跌倒演算法 / 總 FPS。
     - 對照組：板端 CPU 跑 `cut_onnx` vs KL730 NPU 跑 `kneron_nef` 的推論加速比。
- **驗收標準**：
  - KNEO Pi 連續運作 15 分鐘無記憶體洩漏、無 NPU 超時當機。
  - 整體即時推論維持順暢（目標 NPU 單幀推論 `< 80 ms`，系統達 `10～15+ FPS`）。

---

### Phase 4：筆電網頁 Demo 儀表板與語音／音效整合
- **任務**：
  1. 實作 `fall_guard/web_server.py`（基於 Python 標準函式庫 `ThreadingHTTPServer`，比照 `example/app.py` 與 `stream.py`）：
     - `GET /`：Demo 儀表板網頁（左／主畫面為 MJPEG 骨架串流，側欄／上方為大型狀態燈號、15 秒倒數進度條、偵測數據、冷卻倒數與事件日誌）。
     - `GET /stream`：MJPEG 即時辨識畫面串流。
     - `GET /api/status`：JSON 即時狀態（供前端每 200～250ms 輪詢或透過 SSE 推送）。
     - `GET /audio/Alarm10.wav`：提供指定警報音檔。
  2. 實作前端音效與語音提示控制：
     - 提供明顯的「啟用音效與語音」初始化按鈕（符合 Chrome/Edge 瀏覽器自動播放安全政策）。
     - 狀態切換至 `COUNTDOWN` 時：立即播放 `Alarm10.wav`，並透過瀏覽器 `window.speechSynthesis`（`zh-TW`）播報「發現跌倒，15 秒後將自動發送求救訊息，若無大礙請舉手或起身取消」，並於關鍵秒數（如 10、5、3、2、1）語音倒數。
     - 狀態切換至 `CANCELLED` 時：立即停止音效與語音，播報「已取消求救」。
     - 狀態切換至 `ALERT_SENT` 時：提示「已發送 LINE 求救訊息」。
- **驗收標準**：筆電瀏覽器連線 `http://<KNEO_Pi_IP>:8080/`，畫面流暢無明顯延遲，跌倒時音效、語音與 15 秒倒數同步精準觸發與停止。

---

### Phase 5：LINE Messaging API 整合與端對端情境驗收
- **任務**：
  1. 比照 `example/kneo-line-bidirectional/.../notifier.py` 實作 `LineMessagingNotifier`、`DryRunNotifier`、`AsyncNotifier`（與可選的 `ImgbbUploader`）。
  2. 於板端建立 `.env`（`chmod 600 .env`），以 `tools/send_test_message.py` 驗證 LINE 推播。
  3. 先以 `--dry-run` 跑完全部情境，再切換正式模式執行完整端對端驗收：

| 驗收情境 | 操作流程 | 預期結果 |
|---|---|---|
| 情境 1：正常活動 | 鏡頭前走動、彎腰撿物、坐椅子 | 維持 `NORMAL`，無警報、無 LINE 訊息 |
| 情境 2：跌倒後舉手取消 | 倒地維持 >1.5 秒觸發倒數 → 5 秒內舉手維持 2 秒 | 筆電播 `Alarm10.wav` 與語音倒數 → 偵測舉手後立即停止警報，狀態顯示「已取消」，**不發 LINE** |
| 情境 3：跌倒後起身取消 | 倒地觸發倒數 → 自行站起來維持 2 秒 | 立即停止警報與倒數，**不發 LINE** |
| 情境 4：跌倒 15 秒未回應 | 倒地不動滿 15 秒 | 倒數歸零 → KNEO Pi 自動發送 LINE 求救訊息（手機即時收到）→ 進入 `COOLDOWN` |
| 情境 5：冷卻期防洗版 | 維持倒地於冷卻期間（如 60 秒內） | 狀態顯示 `COOLDOWN (剩餘 Xs)`，**不重複發送 LINE** |
| 情境 6：網路異常容錯 | 故意拔線／斷網後觸發 15 秒求救 | 背景執行緒記錄重試失敗日誌，**攝影機畫面與偵測主迴圈不卡頓、不崩潰** |

---

### Phase 6：資安隱私稽核、GitHub 整理與期末報告／Demo 彩排
- **任務**：
  1. **資安隱私稽核**：檢查 `git status` 與 `git diff` 確認無 `.env`、無任何 Token／API Key、無 `calib/` 或 `snapshots/` 影像檔案進入版控。
  2. **Demo 備援準備**：確認 KNEO Pi 固定 IP／手機熱點連線穩定；預錄一段完整實測影片以防現場光線或網路異常。
  3. **報告數據整理**：彙整系統架構圖、CPU vs KL730 NPU 推論耗時比較表、演算法關鍵參數與測試情境混淆矩陣。

---

## 4. 風險評估與緩解對策

| 潛在風險 | 影響程度 | 緩解對策 |
|---|---|---|
| `320×320` 輸入下遠距離手腕關鍵點較不穩 | 中 | 優先測試 `320×320`（高速），若 3 公尺以上手腕關鍵點信心度偏低，可切換為 `416×416` 重新編譯 NEF 並比較 FPS |
| 現場 Demo 場地光線與校正環境差異大 | 中 | 校正集涵蓋明暗與不同角度；`config.yaml` 保留可現場微調的關鍵點信心度與跌倒門檻 |
| 瀏覽器阻擋未互動前自動播放音效 | 高 | 網頁頂部設計醒目的「點此啟用警報音效」按鈕，進入 Demo 前先點一次並提供「測試音效」按鈕 |
| 場地 Wi-Fi 封鎖裝置互連（AP Isolation） | 高 | 準備筆電／手機個人熱點或短網路線（Ethernet 直連）作為 KNEO Pi ↔ 筆電備援連線方式 |
| 測試過程中消耗過多 LINE 免費推播額度 | 中 | 開發與調參全程強制使用 `--dry-run`；正式測試設定 `cooldown_sec: 60` 以上 |
