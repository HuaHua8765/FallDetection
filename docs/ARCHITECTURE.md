# 系統架構、通訊與資安隱私規範（ARCHITECTURE）

本文件定義 KNEO Pi 跌倒偵測系統的軟硬體分工、多執行緒管線、KNEO Pi 與筆電瀏覽器的通訊介面、LINE Messaging API 整合規格，以及 GitHub 與報告必須遵守的資安隱私規範。

---

## 1. 系統總覽架構

本系統採用**「邊緣端全權推論與決策＋筆電瀏覽器輕量展示與播音」**架構：所有影像辨識、跌倒判別、倒數計時與 LINE 通知皆在 KNEO Pi 本地完成，即使筆電斷線，板端仍可獨立運作並發出求救；筆電則透過區域網路瀏覽器提供高可視性的 Demo 介面與聲音警示。

```mermaid
flowchart LR
    CAM["USB Webcam"] --> CAP["攝影機擷取執行緒\n(OpenCV V4L2)"]
    CAP -->|"最新影格 (丟棄舊影格)"| DET["推論與判別執行緒"]

    subgraph KNEO["KNEO Pi (Arch Linux ARM + KL730 NPU)"]
        CAP
        subgraph DET["偵測與決策管線"]
            NPU["KL730 NPU\nYOLOv8n-pose (NEF)"] --> POST["ARM CPU 後處理\nDFL + 17 關鍵點解碼 + NMS"]
            POST --> FSM["ARM CPU 跌倒狀態機\n跌倒判別 / 15s 倒數 / 舉手與起身取消 / 冷卻"]
        end
        FSM -->|"倒數歸零觸發"| LINEQ["AsyncNotifier\n背景推播執行緒"]
        FSM -->|"即時狀態 JSON"| HTTP["ThreadingHTTPServer\n(Port 8080, LAN)"]
        CAP --> VIS["Visualizer\n骨架與狀態疊圖"]
        FSM --> VIS
        VIS -->|"MJPEG"| HTTP
        WAV["assets/Alarm10.wav"] --> HTTP
    end

    LINEQ -->|"HTTPS Push\n(X-Line-Retry-Key)"| LINEAPI["LINE Messaging API"]
    LINEQ -.->|"選配 attach_image=true"| IMGBB["imgbb 圖床\n(可設自動過期)"]
    LINEAPI --> PHONE["受通知者手機 LINE"]

    HTTP -->|"/ + /stream + /api/status + /audio"| BROWSER["筆電瀏覽器 Demo 儀表板\n即時畫面 + 15s 大倒數 + Alarm10.wav + 語音"]
```

---

## 2. 運算分工與多執行緒設計

參考課程範例 `kneo-roi-line-alert`（`kneo_alert/app.py`）的非阻塞架構，KNEO Pi 主程式為**單一 Python 程序、四條分工執行緒**，確保網路延遲或瀏覽器連線絕不拖慢推論：

| 執行緒 | 負責工作 | 設計重點 |
|---|---|---|
| **1. Main / Camera Thread** | 從 USB Webcam 持續讀取最新畫面、繪製最新推論結果並送交 `MjpegServer` | 沿用 `camera.py` 的 `auto` 自動偵測（跳過 KNEO Pi 內建輸出節點 `vpl_voc`）與斷線自動重連機制 |
| **2. Detection & Logic Thread** | 執行前處理 → KL730 NPU 推論 → CPU 姿態解碼 → 跌倒狀態機更新 | 僅取**最新一張待處理影格**（自動丟棄積壓舊幀），確保辨識即時性與低延遲；支援影片檔同步模式（`sync`）供離線重現測試 |
| **3. Web / MJPEG Server Thread** | 內建 `ThreadingHTTPServer` 服務網頁、MJPEG 串流、狀態 JSON 與音檔 | 僅在至少有一個瀏覽器觀看 `/stream` 時才進行 JPEG 壓縮，沒人看時零額外編碼負擔 |
| **4. AsyncNotifier Thread** | 從 `queue.Queue` 取出求救事件，非同步執行（選配）圖床上傳與 LINE Push | 網路逾時或重試完全在背景進行，絕不阻塞攝影機或狀態機 |

---

## 3. KNEO Pi ↔ 筆電瀏覽器通訊協定

KNEO Pi 啟動內建 HTTP 伺服器（預設監聽 `0.0.0.0:8080`，僅限區網存取），不需安裝 Flask，僅使用 Python 標準函式庫 `http.server.ThreadingHTTPServer`（參考課程範例 `app.py` 與 `stream.py`）。

> **動態 IP 支援機制**：由於教室 Wi-Fi、手機熱點或區網 DHCP 可能導致 `KNEO_PI_IP` 變動：
> - **板端**：伺服器固定綁定 `0.0.0.0:<port>`（支援 `--host` 與 `--port` 參數），啟動時自動偵測並列印板子當前的區域網路 IP（如 `http://<目前板端IP>:8080/`），不綁死單一 IP。
> - **PC 端部署與連線**：透過本機 `.env`（`KNEO_PI_IP`、`KNEO_PI_USER`，已列於 `.gitignore`）或執行腳本時手動傳入參數（如 `-PiIp <IP>`），完全不將 IP 或帳號密碼寫死在程式碼與 GitHub 中。

### 3.1 HTTP 端點設計

| Method & Path | Content-Type | 功能說明 |
|---|---|---|
| `GET /` | `text/html; charset=utf-8` | 筆電 Demo 儀表板主頁（含畫面、狀態卡片、15 秒倒數條、音效開關與事件記錄） |
| `GET /stream` | `multipart/x-mixed-replace; boundary=frame` | 即時 MJPEG 影像串流（含 17 關鍵點骨架、軀幹角線、偵測框與左上角狀態資訊） |
| `GET /api/status` | `application/json` | 即時系統狀態（前端每 200 ms 輪詢一次，低頻寬且斷線自動恢復） |
| `GET /audio/Alarm10.wav` | `audio/wav` | 提供 `assets/Alarm10.wav` 警報音檔供瀏覽器快取與播放 |
| `POST /api/reset`（選配，Demo 輔助） | `application/json` | 供 Demo 現場手動重置冷卻期，方便連續展示不同情境 |

### 3.2 `/api/status` JSON 格式規範

```json
{
  "state": "COUNTDOWN",
  "event_id": 3,
  "countdown_total_sec": 15.0,
  "countdown_remaining_sec": 11.4,
  "cancel_progress_sec": 0.0,
  "cancel_reason": null,
  "cooldown_remaining_sec": 0.0,
  "person_detected": true,
  "metrics": {
    "torso_angle_deg": 78.5,
    "aspect_ratio": 1.62,
    "drop_speed_norm": 1.35,
    "hand_raised": false
  },
  "fps": 14.2,
  "infer_ms": 58.4,
  "backend": "kneron_nef",
  "dry_run": false,
  "last_alert_time": null,
  "recent_events": [
    { "time": "14:22:05", "type": "FALL_DETECTED", "message": "偵測到跌倒，開始 15 秒倒數" }
  ]
}
```

> **狀態值（`state`）定義**：
> - `NORMAL`：正常監控中
> - `SUSPECTED_FALL`：疑似跌倒防抖確認中（約 1.0～1.5 秒，尚未響警報）
> - `COUNTDOWN`：確認跌倒，15 秒求救倒數中（**筆電觸發播音與語音**）
> - `CANCELLED`：偵測到舉手或自行起身，已取消求救（短暫顯示提示約 3 秒後回 `NORMAL`）
> - `ALERT_SENT`：倒數歸零已送出 LINE 求救（隨即轉入 `COOLDOWN`）
> - `COOLDOWN`：求救後冷卻期（顯示剩餘冷卻秒數，避免重複發送 LINE）

### 3.3 筆電端音效與語音提示流程

由於現代瀏覽器（Chrome / Edge）禁止網頁在未經使用者點擊前自動播放音訊，前端儀表板設計如下：

1. **初始化按鈕**：網頁開啟時於頂部顯示醒目按鈕「🔊 點此啟用警報音效與語音」，點擊後解鎖 `Audio` 物件與 `speechSynthesis`，並可提供「測試音效」按鈕於 Demo 前確認筆電喇叭音量。
2. **觸發播音（`state` 由非 `COUNTDOWN` 進入 `COUNTDOWN`，或 `event_id` 變更）**：
   - 立即從頭播放 `Alarm10.wav`（可設定於倒數開始播放一次，或每 5 秒重播一次提示音）。
   - 同時呼叫瀏覽器內建 `window.speechSynthesis`（`lang = "zh-TW"`）播報：**「發現跌倒，15 秒後將自動發送求救訊息，若無礙請舉手或起身取消」**。
   - 剩餘秒數抵達 `10、5、4、3、2、1` 時，搭配簡短語音倒數與畫面全螢幕紅色閃爍警示框。
3. **取消／結束播音**：
   - 當 `state` 切換為 `CANCELLED`：立即暫停 `Alarm10.wav` 與清空語音佇列，播報**「已偵測到回應，取消求救」**，畫面切換為綠色安全提示。
   - 當 `state` 切換為 `ALERT_SENT` / `COOLDOWN`：停止警報音，播報**「已透過 LINE 發送求救通知」**，畫面顯示送出時間與冷卻倒數。

---

## 4. LINE Messaging API 整合規格

比照課程範例 `kneo-roi-line-alert`（`kneo_alert/notifier.py`）的單向推播實作（LINE Notify 已於 2025/3/31 停止服務，本專案全面採用 **LINE Messaging API**）：

### 4.1 API 呼叫細節
- **端點**：`POST https://api.line.me/v2/bot/message/push`
- **標頭**：
  - `Authorization: Bearer <LINE_CHANNEL_ACCESS_TOKEN>`
  - `Content-Type: application/json`
  - `X-Line-Retry-Key: <UUIDv4>`（每次通知固定一組 UUID，重試時 LINE 伺服器自動防重複送出）
- **重試策略**：最多重試 3 次（指數退避 `1s → 2s`）；遇到 `409 Conflict` 視為已送達；遇到其他 `4xx`（非 `429`）立即停止重試並記錄錯誤，避免無效請求。
- **測試安全機制**：支援 `--dry-run` 參數，開啟時改由 `DryRunNotifier` 僅輸出日誌、不發真實 HTTP 請求且不上傳圖床，確保開發與彩排不浪費每月免費推播額度。

### 4.2 求救訊息格式與選配截圖
- **預設文字訊息（範本於 `config.yaml` 可調）**：
  ```text
  🚨【緊急跌倒求救通知】
  偵測時間：2026-12-10 14:22:20
  事件狀態：偵測到人員跌倒且持續 15 秒未舉手／未起身
  裝置位置：KNEO Pi 監控端
  請儘速確認現場人員安全！
  ```
- **選配截圖（`alert.attach_image`）**：
  - 預設建議設為 `false`（兼顧隱私與速度）；若於個人同意之展示環境需附上跌倒瞬間骨架截圖，可設為 `true` 並於 `.env` 填入 `IMGBB_API_KEY`，透過 `ImgbbUploader` 上傳（設定短過期時間如 `expiration=3600` 秒自動刪除），與文字合併為單次 Push 送出（仍只計 1 則額度）。

### 4.3 憑證設定方式（`.env`）
比照 [.env.example](../.env.example)，本專案單向推播僅需以下環境變數（存於本機與板端 `.env`，並設 `chmod 600 .env`）：

```env
# 請勿提交真實 .env 至 GitHub 或寫入期末報告
LINE_CHANNEL_ACCESS_TOKEN=你的_channel_access_token
LINE_TO=你的_U開頭_user_id_或_C開頭_group_id
# 僅在 config.yaml 設定 alert.attach_image: true 時需要
IMGBB_API_KEY=

# PC 端部署用（可依現場網路變動隨時修改，切勿填入真實密碼或提交至 Git）
KNEO_PI_IP=192.168.x.x
KNEO_PI_USER=root
KNEO_PI_PORT=8080
```

---

## 5. 資安與隱私保護規範（強制執行清單）

為符合課程規範與基本資安原則，以下規範於開發、GitHub 公開與期末報告撰寫期間**強制遵守**：

1. **金鑰零外洩原則**：
   - `.gitignore` 必列：`.env`、`.env.*`（僅排除 `.env.example`）、`config.yaml`、`*.key`。
   - 板端 SSH 密碼與真實 `KNEO_PI_IP` 均不寫死在程式碼、腳本、GitHub 或期末報告中（部署時由 `.env` 或命令列參數手動輸入）。
   - 程式碼與日誌中**禁止印出** `LINE_CHANNEL_ACCESS_TOKEN`、`IMGBB_API_KEY` 或包含 API Key 的完整請求 URL（比照 `bidirectional.py` 做法，異常訊息不直接拋出原始 `requests` URL）。
   - 報告截圖若出現 LINE Developers Console 或終端機畫面，必須遮蔽 Channel Access Token、Channel Secret 與真實 User ID。
2. **影像隱私與肖像權原則**：
   - `.gitignore` 必列：`calib/`、`snapshots/`、`*.jpg`、`*.png`（除自行繪製之架構圖外）、`*.mp4`、`*.avi`、`models/*.nef`、`models/*.onnx`、`models/*.pt`。
   - 校正集（`calib/`）與測試影片僅能拍攝**開發者本人或經明確同意的組員**，且不推送至 GitHub。
   - 期末報告與簡報中使用之實測畫面，若背景不慎入鏡無關人員，必須事先裁切或馬賽克處理；建議於無他人的室內空間錄製 Demo。
3. **推送前自我檢查指令**：
   每次 `git commit` / `git push` 前，執行檢查確認無敏感檔案或金鑰字串：
   ```bash
   git status --short
   git grep -nE "(LINE_CHANNEL_ACCESS_TOKEN=|IMGBB_API_KEY=|Bearer [A-Za-z0-9+/=]{20,})" -- ':!.env.example' ':!docs/*'
   ```
4. **網路暴露最小化**：
   - KNEO Pi 網頁介面（Port `8080`）無登入密碼，**禁止**透過 ngrok 或路由器 Port Forwarding 暴露至網際網路，僅於教室／實驗室區網或個人手機熱點內供筆電連線 Demo。
