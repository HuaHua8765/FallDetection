# 模型轉 NEF 與 KNEO Pi 部署手冊（MODEL_AND_DEPLOY）

本文件說明如何將 `YOLOv8n-pose` 轉換為 Kneron KL730 NPU 可執行的 `.nef` 模型檔，並完整部署至 KNEO Pi（Arch Linux ARM）執行即時推論。

> 本流程延續並改良自課程範例 `kneo-roi-line-alert`（`npu/compile_nef.py` 與 `npu/cut_yolov8.py`）已實測通過的 KL730 工具鏈流程。

---

## 1. 為什麼選用 `YOLOv8n-pose` 並切掉後處理層？

1. **輕量高效**：相較 `yolov7-w6-pose.pt`（161 MB、預設 `960×960`），`yolov8n-pose.pt` 僅約 **6.5 MB**，在 KL730 NPU 上於 `320×320`（或 `416×416`）可達極低延遲與穩定即時 FPS。
2. **切尾（Head Cutting）的必要性**：
   - KL730 NPU 與 INT8 量化極擅長卷積（Conv / SiLU / Concat / Upsample），但 Ultralytics 預設匯出的 ONNX 末端包含 DFL Softmax、Sigmoid、動態錨點網格相加與張量重排，這些後處理算子在 NPU 上容易編譯失敗或量化精度大幅下降。
   - 因此我們比照範例 `cut_yolov8.py`，使用 `onnx.utils.extract_model` 在**最後三組 Head 卷積層（`cv2` / `cv3` / `cv4`）後方直接切斷**，將原始特徵圖交由 KNEO Pi ARM CPU 以 NumPy 高速解碼。

---

## 2. Step 1：匯出與裁切 `YOLOv8n-pose` ONNX（於 PC 執行）

### 2.1 安裝 PC 端匯出相依套件
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install ultralytics onnx onnxruntime opencv-python numpy
```

### 2.2 匯出固定尺寸 ONNX
建議先以 **`imgsz=320`** 建立高幀率基準（若實測遠距離手腕點位需要更高解析度，再調整為 `imgsz=416` 並同步修改 `pose_post.py` 的輸出形狀表）：

```powershell
# 匯出靜態輸入 1x3x320x320、opset=11（Kneron Toolchain 相容度最高）
yolo export model=yolov8n-pose.pt format=onnx imgsz=320 opset=11 simplify=False
```

> **注意**：匯出時先設 `simplify=False`，保留清晰的 `/model.22/cv2.*`、`/model.22/cv3.*`、`/model.22/cv4.*` 節點名稱以利裁切；後續進入 Kneron Toolchain 時會由 `ktc.onnx_optimizer.onnx2onnx_flow` 進行專屬最佳化。

### 2.3 裁切後處理層（保留 9 個原始輸出張量）
`YOLOv8n-pose` 的 `Pose` 輸出頭在 3 個尺度（`stride = 8, 16, 32`）各包含 3 個末端卷積輸出：

| 尺度 | Stride | `box` (`cv2.{i}.2/Conv`) | `cls` (`cv3.{i}.2/Conv`) | `kpt` (`cv4.{i}.2/Conv`) |
|---|---|---|---|---|
| P3 | 8 | `(1, 64, H/8, W/8)` | `(1, 1, H/8, W/8)` | `(1, 51, H/8, W/8)` |
| P4 | 16 | `(1, 64, H/16, W/16)` | `(1, 1, H/16, W/16)` | `(1, 51, H/16, W/16)` |
| P5 | 32 | `(1, 64, H/32, W/32)` | `(1, 1, H/32, W/32)` | `(1, 51, H/32, W/32)` |

以 `320×320` 為例，9 個輸出的 `(C, H, W)` 皆**彼此唯一**：
- `(64, 40, 40)`, `(1, 40, 40)`, `(51, 40, 40)`
- `(64, 20, 20)`, `(1, 20, 20)`, `(51, 20, 20)`
- `(64, 10, 10)`, `(1, 10, 10)`, `(51, 10, 10)`

> 由於 NEF 推論回傳的輸出節點順序未必與 ONNX 相同，解碼程式比照範例 `npu_detector.py` 中的 `_order_by_shape()`，直接以這 9 個唯一形狀自動對齊順序，絕不出錯。

> **節點名稱檢查**：不同版本的 `ultralytics` 其 `cv4` 最後一層可能為 `/model.22/cv4.{i}/cv4.{i}.2/Conv_output_0` 或由 `Netron` 檢視實際名稱；`npu/cut_yolov8_pose.py` 將實作自動探測或印出候選輸出層名稱的功能，確保裁切準確。

### 2.4 PC 端浮點等價性驗證
裁切完成產生 `npu/yolov8n_pose_320_cut.onnx` 後，在 PC 上分別跑：
1. Ultralytics 原始 `yolov8n-pose.pt`
2. `yolov8n_pose_320_cut.onnx` + 我們自寫的 `fall_guard/pose_post.py`

確認兩者的人物框與 17 個關鍵點座標誤差 `< 1~2 px`，再進入量化步驟。

---

## 3. Step 2：準備量化校正圖片（`calib/`）

Kneron INT8 量化極度依賴具代表性的校正集（Calibration Dataset）：
1. **數量**：建議 **80～100 張**（最低需 ≥ 10 張，上限約 100 張即可兼顧速度與精度）。
2. **場景涵蓋**（務必使用與實際 Demo 相同攝影機與角度拍攝）：
   - 站立（正面、側面、背面、遠近距離）
   - 彎腰、坐姿（避免誤報之負樣本）
   - **躺地／側臥／趴臥**（跌倒關鍵姿態）
   - **倒地舉手**（取消求救關鍵姿態）
   - 空背景（無人狀態）
3. **隱私規範**：僅由**本人或經同意之組員**拍攝，`calib/` 目錄由 `.gitignore` 嚴格排除，**絕對不可上傳至 GitHub**。
4. **前處理一致性**：校正圖片輸入 `compile_pose_nef.py` 時的前處理必須與板端 `npu_detector.py` **完全相同**：
   - RGB 通道順序
   - Letterbox 等比例縮放至 `320×320`，留白填 `(114, 114, 114)`
   - 正規化 `float32 / 255.0`，轉 NCHW `(1, 3, 320, 320)`

---

## 4. Step 3：透過 Docker 編譯 KL730 NEF 模型

### 4.1 Toolchain 版本規範
> [!IMPORTANT]
> **強烈指定使用 `kneron/toolchain:v0.25.0`**。實測指出此版本與 KNEO Pi 預裝 KL730 韌體（2.0.0）相容性最佳（`v0.33.1` 曾造成異常逾時）。

### 4.2 編譯指令（於 PC PowerShell 執行）
> **路徑注意**：Docker 掛載路徑建議使用**全英文路徑**（避免中文路徑造成工具鏈或 `scp` 異常）。

```powershell
# 進入 Code 目錄執行
docker pull kneron/toolchain:v0.25.0

docker run --rm -v "${PWD}:/data" -w /data kneron/toolchain:v0.25.0 bash -c `
  'export PATH=/workspace/miniconda/envs/onnx1.13/bin:$PATH; python npu/compile_pose_nef.py'
```

### 4.3 `compile_pose_nef.py` 執行流程
1. **ONNX 最佳化**：呼叫 `ktc.onnx_optimizer.onnx2onnx_flow(m, eliminate_tail=False)` 並輸出 `person_pose_opt.onnx`。
2. **NPU 支援度評估**：建立 `ktc.ModelConfig(model_id=32769, version="0001", platform="730", onnx_path=...)`，執行 `km.evaluate()` 確認無意外的 `cpu_node` 退回。
3. **INT8 量化分析**：以 `calib/*.jpg` 執行 `km.analysis(...)` 產生固定點模型（`.bie`）。
4. **NEF 編譯**：呼叫 `ktc.compile([km])` 產出 `npu/build/nef/pose_730.nef`，複製至 `models/pose_730.nef`。
5. **浮點 vs 量化精準度比對**：自動抽取數張校正圖，同時跑 `onnxruntime` 浮點推論與 `ktc.kneron_inference` 量化模擬，經由 `pose_post.py` 解碼後印出：
   - 人物最大信心分數（float vs npu）
   - 17 關鍵點平均像素誤差（MAE）與有效關鍵點數量比較

---

## 5. Step 4：部署至 KNEO Pi 並啟動服務

> [!CAUTION]
> **板端檔案保護原則**：KNEO Pi 上已安裝 Linux OS 並可能存有既有課程檔案。任何連線操作或上傳部署**均須先經使用者確認**，且本專案一律獨立部署於新建資料夾 `~/kneo-fall-guard`，絕不覆寫或更動板子既有檔案。

### 5.1 動態設定 KNEO Pi IP 與複製專案至板端
由於板子 IP 可能隨網路環境變動，支援以下兩種手動指定方式（**帳號密碼與真實 IP 皆不寫死在版控程式碼中**）：
- **方式 A**：在 PC 本機 `.env` 設定 `KNEO_PI_IP=<目前板端IP>` 與 `KNEO_PI_USER=root`（`.env` 不入 Git）。
- **方式 B**：執行部署指令／腳本時於命令列手動指定 IP 參數（例如 `$PI_IP = "<目前板端IP>"`）。

先將 `example/kp_firmware.tar` 與編譯好的 `pose_730.nef` 放入本機 `Code/models/`（這兩個大檔已被 `.gitignore` 忽略），經確認後再打包上傳至 KNEO Pi 獨立目錄：

```powershell
# 在 PC 的 Code/ 目錄執行（排除虛擬環境與暫存；手動填入當前板端 IP）
$PI_USER = "root"
$PI_IP   = "<目前板端IP>"

tar --exclude=.venv --exclude=snapshots --exclude=calib --exclude=__pycache__ --exclude=.pytest_cache --exclude=npu/build -czf ..\kneo_fall_guard.tgz .
scp ..\kneo_fall_guard.tgz "${PI_USER}@${PI_IP}:~/"
```

SSH 登入 KNEO Pi 解壓縮至獨立專案目錄（不影響其他既有目錄）：
```bash
ssh root@<目前板端IP>
mkdir -p ~/kneo-fall-guard
tar -xzf ~/kneo_fall_guard.tgz -C ~/kneo-fall-guard
cd ~/kneo-fall-guard
```

### 5.2 初始化板端 Python 環境
> [!WARNING]
> **切勿在 KNEO Pi（Arch Linux ARM）上執行 `pacman -Syu`**！廠商映像檔的套件庫已鎖定舊版，全系統升級可能破壞板子內建驅動與預裝的 Kneron PLUS（`kp`）。

執行 [deploy/setup_pi.sh](../deploy/setup_pi.sh)：
```bash
bash deploy/setup_pi.sh
```
腳本會自動完成：
1. 以 `python3 -m venv --system-site-packages .venv` 建立虛擬環境（直接繼承系統 OpenCV 與預裝的 `kp` 模組）。
2. 安裝輕量純 Python 相依套件（`PyYAML`、`requests`、`numpy` 等）。
3. 若尚無 `config.yaml` / `.env`，從範本複製並提醒填入 LINE 憑證。
4. 設定 `.env` 權限為 `chmod 600 .env`。
5. 自動測試 USB Webcam（跳過 KNEO Pi 內建 `vpl_voc` 輸出裝置）與 KL730 裝置掃描（`kp.core.scan_devices()`）。

### 5.3 測試與正式執行指令

```bash
# 1. 獨立測試 LINE Messaging API（確認 .env 正確）
.venv/bin/python tools/send_test_message.py

# 2. Dry-Run 模式（不消耗 LINE 額度，供演算法調參與彩排）
.venv/bin/python -m fall_guard --dry-run --stream 8080

# 3. 正式 Demo 執行（啟動 KL730 NPU + 筆電網頁儀表板 + LINE 求救）
.venv/bin/python -m fall_guard --stream 8080

# 4. 筆電無板子離線開發測試（改用 cut_onnx 後端與筆電攝影機／影片）
python -m fall_guard --backend cut_onnx --source 0 --dry-run --stream 8080
```

接著在**筆電瀏覽器**開啟：
```text
http://<KNEO_Pi_IP>:8080/
```
點擊網頁上的「啟用警報音效與語音」即可開始即時監控與 Demo。

---

## 6. 常見問題排錯表（Troubleshooting）

| 現象／錯誤訊息 | 常見原因與處理方式 |
|---|---|
| `No KL730 found (kp.core.scan_devices)` | 確認 KNEO Pi 供電充足、重新插拔或重啟板子，並確認目前使用者有 USB 裝置權限（`root` 或對應 udev 規則） |
| 啟動時出現 `[warnning] The version of firmware ... is not the corresponding version` | 屬於 Kneron PLUS 常見版本提示（如範例 README 所述），只要後續推論正常可安全忽略 |
| `camera.source: auto found no USB camera` | 檢查 USB Webcam 是否插穩、`ls /dev/video*` 是否有裝置，且確認沒有另一個舊程序佔用攝影機 |
| 瀏覽器畫面正常但跌倒時沒聽到 `Alarm10.wav` | 未點擊網頁的「啟用警報音效」解鎖瀏覽器 Autoplay 限制，或筆電系統／分頁靜音 |
| LINE 推播回傳 `HTTP 401` | `.env` 中的 `LINE_CHANNEL_ACCESS_TOKEN` 錯誤或過期，請至 LINE Developers Console 重新核發 |
| LINE 推播回傳 `HTTP 400` | `LINE_TO` 格式錯誤（個人為 `U` + 32 碼十六進位，且手機須先加該官方帳號為好友） |
| LINE 推播回傳 `HTTP 429` | 超過免費方案每月推播額度或觸發速率限制；測試請改用 `--dry-run` 並調大 `cooldown_sec` |
| 量化後關鍵點偏移或信心度偏低 | 檢查 `compile_pose_nef.py` 與 `npu_detector.py` 的 RGB/BGR 順序與 Letterbox 歸一化是否一致，並補充更多現場光線校正圖重新編譯 |
