# 跌倒偵測與舉手取消演算法設計（FALL_ALGORITHM）

本文件定義執行於 KNEO Pi ARM CPU 上的姿態關鍵點後處理、多特徵跌倒偵測規則、15 秒倒數狀態機、舉手／自行起身取消判斷，以及可調參數規格。

---

## 1. COCO 17 關鍵點定義

`YOLOv8n-pose` 輸出標準 COCO 17 個人體關鍵點，每點包含 `(x, y, conf)`（影像像素座標與 `0~1` 信心度）：

| Index | 部位（英文） | 中文名稱 | 本演算法主要用途 |
|---:|---|---|---|
| `0` | Nose | 鼻子 | 頭部高度參考（舉手高過頭／頭部下墜） |
| `1, 2` | Left / Right Eye | 左／右眼 | 頭部輔助參考 |
| `3, 4` | Left / Right Ear | 左／右耳 | 頭部輔助參考 |
| `5, 6` | Left / Right Shoulder | 左／右肩 | **軀幹上端中心點**、舉手高度基準 |
| `7, 8` | Left / Right Elbow | 左／右肘 | 舉手姿勢輔助驗證 |
| `9, 10` | Left / Right Wrist | 左／右腕 | **舉手取消求救之核心關鍵點** |
| `11, 12` | Left / Right Hip | 左／右髖 | **軀幹下端中心點**、質心高度與下墜速度 |
| `13, 14` | Left / Right Knee | 左／右膝 | 躺臥與站立高度輔助判斷 |
| `15, 16` | Left / Right Ankle | 左／右踝 | 站立高度、包圍盒底部參考 |

> **有效點篩選（Keypoint Confidence Threshold）**：僅當關鍵點信心度 `conf >= kpt_conf_threshold`（預設 `0.35`）時納入計算；若左右成對關鍵點（如左右肩或左右髖）僅偵測到一側，則以有效側作為替代中心點以提升側躺抗遮擋能力。

---

## 2. YOLOv8n-pose 切尾輸出之 CPU 解碼數學

為配合 KL730 NPU，模型於 3 個尺度 `stride ∈ {8, 16, 32}` 的最後卷積層裁切，共輸出 9 個張量：
- `box_s`：形狀 `(64, H, W)`（4 邊 × 16 個 DFL bins 原始 logits）
- `cls_s`：形狀 `(1, H, W)`（person 類別原始 logit）
- `kpt_s`：形狀 `(51, H, W)`（17 關鍵點 × 3 通道 `[dx, dy, vis_logit]`）

CPU 後處理步驟（僅對通過 `conf >= person_conf_threshold` 的網格點執行，計算量極低）：
1. **人物信心度**：`score = sigmoid(cls_s)`，先濾除低於 `conf_threshold`（預設 `0.45`）的候選格點。
2. **邊界框解碼（DFL）**：沿用課程範例 `kneo-roi-line-alert`（`yolo_post.py`）作法，對 16 個 bin 做 `softmax` 加權求得 `(l, t, r, b)`，轉為 `(x1, y1, x2, y2)`。
3. **17 關鍵點解碼**：對於網格索引 `(gx, gy)`（整數格點左上角）：
   - `kpt_x = (dx * 2.0 + gx) * stride`
   - `kpt_y = (dy * 2.0 + gy) * stride`
   - `kpt_conf = sigmoid(vis_logit)`
4. **NMS 與座標還原**：對邊界框執行 `cv2.dnn.NMSBoxes`，將保留的人物框與 17 關鍵點依 Letterbox 的縮放比 `r` 與留白偏移 `(pad_x, pad_y)` 還原回原始攝影機解析度座標。

---

## 3. 多特徵跌倒判別演算法

單靠「人物框變寬」容易把彎腰、坐姿或伸展誤判為跌倒。本系統結合**幾何姿態特徵**與**時間動態特徵**，並加上**持續時間防抖**來兼顧靈敏度與低誤報率：

### 3.1 核心特徵定義

定義以下基準量（影像座標系 $y$ 軸向下為正）：
- **肩部中心** $P_{\text{sh}} = (x_{\text{sh}}, y_{\text{sh}})$：有效左／右肩之平均。
- **髖部中心** $P_{\text{hip}} = (x_{\text{hip}}, y_{\text{hip}})$：有效左／右髖之平均。
- **軀幹長度** $L_{\text{torso}} = \|P_{\text{hip}} - P_{\text{sh}}\|_2$（用於將距離與速度尺度正規化，使演算法對人與鏡頭的遠近不敏感）。
- **人物參考直立高度** $H_{\text{ref}}$：正常站立期間以指數移動平均（EMA）記錄之人物邊界框高度，若一開始尚未觀測到站立，則以 $H_{\text{ref}} \approx 2.8 \times L_{\text{torso}}$ 估計。

計算四項指標：

1. **軀幹傾角（Torso Angle, $\theta$）**：軀幹向量 $\vec{v} = P_{\text{sh}} - P_{\text{hip}}$ 與垂直向上方向 $(0, -1)$ 的夾角：
   $$\theta = \arccos\!\left(\frac{y_{\text{hip}} - y_{\text{sh}}}{\|P_{\text{sh}} - P_{\text{hip}}\|_2 + \epsilon}\right) \in [0^\circ, 180^\circ]$$
   - 站立／坐直時 $\theta \approx 0^\circ \sim 30^\circ$；
   - **倒地／橫躺時 $\theta \ge 55^\circ$**（預設門檻 `fall_angle_deg: 55.0`）。

2. **包圍盒寬高比（Aspect Ratio, $R_{\text{wh}}$）**：
   $$R_{\text{wh}} = \frac{x_2 - x_1}{y_2 - y_1 + \epsilon}$$
   - 正常站立時 $R_{\text{wh}} \approx 0.35 \sim 0.65$；
   - **橫向倒地時 $R_{\text{wh}} \ge 1.05$**（若朝向鏡頭正面縱向倒地，$R_{\text{wh}}$ 可能接近 `0.85~1.0`，因此不作為唯一條件，而是搭配特徵 3、4 複合判斷）。

3. **重心垂直驟降速度（Normalized Vertical Drop Speed, $v_y$）**：
   追蹤過去 `drop_window_sec`（預設 `0.8` 秒）內髖部中心 $y_{\text{hip}}$（或頭部 $y_{\text{nose}}$）的最大上升值（往下掉表示 $y$ 變大）：
   $$v_y = \frac{y_{\text{hip}}(t) - \min_{\tau \in [t-0.8, t]} y_{\text{hip}}(\tau)}{H_{\text{ref}} \cdot \Delta t}$$
   - 發生快速跌倒時，在 0.8 秒內會出現明顯下墜脈衝（例如 $\Delta y / H_{\text{ref}} \ge 0.25$ 或 $v_y \ge 0.35\ \text{body-heights/s}$）。
   - 若僅是緩慢坐下或慢慢躺平，$v_y$ 較低，可大幅過濾日常坐姿誤判；同時為避免「鏡頭一開始就已倒地」漏檢，亦提供靜態橫躺確認路徑（見 3.2）。

4. **低位姿態確認（Low Posture Check）**：
   - 肩部與髖部高度差縮小：$|y_{\text{hip}} - y_{\text{sh}}| / H_{\text{ref}} \le 0.25$；
   - 且目前人物邊界框高度壓縮：$H_{\text{now}} / H_{\text{ref}} \le 0.65$（排除高處伸展動作）。

### 3.2 單幀「倒地姿態（Lying Posture）」判定條件

滿足下列 **任一組合** 即判定當前影格為「倒地姿態」：
- **路徑 A（標準側躺／斜躺，有清楚肩髖點）**：
  `torso_angle_deg >= 55°` **AND** (`aspect_ratio >= 0.95` **OR** `height_ratio <= 0.65`)
- **路徑 B（面向／背向鏡頭縱向倒地或嚴重遮擋）**：
  `aspect_ratio >= 1.25` **AND** `height_ratio <= 0.55`

### 3.3 觸發跌倒確認條件（避免瞬時誤報）

- 當系統在 `NORMAL` 狀態下：
  - **條件 1（動態跌倒）**：近 `2.0` 秒內曾偵測到垂直驟降（`drop_delta_norm >= 0.22`）**且**持續維持「倒地姿態」達 **`fall_confirm_sec = 1.2` 秒** → 進入 `COUNTDOWN`。
  - **條件 2（無預警／起初即倒地保護，可於設定檔開關 `allow_static_fall`）**：未觀測到下墜脈衝，但人物持續呈現高度確定的「倒地姿態」（`torso_angle_deg >= 65°` 且 `aspect_ratio >= 1.15`）超過 **`static_fall_confirm_sec = 3.0` 秒** → 進入 `COUNTDOWN`（確保即使跌倒瞬間被遮擋或原本就在地上也能求救，同時遠比彎腰撿物時間長而減少誤報）。

---

## 4. 15 秒倒數與「舉手／起身取消」狀態機

```mermaid
stateDiagram-v2
    [*] --> NORMAL
    NORMAL --> SUSPECTED_FALL: 符合倒地姿態
    SUSPECTED_FALL --> NORMAL: 姿態恢復直立 (防抖取消)
    SUSPECTED_FALL --> COUNTDOWN: 持續達確認秒數\n(啟動 15s 倒數 + 筆電播 Alarm10.wav)

    COUNTDOWN --> CANCELLED: 舉手持續 1.5~2.0s\nOR 自行起身直立持續 1.5~2.0s
    COUNTDOWN --> ALERT_SENT: 15 秒倒數歸零\n(呼叫 LINE Messaging API Push)

    CANCELLED --> NORMAL: 顯示取消提示 3s 後重置
    ALERT_SENT --> COOLDOWN: 立刻轉入冷卻期 (預設 60s)
    COOLDOWN --> NORMAL: 冷卻結束且未處於新事件\n(若冷卻後仍持續倒地可選是否再報)
```

### 4.1 「舉手取消求救」判別規則（Hand-Raise Detection）

考慮當事人**倒在地上舉起單手或雙手向鏡頭揮手／示意「我沒事」**的實際物理幾何：

對於左側 `(肩 5, 肘 7, 腕 9)` 與右側 `(肩 6, 肘 8, 腕 10)`，只要**任一側手腕有效（`conf >= 0.35`）**且滿足下列條件之一，該幀即計為 `hand_raised = True`：

1. **手腕明顯高於同側肩膀與頭部基準**（倒地向上舉手最直覺動作）：
   - $y_{\text{wrist}} < y_{\text{shoulder}} - \alpha \cdot S_{\text{body}}$（預設 $\alpha = 0.25$，其中 $S_{\text{body}} = \max(L_{\text{torso}}, 0.25 \cdot H_{\text{ref}})$，確保手腕真的往上舉起而非自然貼在胸口）。
   - 若有偵測到鼻子（keypoint 0），優先確認手腕接近或高於鼻子：$y_{\text{wrist}} \le y_{\text{nose}} + 0.1 \cdot S_{\text{body}}$。
2. **手肘輔助確認（防誤觸）**：
   - 若同側手肘有效，要求手腕高於手肘（$y_{\text{wrist}} < y_{\text{elbow}}$），排除手臂往下垂或撐地時偶發的點位跳動。
3. **持續防抖（Hold Duration）**：
   - 必須累計維持 `hand_raise_hold_sec = 1.5` 秒（可於 `1.5～2.0` 秒間調整，允許中間漏偵測 1～2 幀不立刻歸零，改採滑動時間窗或寬容衰減）才確認取消，避免揮動雜訊誤取消求救。
   - 畫面上同步顯示「舉手取消進度條（0% → 100%）」，讓現場 Demo 評審與測試者有明確的即時視覺回饋。

### 4.2 「自行起身站立取消」判別規則（Stand-Up Recovery）

倒數期間若當事人自行站起，滿足以下條件並持續 `stand_recover_sec = 1.5` 秒，即取消求救（`cancel_reason = "STAND_UP"`）：
- `torso_angle_deg <= 35°`（軀幹恢復接近垂直）；
- **且** `aspect_ratio <= 0.80`（人物輪廓恢復直立細長）；
- **且** 髖部或肩部高度回升至顯著高於倒地紀錄位置。

### 4.3 關鍵點暫時遺失與遮擋容錯（Grace Period）

- 在 `COUNTDOWN` 期間，若因人倒在角落或光影變化導致模型暫時漏檢人物（`person_detected == False`）：
  - **絕不立刻重置倒數**！維持倒數繼續計時（最多容忍 `missing_grace_sec = 5.0` 秒以上，甚至整段倒數期間若無人起身／舉手就照常倒數至求救），避免人跌出畫面下半部反而沒發求救的致命缺陷。
- 在 `NORMAL` / `SUSPECTED_FALL` 期間，若短暫漏檢超過 `1.0` 秒才清空疑似跌倒計時器。

### 4.4 多人入鏡處理策略（Demo 現場常見狀況）

現場展示時背景可能有其他同學或老師走動：
- **預設策略（目標鎖定與最高風險優先）**：
  1. 若畫面有多人，優先評估**已進入 `SUSPECTED_FALL` 或 `COUNTDOWN` 的對象**（以最近鄰中心點距離追蹤該人物 ID，避免背景路人站著把倒地者的倒數誤判為「已起身」）。
  2. 否則選取畫面中**面積最大（離鏡頭最近）**或**出現倒地姿態**的人物作為主要監控對象。
  3. （選配）可於 `config.yaml` 設定簡易 ROI 監控框，過濾背景走廊路人。

### 4.5 冷卻機制（Cooldown）設計

- 送出 LINE 求救後立即進入 `COOLDOWN` 狀態，預設 `cooldown_sec: 60` 秒。
- 冷卻期間：
  - 攝影機推論與筆電即時畫面**照常運作**，畫面上清楚標示 `COOLDOWN (剩餘 Xs)`。
  - **不重複觸發 15 秒倒數與 LINE 推播**，保護每月免費推播額度。
  - 網頁 Demo 介面可提供一個「手動重置冷卻」按鈕（`POST /api/reset`），方便課堂 Demo 連續演示多個情境而不必乾等 60 秒。

---

## 5. 可調參數設計（`config.example.yaml` 對應欄位）

所有演算法門檻皆抽離至 `config.yaml`，不寫死在程式碼中，方便依場地攝影機架設高度與距離快速調參：

```yaml
fall_detection:
  kpt_conf_threshold: 0.35        # 單一關鍵點最低信心度
  fall_angle_deg: 55.0            # 判定倒地的最小軀幹傾角（度）
  aspect_ratio_thresh: 0.95       # 搭配傾角的最小寬高比 (w/h)
  static_aspect_ratio_thresh: 1.25 # 無明顯肩髖點時的寬高比門檻
  height_ratio_thresh: 0.65       # 相對於站立高度的壓縮比例
  drop_window_sec: 0.8            # 計算垂直驟降的時間窗（秒）
  drop_delta_norm: 0.22           # 正規化下墜幅度門檻
  fall_confirm_sec: 1.2           # 動態跌倒確認防抖時間（秒）
  allow_static_fall: true         # 是否允許未見下墜過程的靜態躺地觸發
  static_fall_confirm_sec: 3.0    # 靜態躺地確認時間（秒）

  countdown_sec: 15.0             # 跌倒後求救倒數秒數
  hand_raise_margin: 0.25         # 手腕需高於肩膀的正規化距離
  hand_raise_hold_sec: 1.8        # 舉手需持續幾秒才取消求救（1.5~2.0s）
  stand_angle_deg: 35.0           # 判定自行起身的最大軀幹傾角（度）
  stand_aspect_ratio: 0.80        # 判定自行起身的最大寬高比
  stand_recover_sec: 1.5          # 自行起身需持續幾秒才取消
  cancel_banner_sec: 3.0          # 取消後畫面維持綠色提示秒數
  cooldown_sec: 60.0              # LINE 求救後冷卻秒數
```
