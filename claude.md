# AI演習 - 2025年度 第一回講義 筆記

**講師**: H. Iwamoto
**日期**: 2026/2/18
**PDF**: `2025第一回講義.pdf` (76頁)

---

## 課程基本資訊 (p1-10)

### 成績評價
- **報告（宿題）**: 60% - 每回出課題
- **授業中の議論参加**: 40% - 報告演習結果 + 對報告的評論

### 授課方式
- 早上 9:20-12:30：教室（盡量參加早上）
- 晚上 18:50-22:00：線上（Google Meet）
- 內容相同，可自由選擇，不需通知
- 從今年起點名，缺席需聯絡

### 使用系統
- **Moodle**: 中間/最終問卷
- **Google Classroom**: 授業資料(PDF)、錄影、報告提交、Python Code
- **Google Meet**: 線上授課（不用 Zoom）

### 課程計劃 (全15回)

| 日期 | 回 | 主題 |
|------|-----|------|
| 2/18 (水) | 1 | AI概要 |
| | 2 | DNN |
| 2/20 (金) | 3 | 資料擴充 (Data Augmentation) |
| | 4 | CNN (畳み込みニューラルネット) |
| 2/25 (水) | 5 | 序列處理 (1次元CNN) |
| | 6 | 回帰 |
| | 7 | 特徴抽出 / Fine Tuning |
| 2/27 (金) | 8 | ヒートマップ / Grad-CAM |
| | 9 | 預測 |
| | 10 | 降噪 (AutoEncoder) |
| 3/2 (月) | 11 | 異常検出 |
| | 12 | YOLO (End to End Learning) |
| 3/4, 3/6 | 13 | アノテーション / 生成AI |
| | 14 | Vision Transformer |
| 3/9 (月) | 15 | 總結 |

### 參考書籍
- Deep Learning with Python (Manning)
- Deep Learning Book (deeplearningbook.org)
- Elements of Statistical Learning (Hastie)
- ゼロから作るDeep Learning (O'Reilly Japan)

---

## 開發環境 (p11-18)

### Google Colaboratory
- 用瀏覽器（Chrome/Edge）搜尋「グーグルコラボ」
- 用 Google 帳號（KIC 帳號）登入
- 可直接在瀏覽器中執行 Python
- **GPU 設定**: ランタイム → ランタイムのタイプを変更 → T4 GPU（大規模時使用，第一回用 CPU 即可）

### 演習檔案
- Google Classroom → 2025_AI演習 → `Full_1.ipynb`
- 開啟後：ファイル → ドライブにコピーを保存

---

## AI 框架比較 (p19-27)

### 三大框架
| 框架 | 特點 |
|------|------|
| **Keras/TensorFlow** | Google 開發，產業界使用多，程式容易 |
| **PyTorch** | Facebook 開發，學術界使用多 |

- 學術論文中 PyTorch 占主導
- **本演習主要使用 Keras/TensorFlow**，部分使用 PyTorch
- 後半段不太需要意識框架差異

---

## AI 基本概念 (p27-37)

### AI 是什麼
- 輸入（圖像/音聲/文字等）→ AI 模型 → 輸出（分類/識別結果）
- **核心公式**: `y = f(x)` — 從大量資料中學習函數 f

### 學習流程
```
學習階段: 大量教師資料 → 學習 → 學習結果（模型）
識別階段: 輸入資料 → 特徴量抽出 → 識別結果
```
- MNIST 使用 60,000 張訓練圖片

### 特徴量 (Feature)
- 人類可以用眼睛判斷，但難以程式化規則
- **AI 自動決定特徴量** — 這就是 AI 的核心價值
- 當「人類無法明確寫出規則」時，適合讓 AI 來做

### 學習類型
| 類型 | 說明 |
|------|------|
| **教師あり学習** (Supervised) | 有輸入資料 + 正解標籤 |
| **教師なし学習** (Unsupervised) | 只有輸入資料 |
| **強化学習** (Reinforcement) | 自行學習，透過獎勵變聰明 |

---

## MNIST 演習 (p37-50)

### MNIST 資料集
- **Modified National Institute of Standard and Technology**
- 手寫數字資料庫
- **60,000 張** 28x28 灰階訓練圖片 + **10,000 張** 測試圖片
- 10 個類別 (0-9)
- 選用原因：計算時間短，容易自製手寫數字

### 神經網路結構
```
輸入層 (784) → 隱藏層 (128) → 輸出層 (10)
  28x28=784      Dense+ReLU     Dense+Softmax
```

### Python Code 重點

```python
# 資料載入與前處理
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train / 255.0  # 正規化到 0~1
x_test = x_test / 255.0

# 模型建構
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Input((28, 28)))
model.add(tf.keras.layers.Flatten())           # 2D → 1D
model.add(tf.keras.layers.Dense(128, activation='relu'))
# model.add(tf.keras.layers.Dropout(0.2))     # 可選: 20% Dropout
model.add(tf.keras.layers.Dense(10, activation='softmax'))

# 編譯與訓練
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.fit(x_train, y_train, epochs=5, batch_size=64, validation_split=0.2)
```

### 關鍵參數
- **正規化**: 輸入範圍 0~1 精度較好
- **資料分割**: 訓練/評價/測試 三種（為什麼要分？→ 下週課題）
- **validation_split=0.2**: 80% 訓練, 20% 評價

### 隱藏層實驗
| 隱藏層結構 | 精度 |
|------------|------|
| 128 | (需自行測試) |
| 64 | (需自行測試) |
| 32 | (需自行測試) |
| 64 → 32 | (需自行測試) |

- 每個人的精度不同 → 為什麼？（宿題）

---

## 手寫數字識別實作 (p50-56)

### Windows 製作手寫數字
1. 開啟小畫家 (Paint)
2. 調整大小 → 像素 → 取消維持比例 → 設為 **128x128**
3. 線條加粗
4. 寫數字
5. 另存為 **BMP (モノクロビットマップ)**
6. 上傳到 Google Drive

### Python 識別代碼
```python
from PIL import Image
img = Image.open('/content/你的檔名.bmp').convert('L')
img.thumbnail((28, 28))       # 縮放到 28x28
img = np.array(img)

import cv2
frame_bitwise = cv2.bitwise_not(img) / 255.0   # 黑白反轉 + 正規化
pred = model.predict(frame_bitwise[np.newaxis])
np.argmax(pred)                # 取最大機率的數字
```

### 討論
- 模型精度約 98%，但自製手寫數字可能識別錯誤
- 為什麼？如何改善？→ **宿題**

---

## 感知器與活性化函數 (p57-60)

### 感知器 (Perceptron)
```
a = b + x₁w₁ + x₂w₂ = b + Σ(xₙwₙ)
y = h(a)
```
- `xₙ`: 輸入
- `wₙ`: 參數（權重）
- `b`: 偏差 (bias)
- `h()`: 活性化函數

### 活性化函數
| 函數 | 特點 |
|------|------|
| **Step 函數** | 0 或 1，不可微分 |
| **Sigmoid 函數** | 平滑的 S 曲線 |
| **ReLU** (Rectified Linear Unit) | max(0, x)，目前最常用 |

### 為什麼需要活性化函數？
- 線性 + 線性 = 還是線性（無法階層化）
- 線性 + **非線性** = 可以組合出複雜函數
- **沒有活性化函數，多層網路等於單層**

---

## 參數與學習 (p61-70)

### 參數數量計算
```
784 × 128 + 128 = 100,480  (輸入→隱藏層)
128 × 10  + 10  = 1,290    (隱藏→輸出層)
總計: 101,770 個參數
```

### 學習過程（2x2 簡化範例）
- 參數決定後，輸入資料經過轉換得到輸出
- **學習必須漸進** — 一次性調整太大會振盪不收斂
- 需要**超參數 (Hyperparameter)** 控制學習速度

### 重要概念
1. **參數決定轉換規則** — 改變參數就改變模型行為
2. **學習需要漸進** — 不能一步到位，否則會振盪
3. **Batch Size 重要** — 多筆資料同時學習更有效率
4. **過擬合風險** — 只對訓練資料擬合太好
5. **資料需要平衡** — 各類別數量要均衡

### Batch Size 計算
```
MNIST 訓練資料: 60,000
分割 (80:20): 48,000 訓練 : 12,000 評價
Batch size = 64 → 每 epoch 750 次迭代
```

---

## 總結與課題 (p70-76)

### 第一回總結
1. **無法寫出規則時，讓 AI 來建立規則**
2. 實際應用中提高精度需要工夫
3. 機械學習需要**漸進地**調整
4. 機械學習需要**大量學習資料**
5. 不同的資料需要不同的網路架構
6. **AI 不是萬能的，也不是魔法棒**

### 第一回宿題 (期限: 2/19 木 17:00)
1. 自製手寫數字精度差的原因是什麼？
2. 如何改善？
3. 為什麼要檢查參數數量？
4. 為什麼要分成訓練/評價/測試三種資料？
5. 每次學習和每個人的精度不同的原因？
6. 隱藏層節點數幾個最好？幾層最好？

> 可以使用 ChatGPT 等生成AI回答，但要理解內容

### YOLO 模型參考 (p72-73)

| Model | 參數數 |
|-------|--------|
| YOLO11n | 2.6M |
| YOLO11s | 9.4M |
| YOLO11m | 20.1M |
| YOLO11l | 25.3M |
| YOLO11x | 56.9M |

| Model | 參數數 |
|-------|--------|
| GPT-1 | 117M |
| GPT-2 | 1.5B |
| GPT-3 | 175B |
| GPT-3.5 | 355B |
| GPT-4 | 500B~1T |

### Scaling Laws (p74)
- 出處: https://arxiv.org/pdf/2001.08361
- 模型規模越大，性能越好（但有邊際遞減）

### 生成AI 使用技巧 (p75)
1. 給出具體的指示
2. 進行多次對話
3. 讓生成AI認識自己的角色
4. 使用符號和變數
5. 事前提供資訊 (Few-Shot, Chain-of-Thought)
6. **讓生成AI來提問**
