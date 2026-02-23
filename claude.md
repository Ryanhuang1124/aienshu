# AI演習 - 2025年度 講義筆記

**講師**: H. Iwamoto
**PDF**: `2025第一回講義.pdf` (76頁), `2025第二回講義.pdf` (72頁)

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

---
---

# 第二回講義 筆記 (2026/2/20) — Data Augmentation & CNN

**主題**: 第3回 データ拡張 + 第4回 畳み込みニューラルネット(CNN)

---

## 第一回課題レポート回顧 (p2-4)

### 手寫數字精度差的原因
- 線的太さ、傾き等與 MNIST 資料分佈不同
- MNIST 數字整齊且置中，自製的位置偏移、形狀不同
- 128x128 → 28x28 縮放時數字形狀崩壞（リサンプリング問題）
- 前處理流程：`入力 → 前処理 → AI → 後処理 → 結果`

### 每次精度不同的原因
- **ランダム性**: 權重初期值每次隨機（若固定則多層結構失去意義）
- **データのシャッフル**: 每 epoch 隨機排列，防止偏差但精度不固定
- **丸め誤差**: 浮點數運算的切上げ/切捨て累積影響最終結果

---

## 資料擴充 Data Augmentation (p9-25)

### ImageDataGenerator 參數

```python
datagen = ImageDataGenerator(
    rotation_range=40,        # 隨機旋轉範圍 (0~180度)
    width_shift_range=0.2,    # 水平平行移動範圍 (比例)
    height_shift_range=0.2,   # 垂直平行移動範圍 (比例)
    shear_range=0.2,          # 等積變形 (四角形→平行四邊形)
    zoom_range=0.2,           # 隨機縮放 (縱橫獨立)
    horizontal_flip=True,     # 左右反轉
    fill_mode='nearest')      # 空白填充方式 (constant/nearest)
```

### 反轉注意事項
- 數字辨識：**不能** horizontal_flip（3 反轉變 ε）
- 動物辨識：可以 horizontal_flip

### 靜的 vs 動的資料擴充

| 類型 | 方式 | 優點 | 缺點 |
|------|------|------|------|
| **靜的 (Offline)** | 事前生成加工圖片存檔 | 學習時計算負擔低 | 占儲存空間，僅固定模式 |
| **動的 (Online)** ← 本演習 | 學習中即時隨機加工 | 不占空間，每 epoch 不同變化，汎化性能高 | CPU 即時處理可能成為瓶頸 |

### 演習程式碼重點

```python
# 分割訓練/評價資料（評價資料不擴充）
X_train, X_eval, y_train, y_eval = train_test_split(x_train, y_train, test_size=0.2, random_state=42)

# 增加維度供 ImageDataGenerator 使用
img_data = X_train[:, :, :, np.newaxis]

# 訓練資料擴充，評價資料只做正規化
rotation_datagen = ImageDataGenerator(rotation_range=10, zoom_range=0.8, rescale=1./255)
rotation_datagen_eval = ImageDataGenerator(rescale=1./255)

augmented_data = rotation_datagen.flow(img_data, y_train, batch_size=32)
```

### Validation Data 正確順序
- 正確：`Train 60k → Split(48k訓練 + 12k評價) → 只對訓練48k做 Data Augmentation`
- 錯誤：先做 Data Augmentation 再 Split（評價資料會被污染）

### 彈性歪み (Elastic Distortion)
- 將圖像視為橡膠膜，局部拉伸/壓縮產生微細形狀變化
- 步驟：① 隨機變位向量 → ② 高斯平滑化 → ③ 縮放係數
- 適用於手寫文字、細胞形狀等非剛體物體
- 演習檔案：`Data_Augmentation_2.ipynb`

---

## 畳み込みニューラルネット CNN (p26-45)

### CNN 概要
- Transformer 出現前，90% 以上的 NN 都使用 CNN
- 對近傍有關聯性的資料（特別是圖像）非常有效
- 與 CG 分野的空間フィルタリング相同概念

### 畳み込み運算
- カーネル（フィルタ）在輸入圖像上滑動，計算積和
- 公式：`z_ij = y_ij + ΣΣ x_{i+m,j+n} * w_mn`
- 4x4 輸入 + 3x3 カーネル → 2x2 出力
- **カーネル參數只有 9 個**（相比全連接層大幅減少）

### Padding
- **valid** (預設): 不補零，輸出尺寸縮小
- **same**: 周圍補零，輸出尺寸 = 輸入尺寸
  - 優點：邊緣特徵也能被充分考慮、可調整層數和 kernel size

### MaxPooling (2x2)
- 從 2x2 區域取最大值，尺寸縮半
- 比 AveragePooling 更能保留特徵

### CNN Keras 程式碼

```python
model = tf.keras.models.Sequential()
model.add(tf.keras.layers.Input((28, 28, 1)))          # 注意：CNN 需要 channel 維度
model.add(tf.keras.layers.Conv2D(16, (3,3), activation='relu'))  # 16個 3x3 filter
model.add(tf.keras.layers.MaxPooling2D(2,2))           # 2x2 max pooling
model.add(tf.keras.layers.Flatten())                     # 展平
model.add(tf.keras.layers.Dense(10, activation='softmax'))

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
```

### CNN 參數計算
```
Conv2D:   3x3 x 16 + 16(bias) = 160 參數
          輸出: (None, 26, 26, 16)
MaxPool:  輸出: (None, 13, 13, 16)  → 0 參數
Flatten:  13x13x16 = 2704
Dense:    2704 x 10 + 10 = 27,050 參數
總計:     27,210 參數 (vs DNN 的 101,770)
```

---

## 最適化演算法 Optimization Algorithms (p46-59)

### Softmax 函數
- `y_k = exp(a_k) / Σ exp(a_i)` — 將輸出轉為機率分布（總和=1）
- 指數函數放大差異：值 [1,10,5,8] → 機率 [0.00, 0.88, 0.01, 0.12]

### 損失函數 Loss

| 問題類型 | 最終層活性化 | Loss 函數 |
|---------|-----------|----------|
| Binary classification | sigmoid | binary_crossentropy |
| **Multiclass single-label** | **softmax** | **categorical_crossentropy** |
| Multiclass multilabel | sigmoid | binary_crossentropy |
| Regression | None | mse |

- **categorical_crossentropy**: 正解是 one-hot `[0,1,0,0]`
- **sparse_categorical_crossentropy**: 正解是整數 `[1]`（本演習使用）
- 公式：`Loss = -(1/n) Σ log_e(P_i)`

### 反向傳播 Backpropagation
- 從輸出層往回計算梯度，調整各層權重

### 最適化演算法比較
1. **SGD** (Stochastic Gradient Descent): 用 mini-batch 計算梯度
2. **Momentum**: SGD 改良，加入過去梯度的慣性
3. **AdaGrad**: 依更新頻率自適應調整學習率
4. **RMSProp**: Root Mean Square Propagation
5. **Adam**: 結合 Momentum + RMSProp，最常用

### Local vs Global Optimization
- 梯度下降可能陷入局部最優解
- Adam 等進階演算法有助於逃離 local minimum

---

## 經典 CNN 架構 (p62-63)

### AlexNet (2012)
- Hinton 教授（2024 Nobel 物理學獎）的成果之一
- 224x224 輸入，5 層 Conv + 3 層 Dense，62M 參數

### 架構比較

| Network | Year | 特徵 | Top-5 精度 | 參數數 |
|---------|------|------|-----------|--------|
| AlexNet | 2012 | Deeper | 84.70% | 62M |
| VGGNet | 2014 | Fixed-size kernels | 92.30% | 138M |
| Inception | 2014 | Wider - Parallel kernels | 93.30% | 6.4M |
| ResNet-152 | 2015 | Shortcut connections | 95.51% | 60.3M |

### VGG16
- 16 層結構：Conv x13 + Dense x3
- 全部使用 3x3 カーネル
- 結構：`224→112→56→28→14→7→1` (透過 pooling 逐步縮小)

---

## 過學習 Overfitting (p64-68)

### 定義
- 模型對訓練資料過度適合，無法對未知資料正確預測

### 發生原因
1. **模型太複雜**: 參數數相對資料量太多
2. **資料太少**: 模型把噪音當特徵
3. **學習太久**: Epoch 太多，過度擬合細節

### 對策
1. **Data Augmentation**: 增加學習資料量
2. **Dropout**: 隨機停用神經元，避免依賴特定路徑
3. **Early Stopping**: 驗證誤差開始上升時停止學習

### 過擬合判斷
- Train accuracy 持續上升，但 Val accuracy 停滯/下降
- Train loss 持續下降，但 Val loss 開始上升

### 演習檔案
- `Overfitting_MNIST.ipynb` — 用 100 筆資料訓練觀察過擬合

---

## 第二回總結 (p70)
1. **資料擴充是增加學習資料的有效方法**，參數需依資料特性調整
2. **CNN 對圖像資料非常有效**，直到最近大部分 NN 都是 CNN

---

## 第二回宿題 (期限: 2/24 月 15:00)
1. 作成したデータでの精度が悪い理由は？どうすれば改善する？
2. パラメータ数をなぜチェックする？
3. 訓練/評価/テストデータと3種類に分ける理由は？
4. 学習するごとに、各自で精度が違う理由は？
5. 隠れ層のノード数はいくつがよい？階層は何階層？
6. **畳み込みの長所は？** ← 今週の新課題
7. **VGG16の特徴は？** ← 今週の新課題

---
---

# 第二回 簡單版說明（白話 + 舉例）

---

## Data Augmentation（資料擴充）

訓練資料不夠的時候，把現有圖片做旋轉、平移、縮放、翻轉來產生更多資料。

### 為什麼評價/測試資料不能擴充？

評價資料的目的是「模擬真實世界的未知資料」。如果把評價資料也做旋轉平移，
它就不再代表「真實世界會遇到的樣子」了。

就像考試——你可以用各種方式練習（訓練資料擴充），但考卷本身不能改（評價/測試資料不動）。

**順序很重要：**
- 正確：先分割（48k 訓練 + 12k 評價）→ 只對 48k 做擴充
- 錯誤：先對 60k 全部擴充再分割 → 評價資料裡混入擴充過的，評價結果不準

### 靜態 vs 動態擴充

**靜態（Offline）**：訓練前先把加工圖片全部存到硬碟。
例：一張貓的圖，事先生成 10 張（旋轉 10 度、20 度、30 度...），存成 10 個檔案。
缺點：很占空間，而且永遠只有這固定的 10 種變化。

**動態（Online）**：訓練時每次讀取圖片都即時隨機加工。（現在主流用這種）
例：同一張貓，第一個 epoch 可能旋轉 7 度，第二個 epoch 可能旋轉 23 度，每次都不一樣。
好處：不占硬碟空間，模型可以看到「幾乎無限種」變化，學得更好。

---

## DNN vs CNN 的差別

### DNN（第一回的做法）
```
28x28 的圖片 → Flatten → Dense → 答案
```
問題：Flatten 之後圖片變成一條數字串，模型不知道「哪個像素在哪個像素旁邊」。

### CNN（第二回教的做法）
```
28x28 的圖片 → Conv2D → MaxPooling → Flatten → Dense → 答案
               ~~~CNN 獨有的部分~~~   ~~~DNN 的部分~~~
```
CNN 不是取代 DNN，而是**在 DNN 前面加上 Conv + Pooling**。
前半段 CNN 負責「看圖、找特徵」，後半段 DNN 負責「根據特徵做判斷」。

---

## Conv2D（畳み込み）— 用小窗口掃圖找特徵

### 基本概念

拿一個小窗口（叫 kernel），從圖片左上角開始，一格一格滑過整張圖。
每到一個位置，把蓋住的像素跟 kernel 的權重做乘加，算出一個數字。
所有位置的結果排在一起，就形成一張新的圖片，叫**特徵圖（Feature Map）**。

### 舉例：3x3 圖片 + 2x2 kernel

```
圖片 3x3:         kernel 2x2:
10  20  30        [1  0]
40  50  60        [0  1]
70  80  90
```

kernel 從左上角開始，每次往右或往下移 1 格。同一格像素會被重複掃到，
但每次跟它一起被框住的鄰居不同，所以結果不同：

```
第1次(左上):              第2次(右上):
[10  20]                  [20  30]
[40  50]                  [50  60]
10×1+20×0+40×0+50×1=60   20×1+30×0+50×0+60×1=80

第3次(左下):              第4次(右下):
[40  50]                  [50  60]
[70  80]                  [80  90]
40×1+50×0+70×0+80×1=120  50×1+60×0+80×0+90×1=140
```

4 次掃完，得到特徵圖：
```
特徵圖 2x2:
 60   80
120  140
```

### 特徵圖大小怎麼算？

**特徵圖大小 = 原圖大小 - kernel 大小 + 1**
- 3x3 圖 - 2x2 kernel → 3-2+1 = **2x2** 特徵圖
- 28x28 圖 - 3x3 kernel → 28-3+1 = **26x26** 特徵圖

### kernel 的「參數」vs 特徵圖的「資料」

這是兩件不同的事：
- **kernel 的權重** = 模型要學習調整的「參數」（上面例子中就是 `[1,0,0,1]` 這 4 個數字）
- **特徵圖** = kernel 掃完之後產生的「資料」（上面例子中就是 `[60,80,120,140]`）

不管圖片多大，一個 2x2 kernel 永遠只有 4 個參數（掃的次數增加，但參數不變）。
這就是 CNN 參數少的原因——**同一個 kernel 在整張圖上共用**。

### 多個 kernel

`Conv2D(16, (3,3))` = 16 個不同的 3x3 kernel，各自掃一次，產生 16 張特徵圖：
```
28x28（1張圖）→ 26x26x16（16張特徵圖疊在一起）
```
每張找不同的東西：第 1 張可能標出「哪裡有橫線」，第 2 張標出「哪裡有直線」...
**kernel 的權重是模型自己學出來的，不是人設定的。**

---

## MaxPooling — 縮小圖片，只留重點

把圖切成一塊塊 2x2 的格子，每格只留最大的數字：

```
原本 4x4:              MaxPooling 後 2x2:
 1  2 | 3  0
 0  1 | 2  3    →     2  3
------+------          3  2
 3  0 | 1  2
 2  3 | 0  1
```
左上 [1,2,0,1] 最大=2，右上 [3,0,2,3] 最大=3...

**為什麼要這樣做？**
1. 最大值 = 這塊區域裡最明顯的特徵，小的不重要就丟掉
2. 圖片尺寸減半，後面計算更快
3. 數字稍微偏移幾個像素，結果差不多，增加容錯性

---

## Flatten → Dense → Softmax（就是 DNN 的部分）

### Flatten — 把特徵圖排成一排數字

Conv + MaxPooling 之後的特徵圖還是 2D 的，但 Dense 只能接受一排數字。
Flatten 就是把表格從左到右、從上到下排成一列，不做任何計算：
```
特徵圖:          Flatten:
60   80
120  140    →   [60, 80, 120, 140]
```

### Dense — 投票機器

答案有 10 種可能（0~9），所以設 Dense(10)，有 10 個「投票員」。
每個投票員把所有輸入數字各乘以自己的權重，加起來得到一個分數：
```
0號投票員: 1.2 分
1號投票員: 8.5 分  ← 最高
2號投票員: 0.3 分
...
9號投票員: 0.3 分
```

### Softmax — 分數轉成百分比

```
分數: [1.2, 8.5, 0.3, ...]  →  機率: [1%, 88%, 0%, ...]
                                        ↑ 88% 信心 → 預測結果是「1」
```

---

## CNN 完整流程

```
28x28 手寫數字圖片
  ↓
Conv2D:     16個kernel掃過整張圖，各自找不同特徵 → 26x26x16（16張特徵圖）
  ↓
MaxPooling: 每張特徵圖取2x2最大值，縮小一半 → 13x13x16
  ↓
Flatten:    16張小圖全部排成一列 → 2704個數字
  ↓
Dense(10):  10個投票員各自算分數
  ↓
Softmax:    分數轉成百分比 → 取最高的 = 答案！
```

---

## Overfitting（過擬合）怎麼避免？

過擬合 = 模型把訓練資料「背」起來了，遇到沒看過的資料就不行。

**怎麼判斷已經過擬合？**
- Train accuracy 接近 100% 但 Val accuracy 停在 70% → 過擬合
- Train loss 持續降但 Val loss 反彈上升 → 過擬合

**三個對策：**

**1. Data Augmentation（資料擴充）**
讓模型每次看到的圖都稍微不同，迫使它學「本質特徵」而不是死背。
就像老師每次出的練習題都稍微改一下數字，你就不能只背答案。

**2. Dropout**
訓練時每一輪隨機關掉一部分神經元（比如 20%），迫使模型不能只依賴某幾條固定路徑。
就像小組報告隨機抽人上台，大家都得準備。
```python
model.add(tf.keras.layers.Dropout(0.2))  # 隨機關掉 20%
```

**3. Early Stopping（提前停止）**
邊訓練邊看驗證精度，val loss 開始上升的時候就停下來。
