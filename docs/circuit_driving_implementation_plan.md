# Assetto Corsa: サーキット周回強化学習 修正版実装計画書

本ドキュメントは、現在の定常円旋回（グリップ・ドリフト）用強化学習環境を拡張し、サーキット周回およびレーシングライン追従（Lap Driving）に対応させるための実装計画をまとめたものです。事前レビューの指摘を踏まえ、ACが標準で提供する `normalizedCarPosition` の活用や、安全性の再実装、テストインフラの追加などを組み込んでいます。

---

## 1. 目的とゴール
現在実装されている定常旋回タスク（`circle` / `drift`）の強化学習システムを拡張し、一般のサーキット（可変曲率、直線、S字等）で高速かつ安定して周回走行ができるAIエージェントを構築します。
既存の円旋回用学習ロジックとコードの整合性を維持しつつ、共通部分を最大限再利用できるクリーンな3層ラッパーアーキテクチャへのリファクタリングを行います。

---

## 2. 主要な技術的課題とアプローチ

### 2.1 AC標準 of コース位置・進捗データの活用
Assetto Corsa の共有メモリが提供する `normalizedCarPosition` (0.0〜1.0) および `trackSplineLength` (メートル) を活用します。
* **アプローチ**:
  - `packages/ac-core/src/ac_core/payload.py` を修正し、共有メモリから `normalizedCarPosition`, `carCoordinates`, `distanceTraveled`, `trackSplineLength` を抽出してペイロードに含めます。
  - 進捗報酬（Progress Reward）は、ステップ間の `normalizedCarPosition` の変化量（Δs）に `trackSplineLength` を乗算してメートル単位で直接計算します。これにより、高コストな最近傍ウェイポイント検索を行わずに進捗を計測できます。

### 2.2 前方プレビューとコース境界データの取得
エージェントが前方のコーナー形状やコース幅を先読みできるようにします。
* **アプローチ**:
  - コースの `fast_lane.ai` や走行ログからウェイポイント（CSV形式）をロードするパーサースクリプトを実装します。
  - 各ウェイポイントには `[x, y, z, track_width]`（座標とコース幅）を含めます。
  - エージェントの現在位置（`carCoordinates`）から、車体前方（等比級数：10m, 20m, 40m, 80m, 160m先）の $N$ 個の目標ウェイポイントの「車体ローカル相対座標」および「その地点でのコース幅」を計算し、観測空間に追加します。

### 2.3 制御アクション（Action）の設計
探索空間の肥大化とアクセル・ブレーキの同時踏み（トルク競合）を防ぐため、既存の `OnePedalWrapper`（2D: ステアリング、加減速）を維持します。ギア操作は環境側での自動シフトチェンジ（ルールベース）を行います。

### 2.4 安全終了機構の再実装
`raw_mode=True` の設定時はベース環境（`ac_env.py`）の危険挙動検知（高ピッチ、異常G、過大ヨーレート）がバイパスされるため、新規作成する `CircuitLapWrapper` 側でこれらの安全終了判定を再実装します。

---

## 3. 推奨システムアーキテクチャ

既存の wrappers と同様に、ベース環境から観測正規化までを階層的に重ねる構成とします。

```mermaid
graph TD
    A["AssettoCorsaDriftEnv<br/>(raw_mode=True, 3D action)<br/>stall検知 + action smoothness penalty"] 
    A --> B["OnePedalWrapper<br/>(3D → 2D action変換)"]
    B --> C["BaseTrackingWrapper<br/>(幾何計算 + 観測拡張)<br/>・cross-track error<br/>・heading error<br/>・前方プレビュー点<br/>・コース幅情報"]
    
    C --> D1["GripCircleWrapper<br/>(円形パス + 円旋回報酬 + カリキュラム)"]
    C --> D2["DriftCircleWrapper<br/>(円形パス + ドリフト報酬 + カリキュラム)"]
    C --> D3["CircuitLapWrapper<br/>(コースパス + 進捗報酬<br/>+ コースアウト/逆走/安全終了<br/>+ カリキュラム)"]
    
    D1 --> E["NormalizeObservationWrapper<br/>(拡張版: サーキット観測対応)"]
    D2 --> E
    D3 --> E
```

### クラス役割分担

1. **`BaseTrackingWrapper(gym.Wrapper)` (幾何計算共通ラッパー: 新規作成)**
   - **役割**: 任意の軌道（ウェイポイント配列）を受け取り、目標軌道に対する追従状況（横偏差 CTE、方位角誤差 Heading Error、前方プレビュー点の相対座標とコース幅）を共通計算し、観測空間を拡張します。

2. **`CircuitLapWrapper` (新規作成)**
   - **役割**: ロードしたサーキット全体のパスを `BaseTrackingWrapper` に渡し、サーキット走行に特化した報酬計算、コースアウト終了判定、逆走判定、および安全終了判定（高ピッチ、異常G、過大ヨーレート）を実装します。

3. **`NormalizeObservationWrapper` (既存の拡張)**
   - **役割**: 拡張された観測空間（CTE、前方プレビュー点など）に対応する正規化スケールを追加定義し、NNへの入力を `[-3.0, 3.0]` にクリップします。

---

## 4. 報酬関数の設計

`CircuitLapWrapper` における報酬関数は、以下の連続的な値を持つマルチコンポーネント構造とします。

$$
R = w_{\text{progress}} \cdot \text{progress\_m} - w_{\text{cte}} \cdot \left(\frac{\text{cte}}{\text{track\_half\_width}}\right)^2 - w_{\text{heading}} \cdot \text{heading\_error}^2 - w_{\text{smooth}} \cdot \text{action\_smoothness}
$$

* **進捗報酬 ($w_{\text{progress}} \cdot \text{progress\_m}$)**: `normalizedCarPosition` の差分から求めた前進距離（メートル）。
* **コース追従ペナルティ**: コース中心（またはレコードライン）からの横偏差（CTE）の二乗に比例するペナルティ。
* **方位角ペナルティ**: コース進行方向との角度ズレに対するペナルティ。
* **操作滑らかさペナルティ**: ステアリング等の急激な操作に対するペナルティ。

---

## 5. ロードマップ（段階的実装手順）

### ステップ1: テレメトリの拡張と動作確認 (Step 1a & 1b)
- **1a**: `payload.py` に `normalizedCarPosition`, `carCoordinates`, `trackSplineLength` を追加し、手動走行で値が正しく取得できるかを確認するスクリプトを作成します。
- **1b**: `fast_lane.ai` 等からサーキットのウェイポイント情報（CSV）を抽出・ロードするパーサースクリプトを作成します。

### ステップ2: 幾何計算共通ラッパー `BaseTrackingWrapper` の開発とテスト
- 幾何計算ロジック（最近傍探索、ローカル相対座標変換）を実装します。
- **ユニットテストの導入**: `pytest` を用いて、ACを起動しなくても幾何計算が正しく動作することを確認するユニットテストコードを作成します。

### ステップ3: 既存 wrapper のリファクタリングと回帰テスト
- `GripCircleWrapper` と `DriftCircleWrapper` を `BaseTrackingWrapper` 継承に書き換え、円旋回タスクが従来通り動作することを確認します。

### ステップ4: `CircuitLapWrapper` の開発
- サーキット専用の報酬、コースアウト/逆走判定、安全終了判定、およびセクションを段階的に伸ばすカリキュラム学習を実装します。

### ステップ5: 観測正規化の拡張とトレーニングスクリプトへの統合
- `NormalizeObservationWrapper` にサーキット用のスケールを追加します。
- `train_sac.py` に `AC_TRAIN_TASK = "circuit"` を追加し、学習を開始できるように統合します。
