# ac-memory-sender

Assetto Corsa の Shared Memory（Physics / Graphics）を読み取り、UDPでJSONテレメトリを送信するシンプルなPythonスクリプトです。

## 概要

- Shared Memory マップ名（Windows）
  - `Local\\acpmf_physics` または `acpmf_physics`
  - `Local\\acpmf_graphics` または `acpmf_graphics`
- 送信周期: 60Hz（`SEND_HZ = 60.0`）
- 送信形式: UDP + JSON（UTF-8）
- 現在の送信先: `sender.py` 内の `MAC_IP` と `UDP_PORT`

## 動作要件

- Windows
- Python 3.10+
- Assetto Corsa が起動中であること（Shared Memoryが有効）

## ファイル構成

- `sender.py`: Shared Memory読み取り・JSON生成・UDP送信
- `ac_shared_memory.py`: AC Shared Memory 構造体定義（ctypes）

## 使い方

1. 送信先を設定

   `sender.py` の `main()` 内で以下を環境に合わせて変更します。

   - `MAC_IP`（受信側PC/MacのIP）
   - `UDP_PORT`（受信側で待ち受けるポート）

2. Assetto Corsa を起動

3. 送信開始

```bash
python sender.py
```

停止は `Ctrl + C`。

## 送信データ

トップレベル互換フィールド（例）:

- `packetId`, `speedKmh`, `rpms`, `gear`
- `gas`, `brake`, `steerAngle`, `fuel`
- `session`, `position`, `completedLaps`
- `currentTime`, `lastTime`, `bestTime`
- `isInPit`, `isInPitLane`
- `brakeTemp`, `tyreCoreTemperature`
- `accG`, `wheelLoad`, `wheelSlip`, `suspensionTravel`, `localAngularVelocity`, `localVelocity`

拡張メタ情報:

- `_meta`
  - `schemaVersion`
  - `senderVersion`
  - `packetId`
  - `timestampMs`
- `flags`
  - `hasMissingFields`
- `telemetry`
  - `core`
  - `thermal`
  - `extended`
  - `phaseA`
  - `phaseB`
  - `phaseC`

## 注意点

- `gear` は AC 生値をダッシュボード向けに変換して送信しています（`physics.gear - 1`）。
- Shared Memory を開けない場合は、AC未起動またはアクセス不可の可能性があります。
- ローカルネットワーク外へ送信する場合は、Firewall / ルーター設定を確認してください。

## 今後の改善案

- 送信先IP/PortをCLI引数または環境変数化
- 送信対象フィールドのプリセット化
- 送信失敗時のリトライ・統計ログ追加
