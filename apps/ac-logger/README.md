# ac-logger

Assetto Corsa shared memory (Physics / Graphics) を読み取り、UDP送信せずローカルファイルへ保存するロガーです。

## 特徴

- 保存形式: JSON Lines (`.jsonl`)
- 既定サンプリング: 60Hz
- 欠損最小化設定: 1フレームごとに `flush()` + `fsync()`
- 共有メモリ未接続時は自動リトライ
- `Ctrl+C` / `SIGTERM` で安全終了

## 動作要件

- Windows
- Python 3.10+
- Assetto Corsa 起動中（shared memory有効）

WSL/Linux の Python からは AC の Windows named shared memory にアクセスできません。
PowerShell または cmd で Windows Python を使って実行してください。

## 実行

```bash
python logger.py
```

または

```bash
python __main__.py
```

### 主な引数

- `--output-dir` (default: `logs`)
- `--filename-prefix` (default: `ac_telemetry`)
- `--sampling-hz` (default: `60.0`)
- `--fsync-every-frames` (default: `1`)
- `--reconnect-interval-sec` (default: `1.0`)

例:

```bash
python logger.py --output-dir logs --fsync-every-frames 1
```

## 出力ファイル

ファイル名は以下形式で生成されます。

- `ac_telemetry_YYYYMMDD_HHMMSS.jsonl`

1行が1レコードのJSONです。`ac-memory-sender` と同等のトップレベル互換フィールドと `telemetry` 拡張オブジェクトを含みます。

## 欠損最小化メモ

- 既定値 `--fsync-every-frames 1` は安全性重視です。
- I/O負荷を下げる場合のみ、`--fsync-every-frames` を増やしてください（その分、異常終了時に直近データ欠損リスクが増えます）。
