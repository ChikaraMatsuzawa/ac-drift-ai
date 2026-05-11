import csv
import matplotlib.pyplot as plt

log_file = "artifacts/logs/sac/monitor.csv"

rewards = []
lengths = []

try:
    with open(log_file, 'r') as f:
        reader = csv.reader(f)
        # SB3の monitor.csv は1行目がメタデータ（コメント）、2行目がヘッダー(r, l, t)
        next(reader) 
        headers = next(reader)
        for row in reader:
            if len(row) >= 2:
                rewards.append(float(row[0]))
                lengths.append(float(row[1]))
except FileNotFoundError:
    print(f"エラー: {log_file} が見つかりません。")
    print("学習が開始されていないか、1エピソードも完了していません。")
    exit(1)
except Exception as e:
    print(f"読み込みエラー: {e}")
    exit(1)

if not rewards:
    print("データが空です。学習が1エピソードも完了していません。")
    exit(1)

# 移動平均を計算する関数（グラフを滑らかにするため）
def moving_average(data, window_size=10):
    res = []
    for i in range(len(data)):
        start = max(0, i - window_size + 1)
        res.append(sum(data[start:i+1]) / (i - start + 1))
    return res

r_smooth = moving_average(rewards)
l_smooth = moving_average(lengths)

plt.figure(figsize=(12, 5))

# 報酬（スコア）のグラフ
plt.subplot(1, 2, 1)
plt.plot(rewards, alpha=0.2, color='gray', label='Raw Reward')
plt.plot(r_smooth, color='red', label='Moving Average (10)')
plt.title("Learning Curve (Reward)")
plt.xlabel("Episode")
plt.ylabel("Score")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# 生存時間（ステップ数）のグラフ
plt.subplot(1, 2, 2)
plt.plot(lengths, alpha=0.2, color='gray', label='Raw Steps')
plt.plot(l_smooth, color='blue', label='Moving Average (10)')
plt.title("Episode Length (Survival Steps)")
plt.xlabel("Episode")
plt.ylabel("Steps")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("learning_curve.png")
print(f"グラフを生成しました: learning_curve.png (エピソード数: {len(rewards)})")
