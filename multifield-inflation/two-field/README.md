# 二場模型の応答を再現する

[導出と結果](../04-two-field.md) · [出力 CSV](scan.csv) · [比較グラフの HTML](beta.html)

## 実行

Python 3 の標準ライブラリだけを使う。リポジトリのルートで以下を実行する。

```sh
cd multifield-inflation/two-field
python3 -B -m unittest -v
python3 -B inverse_beta.py
```

2行目は基準値、等質量極限、固定波数での有限差分、保存した CSV との一致を検査する。3行目は CSV を標準出力に書く。再生成する場合は別名で保存して比較できる。

```sh
python3 -B inverse_beta.py > /tmp/two-field-scan.csv
diff -u scan.csv /tmp/two-field-scan.csv
```

環境によって浮動小数点の末尾に差が出る場合はテストの許容差を参照する。有限差分は同じ背景方程式を用いるので、物理的な近似の妥当性までは検証しない。

## 何を変えているか

- [beta.html](beta.html) をローカルのブラウザで開くと、初期半径を 16 に固定して質量比と初期角度を変えられる。外部通信は不要。初期表示では基準と別の模型が K = 4 付近で交差する。
- [inverse_beta.py](inverse_beta.py) は半径も変え、K = ln(k/q) が 4 と 8 の二つの応答を合わせる。適用範囲はこの実験で用いるスローロール枝。角度は度で入力する。
- [scan.csv](scan.csv) の mass_ratio は質量比、beta4 と beta8 は応答、E33_K13 は K = 13 の応答の二乗、E33_delta_percent はその基準からの差（%）、ns_q は長波長側のスペクトル指数。roots_found は探索で見つかった異なる解の数。基準行の微小な差は丸め誤差。
