# Physics

## 曲率ゆらぎの量子ディスコードとデコヒーレンス

インフレーション中の曲率ゆらぎがもつ量子ディスコードは、背景時空の進化と環境との相互作用によってどう変わるか。

[研究ノート（PDF）](quantum-discord/tex/models.pdf) · [フォルダの説明](quantum-discord/README.md) · [計算の再現手順と結果](quantum-discord/numerics/README.md) · [設計の記録](quantum-discord/docs/adr/)

スカラー場が急に減速する段階の間にホライズンを出る波数と、音速が変化する場合については、環境との相互作用を入れた計算をまだ行っていない。

## 複数場インフレーションの算術的テンソル幾何学と観測的制限

原始揺らぎの相関関数から、場の数や相互作用の構造をどこまで制限できるか。

1. [二つ目の場はどこに現れるか](multifield-inflation/01-two-sources.md) — 二場模型の三点・四点関数と観測上限
2. [地点、共有添字、局所線形写像](multifield-inflation/02-local-maps.md) — 補助平面の役割と、相関関数の線形発展との対応
3. [共有添字から観測量のランクへ](multifield-inflation/03-shared-response.md) — 須山・山口不等式と複数の短波長帯
4. [二場の運動方程式と質量比の逆問題](multifield-inflation/04-two-field.md) — 伝達行列、固定波数の応答、質量比と初期条件の縮退

[計算の再現手順と比較グラフ](multifield-inflation/two-field/README.md) · [数値結果](multifield-inflation/two-field/scan.csv)

二次ポテンシャルの模擬計算では、初期半径を変えると二帯域の応答を再現する質量比が複数残った。次はスペクトル指数を加えたときの局所的な識別可能性を Jacobian で調べる。
