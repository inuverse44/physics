# 曲率ゆらぎの量子ディスコードとデコヒーレンス

インフレーション中の曲率ゆらぎの量子ディスコードを調べるための計算と、その整理の文書。

このフォルダは、公開リポジトリ [quantum-discord-during-inflation](https://github.com/inuverse44/quantum-discord-during-inflation) を 2026-12-27 に履歴ごと取り込んだもので、以後の作業はここで行う。デコヒーレンスの計算とノートの書き直しは、公開リポジトリには入っていない。

Martin & Vennin (2016) の方程式 (30)–(32) を数値的に解き、スクイーズパラメータ (r, φ, θ) を求める。量子ディスコードは、そのうち r だけで決まる（同論文の式 (44)）。

| フォルダ・ファイル | 中身 |
|---|---|
| `numerics/` | Rust の数値計算（Radau IIA）と、CSV から図を描く matplotlib のスクリプト。使い方と結果は `numerics/README.md` |
| `lean/` | de Sitter の厳密解（`Squeeze/DeSitter.lean`）、Riccati 形の式（`Squeeze/Riccati.lean`）、デコヒーレンスを入れたときの det γ の式とディスコードの純粋極限（`Squeeze/Decoherence.lean`、`tex/models.tex` の付録 C）の Lean 4 による証明（Mathlib）。`lake build` で検査 |
| `tex/models.tex` | 模型の整理と導出の文書（LuaLaTeX。図は `numerics/fig/` を読む） |
| `tex/models.pdf` | `models.tex` を組んだ PDF |

## 組み方

このフォルダ（`quantum-discord/`）で実行する。

```bash
(cd numerics && cargo build --release)
(cd lean && lake exe cache get && lake build)
(cd tex && lualatex models.tex && lualatex models.tex)
```
