# 03　共有添字から観測量のランクへ

**問い**　原始三点・四点相関から、独立な長波長の生成源が最低いくつ必要かを調べられるか。

## 共有添字が数えるもの

[ノート02](02-local-maps.md)の Wick 縮約 $b^2 X_{12}Y_{13}X_{34}$ を $(12)\mid(34)$ に分ける。位置を有限個に離散化し、実共分散行列を $Y_{ij}=\sum_{\alpha=1}^d B_{i\alpha}B_{j\alpha}$ と分解する。非零固有値の平方根を固有ベクトルに掛けて列に取れば $d=\operatorname{rank}Y$ でよい。

$$
b^2 X_{12}Y_{13}X_{34}
=\sum_{\alpha=1}^d
(bX_{12}B_{1\alpha})(bX_{34}B_{3\alpha}).
$$

同じ番号を左右に渡すのが共有添字 $D_{AB}(d)=\sum_\alpha e_\alpha\otimes e_\alpha$ である。例えば $Y$ の対角が 5、非対角が 3 の二次行列なら、$B$ の列は $(2,2)^\top$ と $(1,-1)^\top$。一種類の場でも共通モードと差分モードが必要になる。ここで求めたのは一つの縮約の構成であり、四脚を独立に保った場合の最小幅は未決である。

## 須山・山口不等式から出発する

初期の場の揺らぎは独立なガウス場で同一のスペクトルを持つとし、平坦な場空間で同一初期面からの局所型 $\delta N$ 展開のツリー寄与を考える。膨張量の勾配を $v$、Hessian を $M$、$w=Mv$ とする。$v\ne0$ のとき

$$
u=\frac v{\|v\|},\quad s=\frac{w}{\|v\|^3},\quad
F=\frac65 f_{\rm NL}=u^\top s,\qquad
\tau_{\rm NL}=s^\top s.
$$

従って $\tau_{\rm NL}-F^2=\|s-Fu\|^2\ge0$。多場でも $Mv$ が $v$ に平行なら等号になる。[須山・山口の原論文、式 (19)](https://arxiv.org/abs/0709.2545)参照。以下ではこれを波数帯ごとの応答に拡張する。

## 同じ長波長を共有する複数の短波長帯

非零の長波数 $\boldsymbol q$ を固定し、$q\ll k_a$ となる短波長帯 $\mathcal B_a$ を取る。$[dk]=d^3k/(2\pi)^3$、$V_a=\int_{\mathcal B_a}[dk]$ とする。規格化した局所パワーの変動を

$$
X_a(\boldsymbol q)=\frac{1}{2V_a}\int_{\mathcal B_a}[dk]\,
\frac{\zeta_{\boldsymbol k}\zeta_{\boldsymbol q-\boldsymbol k}}{P_\zeta(k)}
$$

と置く。全体の運動量保存デルタ関数を除いてプライムを付け、実の相関を仮定する。

$$
F_a=\frac{\langle X_a\zeta_{\boldsymbol q}^*\rangle'}{P_\zeta(q)},\qquad
T_{ab}=\frac{\langle X_a X_b^*\rangle'_c}{P_\zeta(q)}.
$$

ここで $c$ は元の $\zeta$ の連結四点関数を取る操作。有限の帯域で共分散の半正定値性が保証されるのは、非連結の Wick 項を含めた行列である。差し引き後の $T$ に同じ性質を自動的には課せない。[Smith, LoVerde & Zaldarriaga](https://arxiv.org/abs/1108.1805) の局所パワー推定量と有限体積の議論を参照。

## 条件付きの下限

長波長の独立な確率変数 $Q$ を $n$ 個とし、共分散を $P_\zeta(q)I_n$ に規格化する。$\zeta_L=u^\top Q$、$\|u\|=1$、$\mathbb E[X_a\mid Q]\simeq s_a^\top Q$ とする。以下の $T$ はこの線形応答で説明される長波長交換成分に限る。全連結成分に適用するには、ほかの寄与が無視できるか分離できることが必要となる。

行列 $L$ の行に $u^\top,s_1^\top,\ldots,s_m^\top$ を並べると

$$
G=\begin{pmatrix}1&F^\top\\F&T\end{pmatrix}
=LL^\top=(L\otimes L)D_{AB}(n).
$$

左右が同じ写像であることから $G$ は半正定値となる。一般の ATG の制限では左右の写像は異なってもよい。制限関係から直接従うのはランクの上限である。

$$
\mathcal E=T-FF^\top,\qquad
\mathcal E_{ab}=(s_a-F_au)^\top(s_b-F_bu),\qquad
1+\operatorname{rank}\mathcal E=\operatorname{rank}G\le n .
$$

二場なら $s_a=F_au+\beta_a e_\perp$ なので $\mathcal E=\beta\beta^\top$。二帯域では

$$
(T_{11}-F_1^2)(T_{22}-F_2^2)=(T_{12}-F_1F_2)^2 .
$$

$\mathcal E$ から $\beta$ の全体符号は決まらない。ここで数えるのは固定した $q$ の独立な応答源で、場の数と結び付けるには一場一自由度などの仮定が要る。誤差を含む推定行列のランクを直接数えることもできない。

以上は通常の線形代数で得られる。補助平面の距離や算術的近似を使うことでさらに強い制約が得られるかは未解決である。

次は[二場の運動方程式と質量比の逆問題](04-two-field.md)に進む。
