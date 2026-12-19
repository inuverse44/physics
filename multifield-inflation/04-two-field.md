# 04　二場の運動方程式と質量比の逆問題

[ノート03](03-shared-response.md)の $\mathcal E_{ab}=\beta_a\beta_b$ に現れる応答を、二次ポテンシャルで試算した。**二つの波数帯の応答を合わせても、初期半径を変えると別の質量比が残った。** 以下は模擬計算で、観測による制限や完全な四点関数の計算は行っていない。

## 背景と仮定

換算 Planck 質量を 1 とし、正準運動項を持つ正の場 $\phi,\chi$ を考える。コードの mass_ratio は $\rho=m_\chi/m_\phi$ で、$\mu=\rho^2$ と区別する。

$$
V=\tfrac12m_\phi^2 D,\quad D=\phi^2+\mu\chi^2,\quad
(\phi,\chi)=r(\cos\theta,\sin\theta).
$$

増加する e-fold 数を $N$ とする。スローロール近似では $d(\phi,\chi)/dN=-2(\phi,\mu\chi)/D$。長波長 $q$ から短波長 $k$ のハッブル半径通過までに

$$
r_k^2=r_q^2-4\Delta N,\qquad
\chi_k=\chi_q(\phi_k/\phi_q)^\mu,\qquad
K=\ln(k/q)=\Delta N+\tfrac12\ln(D_k/D_q).
$$

固定した $\Delta N$ での変分は $\Gamma=A_k^{-1}A_q$、$A=\begin{pmatrix}\phi&\chi\\-\mu/\phi&1/\chi\end{pmatrix}$。コードでは $z=\phi_k/\phi_q$ を二分法で求める。

最終一様密度面の $r_f^2$ の初期条件依存性を無視して、残り膨張量を $\mathcal N\simeq r^2/4+\mathrm{const.}$ とした。従って $u$ は動径方向で、直交方向は角度方向となる。異質量では速度に直交するエントロピー方向と一般に異なる。同一初期面で $\delta N$ の Hessian だけを使えば $M=I/2$ なので須山・山口の等号が成立する。以下は短波長生成時の $H_k$ の変化も含む別の近似である。

## 固定波数での応答

主要なパワーを $\mathcal P_\zeta(k)\simeq m_\phi^2 D_k r_k^2/(96\pi^2)$ とし、$\epsilon_k=2(\phi_k^2+\mu^2\chi_k^2)/D_k^2$ と置く。固定 $\Delta N$ では $\partial\theta_k/\partial\theta_q=D_q\phi_k\chi_k/(\phi_q\chi_q D_k)$。固定した初期平坦面から局所的に $k=a_kH_k$ を満たすよう、通過時刻を $\delta N_k=-\delta\ln H_k|_{\Delta N}/(1-\epsilon_k)$ だけ動かすと

$$
\beta(K)=\frac1{r_q^2}\left.\partial_{\theta_q}\ln\mathcal P_\zeta(k)\right|_k
=\frac{1+2/r_k^2}{1-\epsilon_k}
\frac{2(\mu-1)}{r_q^2}\frac{D_q}{\phi_q\chi_q}
\left(\frac{\phi_k\chi_k}{D_k}\right)^2 .
$$

角度微分はラジアン。有限差分では初期角度をずらしても基準の $D_q$ を通過条件の分母に保つ。これは採用した主要項の通過時刻補正で、高次のスローロール計算ではない。同じ模型で

$$
n_s(q)=1-\frac{2\epsilon_q+4/r_q^2}{1-\epsilon_q}.
$$

背景と最終面については [Vernizzi & Wands](https://arxiv.org/abs/astro-ph/0603799)、時刻の異なる摂動の輸送と長波長極限は [Kenton & Mulryne の伝達行列](https://arxiv.org/abs/1507.08629)と[多点関数の議論](https://arxiv.org/abs/1605.03435)を参照。上の応答式と数値はこのノートで計算した。

## 逆問題の数値実験

基準は $(\rho,\theta_q,r_q)=(2,45^\circ,16)$。$K=4,8$ の $\beta$ は 0.00500934、0.00526783 となる。初期半径ごとにこの二値を再現する質量比と角度を、30通りの初期値から Newton 法で探索した。各半径で見つかった解は一つだが、大域的一意性は示していない。

| 初期半径 | 質量比 | 初期角度 | 3帯域目の対角成分の差 | $n_s(q)$ |
|---:|---:|---:|---:|---:|
| 14 | 1.705 | 48.45° | +0.263% | 0.95434 |
| 15 | 1.846 | 46.85° | +0.110% | 0.95905 |
| 16 | 2.000 | 45.00° | 基準 | 0.96273 |
| 17 | 2.165 | 42.96° | −0.085% | 0.96561 |
| 18 | 2.339 | 40.77° | −0.160% | 0.96785 |

差は $K=13$ の $\mathcal E_{33}=\beta(13)^2$ の基準に対する相対差。二帯域で一致させたのは $\beta$ で、個々の $F_a,T_{ab}$ は照合していない。各帯域は代表波数で近似した。初期半径を変えると残り膨張量も変わるので、同じ観測スケールに対応するかは再加熱史と合わせて確認する必要がある。

## 次に検証すること

1. $(\rho,\theta_q,r_q)$ から $(n_s,\beta(4),\beta(8))$ への Jacobian のランクを調べる。条件数は角度単位や誤差の取り方に依存するため、変数の尺度と観測共分散を明記する。
2. 最終面依存性を含む背景の数値積分と比較し、長波長交換近似や有限波数の補正が上の差より小さいか検証する。
3. $\mathcal E$ のランク検定を実測に近づけるため、非連結項の推定誤差、他チャネル、観測への射影を扱う。

[コード・再現手順](two-field/README.md) · [数値データ](two-field/scan.csv)
