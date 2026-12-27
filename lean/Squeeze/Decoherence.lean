import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Tactic

open Real

noncomputable section

namespace Squeeze

theorem hasDerivAt_det {γ₁₁ γ₁₂ γ₂₂ : ℝ → ℝ} {q g S N : ℝ}
    (h₁₁ : HasDerivAt γ₁₁ (2 * q * γ₁₂ N + 2 * g * γ₁₁ N) N)
    (h₁₂ : HasDerivAt γ₁₂ (q * (γ₂₂ N - γ₁₁ N)) N)
    (h₂₂ : HasDerivAt γ₂₂ (-2 * q * γ₁₂ N - 2 * g * γ₂₂ N + S) N) :
    HasDerivAt (fun n => γ₁₁ n * γ₂₂ n - γ₁₂ n ^ 2) (S * γ₁₁ N) N := by
  have h := HasDerivAt.sub (h₁₁.mul h₂₂) (h₁₂.pow 2)
  convert h using 1
  ring

def entropyF (x : ℝ) : ℝ :=
  (x + 1) / 2 * logb 2 ((x + 1) / 2) - (x - 1) / 2 * logb 2 ((x - 1) / 2)

def discord (σ D : ℝ) : ℝ :=
  entropyF σ - 2 * entropyF √D + entropyF ((σ + D) / (σ + 1))

theorem discord_pure (r : ℝ) :
    discord (cosh (2 * r)) 1 =
      cosh r ^ 2 * logb 2 (cosh r ^ 2) - sinh r ^ 2 * logb 2 (sinh r ^ 2) := by
  have hpos : cosh (2 * r) + 1 ≠ 0 := by
    have := cosh_pos (2 * r)
    linarith
  have h1 : (cosh (2 * r) + 1) / 2 = cosh r ^ 2 := by
    have hc := cosh_two_mul r
    have hs := cosh_sq_sub_sinh_sq r
    linarith
  have h2 : (cosh (2 * r) - 1) / 2 = sinh r ^ 2 := by
    have hc := cosh_two_mul r
    have hs := cosh_sq_sub_sinh_sq r
    linarith
  have he1 : entropyF 1 = 0 := by
    simp [entropyF]
  unfold discord
  rw [sqrt_one, div_self hpos, he1]
  simp only [mul_zero, sub_zero, add_zero]
  unfold entropyF
  rw [h1, h2]

end Squeeze
