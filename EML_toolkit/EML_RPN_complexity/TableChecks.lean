import EML.Complex.Arith
import EML.Real.Continuity
import EML.ExpLog

/- Replays the replacements in Tables 11 and 12 on the actual partial
   evaluators of the paper. All lengths count the expanded tree. -/
namespace TableChecks

open Complex EML Term XC

variable {n : ℕ} {a : Fin n → ℂ} {s t : Term n} {u v : ℂ} {x y : ℝ}

def invReal (t : Term n) := E (S (eml t t) (E t))
def q : Term n := eml one (E (E (E one)))
def shift : Term n := eml one q
def invC (t : Term n) := E (S (eml (L shift) t) shift)
def logBase (s t : Term n) :=
  eml (eml (L t) (L s)) (E (E (eml (L (L (eml t t))) (L s))))

lemma gap (hy : 0 < y) : 1 < Real.exp y - Real.log y := by
  linarith [Real.add_one_le_exp y, Real.log_le_sub_one_of_pos hy]

lemma safeReal (hx : x ≠ 0) : exp (x : ℂ) - log x ≠ 0 := by
  rcases hx.lt_or_gt with h|h
  · apply ne_zero_of_im_ne_zero
    have ha : arg (x : ℂ) = Real.pi := arg_eq_pi_iff.mpr (by simp [h])
    simp [exp_im, log_im, ha, Real.pi_ne_zero]
  · rw [← ofReal_exp, ← ofReal_log h.le, ← ofReal_sub]
    exact ofReal_ne_zero.mpr (by linarith [gap h])

theorem eval_invReal (hs : eval s a = some (x : ℂ)) (hx : x ≠ 0) :
    eval (invReal s) a = some (1 / (x : ℂ)) := by
  have hn := ofReal_ne_zero.mpr hx
  have h := eval_S_defined (eval_eml hs hs hn) (eval_E hs) (safeReal hx)
  refine eval_congr (eval_E h) ?_
  rw [exp_sub, exp_sub, exp_log hn, exp_log (exp_ne_zero _)]
  field_simp [exp_ne_zero]

lemma eval_q : eval (q : Term n) a =
    some ((Real.exp 1 - Real.exp (Real.exp 1) : ℝ) : ℂ) := by
  have h := eval_eml (eval_one (a := a)) (eval_E (eval_E eval_const_e)) (exp_ne_zero _)
  refine eval_congr h ?_
  rw [← ofReal_exp, ← ofReal_exp, ← ofReal_log (Real.exp_pos _).le, Real.log_exp]
  simp

lemma shift_spec : ∃ c : ℂ, eval (shift : Term n) a = some c ∧ c.im = -Real.pi := by
  have hq : Real.exp 1 - Real.exp (Real.exp 1) < 0 := by
    linarith [Real.add_one_le_exp (Real.exp 1)]
  have ha : arg ((Real.exp 1 - Real.exp (Real.exp 1) : ℝ) : ℂ) = Real.pi :=
    arg_eq_pi_iff.mpr ⟨by rw [ofReal_re]; exact hq, ofReal_im _⟩
  exact ⟨_, eval_eml eval_one eval_q (ofReal_ne_zero.mpr hq.ne),
    by rw [sub_im, log_im, ha]; simp [exp_im]⟩

theorem eval_invC (ht : eval t a = some u) (hu : u ≠ 0) :
    eval (invC t) a = some (1 / u) := by
  obtain ⟨c,hc,hi⟩ := shift_spec (a := a)
  have hn : c ≠ 0 := ne_zero_of_im_ne_zero (by rw [hi]; exact neg_ne_zero.mpr Real.pi_ne_zero)
  have hw : c - log u ≠ 0 := by
    apply ne_zero_of_im_ne_zero
    rw [sub_im,hi,log_im]
    linarith [neg_pi_lt_arg u]
  have h := eval_eml (eval_L hc hn) ht hu
  rw [exp_Lval hn] at h
  refine eval_congr (eval_E (eval_S_defined h hc hw)) ?_
  rw [exp_sub, exp_sub, exp_log hu, exp_log (exp_ne_zero _)]
  field_simp [exp_ne_zero]

theorem eval_expMinus (ht : eval t a = some u) :
    eval (invC (E t)) a = some (exp (-u)) := by
  rw [exp_neg, ← one_div]
  exact eval_invC (eval_E ht) (exp_ne_zero _)

lemma posLog (hs : eval s a = some (x : ℂ)) (hx : 0 < x) (h1 : x ≠ 1) :
    eval (L s) a = some (Real.log x) ∧ (Real.log x : ℂ) ≠ 0 :=
  ⟨eval_L_pos hs hx, ofReal_ne_zero.mpr (Real.log_ne_zero.mpr ⟨hx.ne',h1,by linarith⟩)⟩

lemma expQuotient (hs : eval s a = some u) (ht : eval t a = some v)
    (hu : u ≠ 0) (hv : v ≠ 0) :
    eval (E (eml (L s) t)) a = some (exp u / v) := by
  refine eval_congr (eval_E (eval_eml (eval_L hs hu) ht hv)) ?_
  rw [exp_Lval hu, exp_sub, exp_log hv]

theorem eval_logBase (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ))
    (hx : 0 < x) (h1 : x ≠ 1) (hy : 0 < y) :
    eval (logBase s t) a = some ((Real.log y / Real.log x : ℝ) : ℂ) := by
  obtain ⟨hd,hne⟩ := posLog hs hx h1
  have hA := eval_eml (eval_L ht (ofReal_ne_zero.mpr hy.ne')) hd hne
  rw [exp_Lval (ofReal_ne_zero.mpr hy.ne')] at hA
  have hB := eval_eml ht ht (ofReal_ne_zero.mpr hy.ne')
  rw [← ofReal_exp, ← ofReal_log hy.le, ← ofReal_sub] at hB
  have hb := gap hy
  obtain ⟨hL,hL0⟩ := posLog hB (by linarith) hb.ne'
  have hD := expQuotient hL hd hL0 hne
  rw [← ofReal_exp, Real.exp_log (by linarith : 0 < Real.exp y - Real.log y),
    ← ofReal_div] at hD
  refine eval_congr (eval_eml hA (eval_E hD) (exp_ne_zero _)) ?_
  rw [log_exp (by simp [Real.pi_pos]) (by simp [Real.pi_pos.le]), exp_sub, exp_log hne,
    ← ofReal_exp]
  push_cast
  ring

-- Short multiplication and division in the two-infinity semantics.
def prodX (s t : Term n) := E (eml one (E (eml (L (eml one s)) t)))
def divX (s t : Term n) := E (S (eml one t) (eml one s))
def negLog (t : Term n) := eml const_ninf t

lemma oneZero (hs : evalX s a = some (num 0)) :
    evalX (eml one s) a = some pinf := by
  rw [evalX_eml evalX_one hs]
  simp [EMLop]

lemma eval_prodX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (prodX s t) a = some (num (u*v)) := by
  have finish (r : Term n) (h : evalX r a = some pinf) :
      evalX (E (eml one (E r))) a = some (num 0) := by
    apply evalX_E_ninf
    rw [evalX_eml evalX_one (evalX_E_pinf h)]
    rfl
  by_cases hu : u = 0
  · subst u
    rw [zero_mul]
    apply finish
    rw [evalX_eml (evalX_L_pinf (oneZero hs)) ht]
    rfl
  have h : evalX (eml one s) a = some (num (exp 1 - log u)) := by
    rw [evalX_eml evalX_one hs, EMLop_num hu]
  by_cases hv : v = 0
  · subst v
    rw [mul_zero]
    apply finish
    by_cases hz : exp 1 - log u = 0
    · rw [hz] at h
      rw [evalX_eml (evalX_L_zero h) ht]
      simp [EMLop]
    · rw [evalX_eml (evalX_L h hz) ht]
      simp [EMLop]
  have h1 := evalX_E (evalX_eml_L h ht hv)
  have h2 : evalX (eml one (E (eml (L (eml one s)) t))) a =
      some (num (exp 1 - log (exp (exp 1 - log u - log v)))) := by
    rw [evalX_eml evalX_one h1, EMLop_num (exp_ne_zero _)]
  refine evalX_congr (evalX_E h2) ?_
  congr 1
  rw [exp_sub, exp_log (exp_ne_zero _), exp_sub, exp_sub, exp_log hu, exp_log hv]
  field_simp [exp_ne_zero]

lemma eval_divX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v))
    (hv : v ≠ 0) : evalX (divX s t) a = some (num (u/v)) := by
  have h : evalX (eml one t) a = some (num (exp 1 - log v)) := by
    rw [evalX_eml evalX_one ht, EMLop_num hv]
  by_cases hu : u = 0
  · subst u
    rw [zero_div]
    apply evalX_E_ninf
    unfold S
    by_cases hz : exp 1 - log v = 0
    · rw [hz] at h
      rw [evalX_eml (evalX_L_zero h) (evalX_E_pinf (oneZero hs))]
      rfl
    · rw [evalX_eml (evalX_L h hz) (evalX_E_pinf (oneZero hs))]
      rfl
  have h' : evalX (eml one s) a = some (num (exp 1 - log u)) := by
    rw [evalX_eml evalX_one hs, EMLop_num hu]
  refine evalX_congr (evalX_E (evalX_eml_L h (evalX_E h') (exp_ne_zero _))) ?_
  congr 1
  rw [exp_sub, exp_log (exp_ne_zero _), exp_sub, exp_sub, exp_log hv, exp_log hu]
  field_simp [exp_ne_zero]

theorem eval_logBaseX (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ))
    (hx : 0 < x) (h1 : x ≠ 1) (hy : 0 < y) :
    evalX (divX (L t) (L s)) a = some (num ((Real.log y / Real.log x : ℝ) : ℂ)) := by
  obtain ⟨hd,hne⟩ := posLog hs hx h1
  rw [ofReal_div]
  exact eval_divX (evalX_of_eval (eval_L_pos ht hy)) (evalX_of_eval hd) hne

theorem eval_logComplexX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v))
    (hu : u ≠ 0) (h1 : u ≠ 1) (hv : v ≠ 0) :
    evalX (divX (negLog t) (negLog s)) a = some (num (log v / log u)) := by
  have h : evalX (negLog s) a = some (num (-log u)) := by
    rw [negLog, evalX_eml evalX_const_ninf hs]
    simp [EMLop,hu]
  have h' : evalX (negLog t) a = some (num (-log v)) := by
    rw [negLog, evalX_eml evalX_const_ninf ht]
    simp [EMLop,hv]
  have hn : log u ≠ 0 := by
    intro he
    have := exp_log hu
    rw [he,exp_zero] at this
    exact h1 this.symm
  refine evalX_congr (eval_divX h' h (neg_ne_zero.mpr hn)) ?_
  congr 1
  ring

def shortNeg : Term n := negLog (E one)
def rot : Term n := L shortNeg
def turn : Term n := eml (eml one shift) (E (E (eml one shift)))
def rotated (s t : Term n) := S (prodX rot (S s t)) (prodX rot (S t t))
def mean (s t : Term n) := divX (rotated (prodX shortNeg s) t) turn

lemma eval_shortNeg : evalX (shortNeg : Term n) a = some (num (-1)) := by
  rw [shortNeg, negLog, evalX_eml evalX_const_ninf (evalX_E evalX_one)]
  simp [EMLop, exp_ne_zero, log_exp (by simp [Real.pi_pos] : -Real.pi < (1:ℂ).im)
    (by simp [Real.pi_pos.le])]

lemma eval_rot : evalX (rot : Term n) a = some (num (-(Real.pi * I))) := by
  refine evalX_congr (evalX_L eval_shortNeg (by norm_num)) ?_
  rw [Lval_of_negReal (by simp) (by simp), log_neg_one]
  congr 1
  ring

lemma expBounds :
    12 < Real.exp (Real.exp 1) ∧ Real.exp (Real.exp 1) < 27 := by
  have he := Real.exp_one_gt_d9
  have hf := Real.exp_one_lt_d9
  constructor
  · have h := Real.add_one_le_exp (Real.exp 1 - (1+1))
    rw [Real.exp_sub, Real.exp_add, le_div_iff₀ (by positivity)] at h
    have hh : 12 < (1.7:ℝ) * (2.7 * 2.7) := by norm_num
    apply lt_of_lt_of_le _ h
    exact hh.trans (by gcongr <;> linarith)
  · calc
      _ < Real.exp (1+1+1) := Real.exp_lt_exp.mpr (by linarith)
      _ < 3*3*3 := by rw [Real.exp_add,Real.exp_add]; gcongr <;> linarith
      _ = 27 := by norm_num

lemma shift_re {c : ℂ} (hc : eval (shift : Term n) a = some c) :
    0 < c.re ∧ c.re < 1 := by
  have he := Real.exp_one_gt_d9
  have hf := Real.exp_one_lt_d9
  have h := expBounds.1
  have hq : Real.exp 1 - Real.exp (Real.exp 1) < 0 := by linarith
  have hdef := eval_eml (eval_one (a := a)) eval_q (ofReal_ne_zero.mpr hq.ne)
  rw [shift, hdef, Option.some.injEq] at hc
  subst c
  rw [sub_re,log_re,norm_real,Real.norm_eq_abs,abs_of_neg hq,neg_sub]
  have hr : (exp 1).re = Real.exp 1 := by simp [exp_re]
  rw [hr]
  have hp : 0 < Real.exp (Real.exp 1) - Real.exp 1 := by linarith
  have hl := (Real.log_lt_iff_lt_exp hp).2 (by linarith :
    Real.exp (Real.exp 1) - Real.exp 1 < Real.exp (Real.exp 1))
  have hu : Real.exp 1 - 1 < Real.log (Real.exp (Real.exp 1) - Real.exp 1) := by
    rw [Real.lt_log_iff_exp_lt hp, Real.exp_sub, div_lt_iff₀ (Real.exp_pos _)]
    nlinarith
  constructor <;> linarith

lemma eval_turn : eval (turn : Term n) a = some (2 * Real.pi * I) := by
  obtain ⟨c,hc,hi⟩ := shift_spec (a := a)
  have hn : c ≠ 0 := ne_zero_of_im_ne_zero (by rw [hi]; exact neg_ne_zero.mpr Real.pi_ne_zero)
  have h := eval_E (eval_eml eval_one hc hn)
  rw [exp_sub,exp_log hn] at h
  have him : (exp (exp 1) / c).im = Real.exp (Real.exp 1) * Real.pi / normSq c := by
    have he : exp (exp 1) = ((Real.exp (Real.exp 1) : ℝ) : ℂ) := by simp
    rw [he, div_im, hi, ofReal_im, ofReal_re]
    ring
  have hc' := shift_re hc
  have ha : normSq c < 12 := by
    rw [normSq_apply,hi]
    nlinarith [Real.pi_lt_d2,Real.pi_pos]
  have hb : 9 < normSq c := by
    rw [normSq_apply,hi]
    nlinarith [Real.pi_gt_three, sq_nonneg c.re]
  have hp : 0 < normSq c := by linarith
  have hl : Real.pi < (exp (exp 1) / c).im := by
    rw [him, lt_div_iff₀ hp, mul_comm Real.pi]
    exact mul_lt_mul_of_pos_right (ha.trans expBounds.1) Real.pi_pos
  have hu : (exp (exp 1) / c).im < 3 * Real.pi := by
    rw [him, div_lt_iff₀ hp]
    nlinarith [mul_lt_mul_of_pos_right expBounds.2 Real.pi_pos,
      mul_lt_mul_of_pos_right hb Real.pi_pos]
  have h2 := eval_eml (eval_eml eval_one hc hn) (eval_E h) (exp_ne_zero _)
  rw [exp_sub,exp_log hn] at h2
  refine eval_congr h2 ?_
  rw [log_exp_shift _ 1 (by push_cast; linarith) (by push_cast; linarith)]
  push_cast
  ring

lemma eval_rotated (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (rotated s t) a = some (num (-(Real.pi * I) * (u-v))) := by
  have h := evalX_S (eval_prodX eval_rot (evalX_S hs ht)) (eval_prodX eval_rot (evalX_S_self ht))
  have h0 : (-(Real.pi * I) * (2 * Real.pi * I * unw v) : ℂ).im = 0 := by
    simp [mul_im,mul_re]
  rw [unw_of_im_eq_zero h0] at h
  refine evalX_congr h ?_
  congr 1
  push_cast
  ring

theorem eval_mean (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (mean s t) a = some (num ((u+v)/2)) := by
  have hn : (2 * Real.pi * I : ℂ) ≠ 0 := by
    exact mul_ne_zero (mul_ne_zero two_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero)) I_ne_zero
  refine evalX_congr (eval_divX (eval_rotated (eval_prodX eval_shortNeg hs) ht)
    (evalX_of_eval eval_turn) hn) ?_
  congr 1
  rw [div_eq_div_iff hn two_ne_zero]
  ring

-- The two obstructions in the finite search for reciprocal and exp(-z).
-- Pick an exponential fixed point in the principal strip by the IVT.
theorem fixed_point : ∃ z : ℂ, z ≠ 0 ∧ exp z = z ∧ log z = z := by
  let f (t : ℝ) := Real.exp (t * Real.cos t / Real.sin t) * Real.sin t - t
  have hp := Real.pi_pos
  have hs : ∀ t ∈ Set.Icc (Real.pi / 4) (Real.pi / 2), 0 < Real.sin t :=
    fun t ht => Real.sin_pos_of_pos_of_lt_pi (by linarith [ht.1]) (by linarith [ht.2])
  have hc : ContinuousOn f (Set.Icc (Real.pi / 4) (Real.pi / 2)) := by
    exact ((((continuousOn_id.mul Real.continuous_cos.continuousOn).div
      Real.continuous_sin.continuousOn (fun t ht => (hs t ht).ne')).rexp).mul
      Real.continuous_sin.continuousOn).sub continuousOn_id
  have h1 : f (Real.pi / 2) ≤ 0 := by
    simp [f]
    linarith [Real.pi_gt_three]
  have h2 : 0 ≤ f (Real.pi / 4) := by
    have h : 1 < Real.sqrt 2 := by nlinarith [Real.sq_sqrt (by norm_num : (0:ℝ) ≤ 2),Real.sqrt_nonneg 2]
    have h' : (0 : ℝ) < Real.sqrt 2 / 2 := by positivity
    unfold f
    rw [Real.cos_pi_div_four,Real.sin_pi_div_four,mul_div_cancel_right₀ _ h'.ne']
    nlinarith [Real.add_one_le_exp (Real.pi/4),Real.pi_lt_four,
      mul_pos (Real.exp_pos (Real.pi/4)) (sub_pos.mpr h)]
  obtain ⟨t,ht,he⟩ := intermediate_value_Icc' (by linarith) hc (show 0 ∈ Set.Icc _ _ from ⟨h1,h2⟩)
  let r := t * Real.cos t / Real.sin t
  have hi : Real.exp r * Real.sin t = t := sub_eq_zero.mp he
  have hr : Real.exp r * Real.cos t = r := by
    unfold r at *
    rw [eq_div_iff (hs t ht).ne']
    linear_combination Real.cos t * hi
  let z : ℂ := ⟨r,t⟩
  have hz : exp z = z := Complex.ext (by rw [exp_re]; exact hr) (by rw [exp_im]; exact hi)
  refine ⟨z, hz ▸ exp_ne_zero z, hz, ?_⟩
  have hh := log_exp (x := z) (by change -Real.pi < t; linarith [ht.1])
    (by change t ≤ Real.pi; linarith [ht.2])
  rwa [hz] at hh

-- For a,b chosen independently from 1,z, the four surviving tree shapes
-- are E(S_a(eml(b,t),E(b))), t=z or E(z). The right input of eml(a,_)
-- in L_a is zero at the point chosen for b.
def candidate (a b t : Term n) :=
  E (eml (eml a (E (eml a (eml b t)))) (E (E b)))

lemma candidate_fails (r : Term n) (hb : eval s a = some u) (ht : eval t a = some v)
    (hv : v ≠ 0) (he : exp u = log v) : eval (candidate r s t) a = none := by
  have h := eval_eml hb ht hv
  rw [he, sub_self] at h
  exact eval_eml_undef_left (eval_eml_undef_left (eval_eml_undef_right
    (eval_eml_undef_left (eval_eml_log_zero h))))

theorem obstructions : ∃ z : ℂ, z ≠ 0 ∧ exp z = log z ∧ exp z = log (exp z) := by
  obtain ⟨z,hz,h,h'⟩ := fixed_point
  exact ⟨z,hz,h.trans h'.symm, by rw [h,h']⟩

-- Existing construction from the Astra revision checks.
/-! Table 11. One extended-real term for the union of the two domains.
The exponent r = max x y is positive there. Use Appendix C for x^r,
then Appendix B for the correction factor r^(y-r). -/

def powerIncludingZero {n : ℕ} (s t : Term n) : Term n :=
  Wmul1b (P1c s (Wmax1c s t))
    (Wpow1b (Wmax1c s t) (Wsub1b t (Wmax1c s t)))

theorem powerIncludingZero_correct {n : ℕ} {a : Fin n → ℝ} {s t : Term n} {x y : ℝ}
    (hs : ValE a s x) (ht : ValE a t y) (h : 0 < x ∨ x = 0 ∧ 0 < y) :
    ValE a (powerIncludingZero s t) (x ^ y) := by
  have hV := strictVal_evalE a
  have hr : ValE a (Wmax1c s t) (max x y) := evalE_Wmax1c hs ht
  have hp : 0 < max x y :=
    h.elim (fun hx => hx.trans_le (le_max_left _ _)) (fun hz => hz.2.trans_le (le_max_right _ _))
  have hfirst : ValE a (P1c s (Wmax1c s t)) (x ^ max x y) := by
    rcases h with hx | ⟨rfl, _⟩
    · exact val_P1c hV hs hr hx hp
    · rw [Real.zero_rpow hp.ne']
      exact evalE_P1c_zero hs hr hp
  have hsecond := val_Wpow1b hV hr (val_Wsub1b hV ht hr) hp
  refine val_congr (val_Wmul1b hV hfirst hsecond) ?_
  rcases le_total x y with hxy | hyx
  · rw [max_eq_right hxy, sub_self, Real.rpow_zero, mul_one]
  · rw [max_eq_left hyx] at hp ⊢
    rw [← Real.rpow_add hp, add_sub_cancel]


-- Compressed form of the same identity used by power.py.
-- The arguments r, b and j stand for the three real subterms
-- max(x,y), (y-max(x,y))*log(max(x,y)), and 1/max(x,y).
def powerCore (s r b j : Term n) :=
  E (F1b (Wadd1b s (L r)) (F1b (eml (L (L (U1c s))) j) b))

theorem eval_powerCore {p : Fin n → ℝ} {r b j : Term n} (hs : ValE p s x)
    (hr : ValE p r (max x y)) (hb : ValE p b ((y-max x y)*Real.log (max x y)))
    (hj : ValE p j (max x y)⁻¹) (h : 0 < x ∨ x = 0 ∧ 0 < y) :
    ValE p (powerCore s r b j) (x^y) := by
  have hV := strictVal_evalE p
  have hp : 0 < max x y :=
    h.elim (fun hx => hx.trans_le (le_max_left _ _)) (fun hz => hz.2.trans_le (le_max_right _ _))
  have hc := val_Wadd1b hV hs (val_L hV hr hp)
  rcases h with hx | ⟨rfl, hy⟩
  · have hu := val_U1c hV hs hx
    have hg := gap hx
    have hu0 : 0 < Real.exp x - Real.log x := by linarith
    have hl := Real.log_pos hg
    have hd := hV.eml (val_L hV (val_L hV hu hu0) hl) hj (inv_pos.mpr hp)
    refine val_congr (val_E hV (val_F1b hV hc (val_F1b hV hd hb))) ?_
    rw [Real.exp_add,Real.exp_log hp,Real.exp_log hl,Real.log_inv,sub_neg_eq_add,
        Real.exp_add,Real.exp_log hu0,Real.exp_log hp,Real.rpow_def_of_pos hx]
    congr 1
    rcases le_total x y with hxy|hyx
    · rw [max_eq_right hxy]; ring
    · rw [max_eq_left hyx]; ring
  · have hU : evalE (U1c s) p = some ⊤ := by
      rw [U1c, evalE_eml hs hs, emlE_right_zero]
    have hd : evalE (eml (L (L (U1c s))) j) p = some ⊤ := by
      rw [evalE_eml (evalE_L_top (evalE_L_top hU)) hj, emlE_top_coe (inv_pos.mpr hp)]
    have hf : evalE (F1b (eml (L (L (U1c s))) j) b) p = some ⊤ := by
      rw [F1b,evalE_eml hd (val_E hV hb), emlE_top_coe (Real.exp_pos _)]
    rw [Real.zero_rpow hy.ne']
    exact evalE_E_bot (evalE_F1b_top hc hf)

def nodes : Term n → ℕ
 | one | var _ => 1
 | eml p r => nodes p + nodes r + 1

def tx : Term 2 := var 0
def ty : Term 2 := var 1


-- Direct substitutions in the same terms.
def ratioExp (s t : Term n) := S (eml t t) (eml t s)
def quotReal (s t : Term n) :=
  eml (ratioExp (E s) t) (E (E (ratioExp (eml s (E s)) t)))

lemma eval_ratioExp (hs : eval s a = some u) (ht : eval t a = some (y : ℂ))
    (hu : u ≠ 0) (hy : y ≠ 0) :
    eval (E (ratioExp s t)) a = some (u / (y : ℂ)) := by
  have hn := ofReal_ne_zero.mpr hy
  have h := eval_S_defined (eval_eml ht ht hn) (eval_eml ht hs hu) (safeReal hy)
  refine eval_congr (eval_E h) ?_
  rw [exp_sub, exp_log (exp_ne_zero _), exp_sub, exp_sub, exp_log hn, exp_log hu]
  field_simp [exp_ne_zero]

def minusReal (s : Term n) := S (eml s (E s)) (E s)
lemma eval_gap (hs : eval s a = some (x : ℂ)) :
    eval (eml s (E s)) a = some ((Real.exp x - x : ℝ) : ℂ) := by
  refine eval_congr (eval_eml hs (eval_E hs) (exp_ne_zero _)) ?_
  rw [log_exp (neg_pi_lt_ofReal_im x) (ofReal_im_le_pi x)]
  simp

theorem eval_quotReal (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ))
    (hy : y ≠ 0) : eval (quotReal s t) a = some ((x / y : ℝ) : ℂ) := by
  have hA := eval_ratioExp (eval_E_real hs) ht (ofReal_ne_zero.mpr (Real.exp_pos _).ne') hy
  have hB := eval_ratioExp (eval_gap hs) ht
    (ofReal_ne_zero.mpr (by linarith [Real.add_one_le_exp x])) hy
  rw [← ofReal_div] at hB
  have h : ∃ z, eval (ratioExp (E s) t) a = some z ∧ exp z = Real.exp x / (y : ℂ) := by
    cases h : eval (ratioExp (E s) t) a with
    | none => rw [E, eval_eml_undef_left h] at hA; contradiction
    | some z =>
      have he := eval_E h
      rw [hA] at he
      exact ⟨z,rfl,(Option.some.inj he).symm⟩
  obtain ⟨z,hz,he⟩ := h
  refine eval_congr (eval_eml hz (eval_E hB) (exp_ne_zero _)) ?_
  rw [he, log_exp (neg_pi_lt_ofReal_im _) (ofReal_im_le_pi _)]
  push_cast
  ring

theorem eval_minusReal (hs : eval s a = some (x : ℂ)) :
    eval (minusReal s) a = some (-(x : ℂ)) := by
  refine eval_congr (eval_S_real (eval_gap hs) (eval_E_real hs)
    (ofReal_ne_zero.mpr (by linarith [Real.add_one_le_exp x]))) ?_
  push_cast
  ring

theorem eval_plusReal (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ)) :
    eval (Wadd1b s t) a = some ((x + y : ℝ) : ℂ) := by
  have h := eval_S_real (eval_gap hs) ht (ofReal_ne_zero.mpr (by linarith [Real.add_one_le_exp x]))
  rw [← ofReal_sub] at h
  refine eval_congr (eval_eml hs (eval_E h) (exp_ne_zero _)) ?_
  rw [log_exp (neg_pi_lt_ofReal_im _) (ofReal_im_le_pi _)]
  push_cast
  ring

def diffX (s t : Term n) := divX (rotated s t) rot
def plusX (s t : Term n) := divX (rotated (prodX shortNeg s) t) (prodX shortNeg rot)
def plusOneX (s : Term n) := S s shortNeg

theorem eval_diffX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (diffX s t) a = some (num (u-v)) := by
  have hn : (-(Real.pi * I) : ℂ) ≠ 0 :=
    neg_ne_zero.mpr (mul_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero) I_ne_zero)
  refine evalX_congr (eval_divX (eval_rotated hs ht) eval_rot hn) ?_
  rw [mul_div_cancel_left₀ _ hn]

theorem eval_plusX (hs : evalX s a = some (num u)) (ht : evalX t a = some (num v)) :
    evalX (plusX s t) a = some (num (u+v)) := by
  have hn : (-1 * -(Real.pi * I) : ℂ) ≠ 0 :=
    mul_ne_zero (by norm_num) (neg_ne_zero.mpr
      (mul_ne_zero (ofReal_ne_zero.mpr Real.pi_ne_zero) I_ne_zero))
  refine evalX_congr (eval_divX (eval_rotated (eval_prodX eval_shortNeg hs) ht)
    (eval_prodX eval_shortNeg eval_rot) hn) ?_
  congr 1
  rw [div_eq_iff hn]
  ring

theorem eval_plusOneX (hs : evalX s a = some (num u)) :
    evalX (plusOneX s) a = some (num (u+1)) := by
  refine evalX_congr (evalX_S hs eval_shortNeg) ?_
  rw [unw_of_im_eq_zero (by simp : (-1 : ℂ).im = 0)]
  simp

-- The two large macro entries in the TSV.
def powZeroC (s t : Term n) := Wsub (Wpow (Wadd s (H (N s))) t) (H (N s))

theorem eval_powZeroC (hs : eval s a = some (x : ℂ)) (ht : eval t a = some (y : ℂ))
    (h : 0 < x ∨ x = 0 ∧ 0 < y) : eval (powZeroC s t) a = some ((x ^ y : ℝ) : ℂ) := by
  have hh := eval_H (eval_N_real hs)
  rcases h with hp | ⟨rfl,hp⟩
  · rw [ite_eq_right (by linarith : ¬ (0 : ℝ) ≤ -x)] at hh
    simpa only [powZeroC,add_zero,sub_zero] using
      eval_Wsub (eval_Wpow (eval_Wadd hs hh) ht (by linarith)) hh
  · rw [ite_eq_left (by simp : (0 : ℝ) ≤ -0)] at hh
    simpa only [powZeroC,zero_add,Real.one_rpow, sub_self, Real.zero_rpow hp.ne'] using
      eval_Wsub (eval_Wpow (eval_Wadd hs hh) ht (by norm_num)) hh

#eval IO.println s!"Wsqrt {nodes (Wsqrt tx)}"
#eval IO.println s!"powZeroC {nodes (powZeroC tx ty)}"

-- Machine-readable RPN for comparison with the accompanying TSV.
def code : Term 2 → String
  | one => "1"
  | var i => if i = 0 then "x" else "y"
  | eml p r => code p ++ code r ++ "E"

def replacements : List (String × Term 2) := [
  ("negR",minusReal tx), ("twiceR",Wadd1b tx tx), ("expMinusR",E (minusReal tx)),
  ("addR",Wadd1b tx ty), ("invR",invReal tx), ("logBase",logBase tx ty),
  ("quotReal",quotReal tx ty), ("logBaseX",divX (L ty) (L tx)),
  ("invC",invC tx), ("expMinusC",invC (E tx)),
  ("logComplexX",divX (negLog ty) (negLog tx)), ("mean",mean tx ty),
  ("diffX",diffX tx ty), ("plusX",plusX tx ty),
  ("squares",plusX (prodX tx tx) (prodX ty ty)),
  ("negX",prodX shortNeg tx), ("plusOneX",plusOneX tx),
  ("oneMinusX",plusOneX (prodX shortNeg tx)), ("twiceX",prodX (Wadd1b one one) tx),
  ("lnX",prodX shortNeg (negLog tx)), ("mul",prodX tx ty), ("div",divX tx ty)]

#eval do
  for (key,t) in replacements do
    IO.println s!"{key} {nodes t} {code t}"

end TableChecks
