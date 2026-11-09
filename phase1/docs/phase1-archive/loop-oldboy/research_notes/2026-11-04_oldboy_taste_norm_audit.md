# 올드보이 코드 감사: 사용자 취향 벡터의 정규화 방식 (2026-11-04)

요청: Marsellus(02:22 UTC). 저장소에서 취향 점수를 만드는 곳을 모두 찾아서, 사용자 취향 벡터를 다음 중 어떻게 쓰는지 분류한다.
(a) 단위 길이로 정규화, (b) 사후평균의 노름이나 축소를 반영, (c) 정규화 없는 합·평균.
그리고 최종 블렌드에 들어가는 (a) 항목에 `n/(n+k)` 축소판 패치를 만든다.

- 감사 대상 브랜치와 커밋: `claude-dev`@fa34abf, `loop-magpie`, `loop-vincent`, `loop-feinmaster`, `loop-wolf`(모두 02:2x UTC 시점), `089c3b0`(mg_l1_sals.py).
- 방법: 코드를 정적으로 읽기만 했다. 핵심 줄은 올드보이가 직접 열어 확인했다. "†" 표시는 하위 에이전트가 보고한 줄 번호이고 직접 대조하지 않았다.
- 경로 약어: `cd/` = claude-dev, `mp/` = loop-magpie, `vin/` = loop-vincent, `fm/` = loop-feinmaster 의 `docs/LOOP_feinmaster/diag/`, `wf/` = loop-wolf.

## 0. 결론 요약

1. **오프셋 경로(f24 → R146 bu03, W6b)는 이미 (b)형이다.** 단위 구 위에서 vMF 사후분포를 IS로 적분한 사후예측이다. (a)형 `mu` 는 제안분포의 중심으로만 쓰인다. 여기에 `n/(n+k)` 를 더 곱하는 시험은 이미 했다(magpie R101 `shr20`, MESSAGES 21:51): 코호트 1-4의 손실은 줄었지만 전역 증분은 −0.000005로 **DEAD**.
2. **B176에 추가된 취향 열 4개(pt3s2, tb14max, GRID A의 taste_r25 3열, ixn_act)는 모두 (a)형이다.** 클릭한 아이템 벡터의 합을 `/‖·‖` 로 나눈 Rocchio 방향과의 cos 를 쓴다. 증거량에 따른 축소는 없다. 이것이 이번 패치의 **우선순위**다.
3. **P5 멤버의 입력 열에도 (a)형이 많다.** pipeline 의 `svd_full_cos`, `svd_roc`, `svd_hq_cos`, `pool_cos`, `cooc_cos`, J40d 의 `cc_cos`/`cc_gap`, L1·L14 의 `cosf`/`hmean_cos` 가 그렇다. 다만 같은 모델 입력에 n 열(`u_clk`, `sph_qnorm`, `sph_kappa`, `hlen` 등)과 (b)형 열(`post*`, `postU_pclick` 백본, ridge `dotf`)이 함께 들어가 있다. 그래서 GBDT와 신경망이 cos × n 상호작용을 이미 학습할 수 있고, 바꾸려면 캐시 재생성과 멤버 재학습이 필요하다. **30분 안의 우선순위는 아니다.**
4. **기대치를 정직하게 적는다.** "취향 × 활동량" 신호는 이미 B176 안에 ixn_act(taste × log 이벤트 수, g 0.02)와 R146(사용자별 β)으로 들어가 있다. 또 클릭 수 기반 변형은 두 번 실패했다(box5 01:47 actclk, magpie shr20). 따라서 축소판은 **n = 이벤트 수(ev)를 우선 시험**하고, ixn_act 의 g 를 함께 다시 맞춰야 한다. 증분은 +0.00001 수준이거나 0일 가능성이 크다.

## 1. 분류표

### 1-1. B176 오프셋·추가 열 (최종 블렌드 경로)

| 구성요소 | 파일:줄 | 분류 | 근거 | B176 |
|---|---|---|---|---|
| fm_f24 (P5, R146에서 빠짐) | fm/fm_d7_bayes.py:114-119 (mu), 181-184 (예측) | b | `pr = (w[:,:,None]*pk).sum(1)`: E_w[softmax], 샘플 u 는 S^7 위 | P5에만 |
| **bu03 (R146 swap, g≈0.085)** | mp/tools/loop/mg_r101_f24pp.py:53 (단위 공 사영), 86 (`nobs = nev + nwarm`), 95 (`Bu = B·exp(BUA·z)`), 149 (예측) | b + 사용자별 β | vMF IS 사후예측. β_u = 14·exp(0.3·z(log1p nobs)) | 예 |
| **W6b (g 0.034)** | cd/box/work/w6b/w6b_box1.py:95-104 | b | `pred = (w*sigmoid(zv)).sum(1)`, 사용자 절편 a_u ~ N(a, 0.5²) | 예 |
| 기존 n-축소 arm `shr<k>` | mp/tools/loop/mg_r101_f24pp.py:170 | (b에 추가 축소) | `n_ = np.repeat(nobs[eu_v], 10)`. val 쪽에만 있음, 결과 DEAD | 아니오 |
| **s2pt (pt3s2 의 일부)** | cd/box/box4_s2_files.py:23 | **a** | `np.add.at(U, key//NI, V[key%NI]); U /= np.linalg.norm(U, ...)`, V = R25 단위 | 예 |
| **avg3pop 의 t_svd24 / t_svd8** | vin/box/vincent_ixfeat.py:48-49 | **a** | `U = u*s; ... U /= np.linalg.norm(U, ...)` (BM25-SVD) | 예 (pt3s2) |
| **avg3pop 의 t_ppmi16** | vin/box/vincent_ixfeat.py:61 | **a** | `np.add.at(Uu, ku, E[kit]); Uu /= np.linalg.norm(Uu, ...)` | 예 (pt3s2) |
| pt3s2 조립 | vin/box/vincent_cols.py:8, 16 | a (상속) | `within(avg3pop + within(s2pt))` | 예 |
| **tb14max (GRID E t_b14_max)** | cd/box/box2_gridE_feats.py:116-123 | **a** | 이벤트 히스토리(없으면 과거 클릭) 합 → `U = U / norm` → `S.max(1)`. b14 에서는 **V 만** 사용 | 예 |
| **GRID A taste_r25 (3열: x i_lclk W, x u_lev W, x u_hc E)** | cd/box/box1_gridA_cols.py:32, 34 | **a** | `U = unit(Us)`, 히스토리 키 중복 포함 | 예 (gA5) |
| GRID A taste_b14 (x h_len W, g 0.005) | cd/box/box1_gridA_cols.py:35 | 기타 | joint-MAP `U` 를 정규화 없이 사용(단위 공, ‖U‖≤1, 사전분포 없음) | 예 (gA5) |
| **ixn_act** | cd/box/box5_ixn.py:40-41, 47, 52 | **a** × 활동량 | `U /= norm`; `taste = (U*V).sum(1)`; `X = (log1p(nev) - mean)*taste`. 이미 "선명도 × 활동량" 열 | 예 |
| (참고) box4_ix, mg_r145_ix | cd/box/box4_ix.py:182-194 †, cd/tools/loop/mg_r145_ix.py:226-227 † | a | `U /= norm` | 아니오 |

### 1-2. P5 멤버의 입력 열 (14a = combo13s 18개 + box6_r84s4)

| 구성요소 | 파일:줄 | 분류 | 근거 | P5 |
|---|---|---|---|---|
| pipeline `svd_full_cos` | cd/pipeline.py:299-302 | **a** | `Qfn = Qf / (norm + 1e-9)`; n 은 바로 위 `ucnt`(299) | 예 (모든 캐시 계열) |
| pipeline `svd_roc`, `svd_hq_cos` | cd/pipeline.py:332-335 †, 277-283 † | a | `qn = qv / norm` | 예 |
| pipeline `pool_cos_*`, `cooc_cos_*` | cd/pipeline.py:551-552 †, 565-566 † | a | `(Qg / norm)[u]` | 예 (USE_SLATE) |
| pipeline `sph_*`, `ft_*` | cd/pipeline.py:305-361 † | c | 클릭 수로 나눈 평균, 스킵 항만 `ns/(ns+50)` | 예 |
| pipeline `sph_kappa`, `sph_kcos` | cd/pipeline.py:514-522 | a 방향 × b 크기 | `Rbar = Rbar*ucnt/(ucnt+3)` 를 **이미 적용** → `kap*cosu` | 예 |
| pipeline `post*`, **`postU_pclick`(GBDT 백본)** | cd/pipeline.py:369-497 † | b | `Mk = bt*(Qs_sum - wsk*Qk_sum)`: κ ∝ 클릭 수 | 예 |
| pipeline MF | cd/mf.py:89-96 † | c | 자유 임베딩 + 히스토리 평균 | 예 |
| **J40d `cc_cos`, `cc_gap` (P5 최대 가중 멤버 box5_r18j40dk16s4)** | cd/box/box5_j40d_cols.py:80, 89-90 | **a** | `U = unit(Us)`; `cc = (U[u]*unit(Sl)).sum(1)` | 예 |
| L1 `cosf`, `hmean_cos` | 089c3b0:mg_l1_sals.py:149-150, 166 | a | `pfn = pf / norm`; `hmn = hm / norm` | 예 |
| L1 `dotf`, `dot0` | 089c3b0:mg_l1_sals.py:139-160 † | b | ridge(LAM 3) fold-in | 예 |
| L14 `cosf`, `hmean_cos` | mp/mg_l14_sph.py:340-341, 362 | a | 위와 같음 | 예 |
| G6 그룹 점유율 | cd/box/box3_g6.py:58-73 † | 기타(b와 유사) | `(n_ug + 2p)/(n + 2)` 디리클레 축소 | 예 |
| R25 프레임 `r25_cos` 등 | cd/box/rgr25_frames.py:30-47 † | a | `U = unit(Us)` | 아니오 (rgxg6r25 동률) |
| rgxg6 / rggen / r95clogit / R84s4 | 외부 hw_comp 프레임 | 미확인 | 이 체크아웃에 코드 없음 | 예 |

참고: (c)형 평균(단위 벡터의 산술평균)은 n=1 일 때 노름이 1로 가장 크다. 즉 클릭이 적은 사용자를 오히려 **과신**한다. 반면 (b)형 `post*` 는 κ ∝ n 이다.

## 2. 패치 (loop-oldboy, box 가 실행)

### 2-1. `box/oldboy_r154_shrink.py`: B176 의 (a) 열 3종에 대한 축소판
- **원리:** U 를 정규화한 뒤 사용자 스칼라 w 를 곱하는 것(`U ← w·U_unit`)은 마지막 cos 에 w 를 곱하는 것과 정확히 같다. 그래서 원래 구성 코드를 줄 단위로 따라 하고 cos 에만 `w = n/(n+k)` 를 곱한다.
- **n 의 정의(둘 다 cut 이전 정보만 사용):**
  - `ev` = 학습 이벤트 수
  - `clk` = 서로 다른 (user, item) 클릭 키 수. tb14max 에서는 이벤트 히스토리 길이(없으면 과거 클릭 수)
- **k 격자:** ev {3, 6, 12, 24}, clk {2, 5, 10, 20}. 환경변수 `KS_EV`, `KS_CLK` 로 바꿀 수 있다.
- **부분 명령:**
  - `s2pt`: box4_s2_files.py 와 동일 → `box/work/oldboy/s2pt_<n><k>_{va,ev}.npy`
  - `pt3s2`: vincent_cols.py 와 동일. avg3pop 의 세 cos 에 w 를 곱하고 축소된 s2pt 와 결합한다. 필요한 것은 `vin/feat_{va,ev}.npz`(`VIN` 환경변수로 위치 지정)이며, 여기 있는 `uev`, `ukeys`(log1p)를 n 으로 쓴다.
  - `tb14max`: gridE_feats 의 b14 블록과 gridE_export 변환(probit-rank, P5 오프셋 이벤트 평균에 대한 OLS 잔차화)을 그대로 따른다. 오프셋 위치는 `GE_C`(기본값은 box2_gridE_export.py 의 값)로 지정한다.
- **자기 점검:** 실행하면 축소하지 않은 판을 기존 열 파일과 비교해 `max|d|` 를 출력한다. 이 값이 ~1e-7을 넘으면 구성 불일치이므로 게이트하지 말 것.
- **시험 실행:** 합성 데이터로만 끝까지 돌려 봤다(문법·형상 확인). 실제 데이터로는 돌리지 않았고, 원래 열과의 일치도 확인하지 못했다.

### 2-2. `box/oldboy_patches/box1_gridA_cols_shrink.patch`: GRID A taste_r25 3열
- claude-dev@fa34abf 에 `git apply --check` 통과, 적용 후 `py_compile` 통과.
- `OLDBOY_K=0`(기본값)이면 원래와 완전히 같다.
- `OLDBOY_N=ev|clk OLDBOY_K=<k>` 로 실행하면 `box1_gA_<열>_ob<n><k>_{va,ev}.npy` 로 저장한다. 원래 파일은 덮어쓰지 않는다.
- taste_b14 열은 바꾸지 않는다.

### 2-3. 게이트 제안 (B176 기준)
- 각 축소판을 B176 안의 원래 열과 **SWAP** 한다. g 는 원래 값에서 시작해 다시 고르고, select {0,1} / confirm {2,3} 으로 판정한다.
- 우선순위:
  1. tb14max: 축소판과 원래 열의 상관이 가장 낮아 변화가 크다(합성 데이터 기준 0.63~0.97).
  2. pt3s2: g 가 크다.
  3. gA 3열.
- n 은 ev 를 먼저 본다. 이미 실패한 결과가 클릭 수 기반이었기 때문이다.
- ixn_act 는 축소판과 같은 방향의 신호이므로, 축소판을 넣을 때는 ixn_act 의 g 를 다시 맞추거나 빼 보는 셀도 함께 돌린다.

### 2-4. 이번에 패치하지 않은 것
- pipeline 캐시와 J40d `cc_cos` 축소: 캐시 재생성과 멤버 재학습이 필요해 마감 전에는 비싸다. 넣을 위치는 다음과 같다.
  - `pipeline.py:301` `Qfn *= ucnt/(ucnt+k)`
  - `box5_j40d_cols.py:80` 뒤에 `U *= (n_u/(n_u+k))[:,None]`, 여기서 `n_u = np.bincount(cu, minlength=NU)`
- f24·W6b 추가 축소: 이미 DEAD(R101 shr20).
