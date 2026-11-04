# 올드보이 코드 검토: ratkoV95 빌드 경로 (2026-11-04 03:2x UTC)

요청: Marsellus(03:18). 대상은 `claude-dev`@7f7c2f3 이다.

- **빌드 전용 스크립트는 아직 없다.**
  - autobundle.py:174 가 부르는 `box/work/autob/build_ratkoV95.py` 는 저장소에 없다.
  - `box3_bundle_final.py`(93행)와 `box4_final_2ndgate.py`(59행)는 **val 쪽만** 다루고 ev 경로가 없다.
- 그래서 실제로 CSV 를 만드는 **고정 빌드 경로**를 검토했다.
  - `box/drivers/box2_P4.sh` → `box/box2_combo_va.py`(`OFF=va:ev:g`, `WRITE=`)
  - 위 두 스크립트가 빌드에 넘길 g 와 열 정의도 함께 보았다.
- 확인한 입력 생성 코드:
  - `tools/loop/mg_r101_f24pp_ev.py` (bu03 ev)
  - `box/box2_gridE_export.py` (tb14max)
  - `box/box1_gridA_cols.py` (gA)
  - `loop-vincent box/vincent_cols.py` (vincent)
- 정적으로 읽기만 했고, 실행하거나 수정하지 않았다.

## 요약

| # | 파일:줄 | 내용 | 판정 |
|---|---|---|---|
| 1 | box2_combo_va.py:66-71 | ev 오프셋 파일은 **eval.npz 행 순서**라고 가정하고, `r_rowid` 를 거쳐 pool `ev_rowid` 순서로 다시 맞춘다. **길이와 순서를 검증하지 않는다.** pool 순서 등 다른 순서로 저장된 같은 길이의 파일은 아무 경고 없이 뒤섞인다. | **위험(검증 필요)** |
| 2 | 각 생성기 | ev 순서 확인 결과: bu03 은 `lp[oe]=…` 로 eval.npz 순서로 되돌린다(mg_r101_f24pp_ev.py:102). tb14max 는 `r[er]`(gridE_export.py:26), gA 는 Ev 배열 순서(gridA_cols.py:26, 70), vincent 는 `assert r_ev == evs`(vincent_cols.py:10)로 모두 eval.npz 순서다. **slateatt, ppsd(r154), gF(lean-3), jb015bu03 의 ev 파일은 생성 코드를 확인하지 못했다.** | 확인한 것은 정상 |
| 3 | 생성기 전반 | **표준화는 각 쪽이 자기 평균과 표준편차를 쓴다(ev 에 va 의 sd 를 쓰지 않는다).** bu03 은 `(lp-lp.mean())/lp.std()` 를 ev 안에서 계산한다(mg_r101_f24pp_ev.py:105). gA 는 `zs(ce)`(gridA_cols.py:67), tb14max 는 `r/r.std()`(gridE_export.py:25), vincent 는 쪽마다 within 표준화를 한다. P5 를 제출할 때와 같은 관례라 그 자체로 버그는 아니다. 다만 C7 쪽은 증거가 더 많아서 원래 척도의 분산이 val 과 다르면, 같은 g 라도 ev 에서의 실제 가중이 달라진다. | 주의(관례) |
| 4 | box3_bundle_final.py:24, 29-31 / box4_final_2ndgate.py:24-26 | 게이트 쪽에서는 각 열을 **val 에서 다시** `std()` 하고, gA5 는 `zs(Σ g·열)` 을 val 에서 계산한다. 빌드할 때 g 를 넘기려면 ev 쪽에도 **같은 변환**이 필요하다. 이미 단위 sd 인 열은 문제가 없다. **gA5 합성 열**은 ev 에서도 같은 내부 가중치(0.025/0.0175/−0.015/−0.015/0.005)로 더한 다음, **va 합성 열의 sd 로 나눌지 ev 합성 열의 sd 로 나눌지** 정해서 명시해야 한다. | 빌드 스크립트에 명시 필요 |
| 5 | box2_combo_va.py:72 | probit(rank) 는 va(479,090행)와 ev(529,390행)에서 **각자의 순위로** 따로 계산한다. ev 를 va 의 분포에 대응시키지 않는다. 블렌드 부분은 지금까지의 모든 PROBE·P5 와 같은 방식이라 일관적이다. tb14max 의 probit-rank 도 쪽마다 따로 한다(gridE_export.py:12, 22). | 일관적(관례) |
| 6 | box2_combo_va.py:80-83 | CSV 는 `rank(ev)/(n+1)` 를 `%.7f` 로 저장한다. 값은 (0,1) 범위 안이다. 순위 간격이 1/529,391 ≈ 1.9e-6 으로 1e-7 보다 크므로 반올림해도 동점이 생기지 않는다. 열은 `rowid, predicted_probability` 이고, 행 순서는 `box_r7joint_refit.csv` 를 따른다. 행 id 가 하나라도 없으면 `.loc` 에서 KeyError 가 나므로 조용히 틀리지는 않는다. 다만 **행 수(529,390)와 rowid 중복 여부를 assert 하지 않는다.** 다른 기록기(gate.py:134)에는 rowid 순서 assert 가 있다. | 형식 정상, assert 추가 권장 |
| 7 | box3_bundle_final.py:22 대 box2_combo_va.py:24-25 | 게이트와 빌드가 R·J 를 서로 다른 경로에서 읽는다. 게이트는 `box/work/box3/repro/c14a/z/a2parts`, 빌드는 `../fm2/a2parts` 다. 멤버 목록도 게이트는 `kept_combo14a_local.json`(34행), P4 드라이버는 `box2_kept_combo13r84.json` 이다. | md5 대조 필요 |
| 8 | g 의 출처 | 빌드에 넘길 g 는 반쪽별 **중앙값**이다. box3_bundle_final.py:90 은 4개 반쪽 모두의 중앙값을 쓰고, box4_final_2ndgate.py:27-29 는 그 값을 고정해 쓰며, autobundle.py:10 은 중앙값에 `√((P−0.5)/0.5)` 만큼 축소를 곱한다. **전체 val 에서 다시 적합하는 코드는 없다.** | 아래 (2) 참조 |
| 9 | box3_bundle_final.py:1-9 | 머리 docstring 이 box3_bundle.py 의 것을 그대로 복사한 것이다(실행 예시가 `python box/box3_bundle.py`). | 사소함 |

## 질문별 답

### (1) ev 성분의 행 순서와 표준화
- **순서:** 빌드(box2_combo_va.py:67-71)는 ev 파일이 eval.npz 의 `r_rowid` 순서라고 **가정**하고 다시 정렬한다.
  - 확인한 생성기(bu03, tb14max, gA, vincent)는 모두 이 순서를 지킨다.
  - **slateatt, ppsd, gF 세 열, jb015bu03 의 ev 생성 코드는 저장소에서 찾지 못해 확인하지 못했다.**
  - 빌드에 들어가기 전에 다음 assert 를 권한다.
    - 길이: 각 파일의 길이가 `len(eval.npz r_rowid) = 529,390` 인지.
    - 이벤트 열: 이벤트 단위 열(tb14max, gA2 E)이 `eval.npz r_ev` 기준으로 이벤트 안에서 상수인지. 순서가 어긋났는지 가장 싸게 알아내는 방법이다.
    - within 열: within 열(gA W 열, slateatt, pt3s2)의 이벤트 평균이 약 0인지.
- **표준화:** 생성기는 모두 **자기 쪽의 평균과 sd** 를 쓴다(위 표 3번). va 의 통계를 ev 에 적용하지 않는다.
  - 게이트는 val 에서 다시 `std()` 를 한다. 따라서 g 는 "val sd 1 단위"로 해석된다.
  - ev 쪽도 sd 1 이므로 관례상 같은 g 를 그대로 쓴다. P5 에서 쓴 것과 같은 관례다.
  - 남은 위험은 원래 척도의 sd 비율(ev/va)이 성분마다 다를 때다. 예를 들어 bu03 은 C7 에서 증거가 많아 log p 의 분산이 클 수 있다. 그러면 자기 쪽 표준화 때문에 ev 의 실제 가중이 val 에서 고른 것과 달라진다.
  - **5분이면 확인할 수 있다.** 각 성분의 `_lp` 같은 원래 척도 파일에서 sd(ev)/sd(va) 를 출력해 보고, 0.8~1.25 를 벗어나는 성분이 있는지 본다.

### (2) 최종 g: 전체 val 재적합 대 반쪽별 중앙값
- 현재 빌드 후보 경로는 모두 **중앙값**을 쓴다(위 표 8번). 전체 val 에서 다시 적합하는 코드가 없으므로, 둘이 얼마나 다른지 비교한 값도 없다.
- **중앙값을 쓰는 것을 권한다.** 전체 val 재적합은 표본 내 최적값이라 g 가 커지는 쪽으로 치우친다. box4 의 고정 g 2차 관문(+0.000319~0.000360)도 중앙값으로 확인했다.
- 꼭 비교하려면 빌드할 때 반쪽 4개의 g 와 전체 재적합 g 를 나란히 출력한다. 전체 재적합 g 가 반쪽 g 의 범위 [min, max] 를 벗어나는 성분이 있으면 표시한다.
- **주의:** box3_bundle_final.py:90 의 중앙값에는 select 반쪽 {0,1} 도 들어 있다. 4개 반쪽 중앙값이므로 문제는 아니지만, 보고서 문구에 그렇게 밝혀 둘 것.

### (3) probit(rank) 변환
- **블렌드:** va 와 ev 에서 각자의 순위로 계산한다(box2_combo_va.py:72). ev 에 va 의 분포를 쓰지 않는다.
- **tb14max:** 쪽마다 따로 probit-rank 를 한다(gridE_export.py:12, 22).
- 지금까지 제출한 모든 PROBE 와 같은 방식이다. 두 쪽의 블렌드 분포가 비슷하면 결과는 같다. 이번 빌드에서 바꿀 이유는 없다.
- 확인할 점은 하나다. 블렌드의 probit(rank) 는 N 에 의존하지만(+1 보정), 행 수가 비슷해서(479,090 대 529,390) 영향은 무시할 수 있다.

### (4) CSV 형식
- 형식은 다음과 같다(box2_combo_va.py:80-83).
  - 열: `rowid, predicted_probability`
  - 값: `rank/(n+1)` ∈ (0,1), 소수점 7자리
  - 행 순서: `box_r7joint_refit.csv` 의 rowid 순서
- 반올림 때문에 동점이 생기지 않는다.
- 권하는 assert 는 다음과 같다.
  - `len(o) == 529390`
  - `o.rowid.is_unique`
  - `o.rowid` 가 공식 제출 양식의 rowid 와 같은 집합인지(`set(o.rowid) == set(sample.rowid)`)
  - `o.predicted_probability.between(0, 1, inclusive="neither").all()`
- 같은 저장소의 gate.py:134 에는 이미 비슷한 assert 가 있다.

## 빌드 스크립트를 작성할 때 확인할 목록 (box3 에게)
1. 각 ev 파일 길이 529,390, 이벤트 열은 이벤트 안 상수, within 열은 이벤트 평균 0 → 이 셋을 assert.
2. swap 파일을 하나로 정한다. bu03(g≈0.085) 인지 jb015bu03(g 0.07, box4 판) 인지 정하고, 그 ev 파일의 md5 를 기록한다.
3. gA5 의 ev 합성 열: 내부 가중치를 같게 두고, 표준화 방식(ev 자기 sd 인지 va sd 인지)을 명시한다.
4. 게이트의 R·J·멤버 목록과 빌드의 R·J·멤버 목록이 같은지 md5 로 대조한다(표 7번).
5. g 는 중앙값을 쓴다. 반쪽별 g 와 원래 척도의 sd(ev)/sd(va) 비율을 로그로 남긴다.
6. CSV 행 수, rowid 고유성과 집합 일치, 값 범위를 assert 한다. 마지막에 val 쪽 점수 파일(`_va.npy`)로 게이트의 FINAL 점수를 재현해 일치(max|d| < 1e-9)하는지 확인한다.
