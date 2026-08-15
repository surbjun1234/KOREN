# KSL 3D 아바타 개발 - 문제 해결 기록

수어 3D 아바타 개발 중 발생한 문제와 해결 과정을 시간 순으로 정리한다.
보고서 작성용 자료이므로, 앞으로 새로운 문제/해결도 이 문서에 계속 추가한다.

**2026-08-14**: 기존 Unity 프로젝트(`hyoseon/unity/SignAvatar/`)를 전체 삭제하고
`hyoseon/unity/sign/`으로 새로 만듦(21번 항목). 이후 항목은 이 새 프로젝트 기준.

---

## 1. 손목(Hand 본) 회전 이상 - 손바닥이 엉뚱한 방향을 향함

**문제**: MediaPipe 랜드마크로 아바타 손을 리타게팅했을 때 손바닥이 위/엉뚱한 방향을 향하고,
특히 엄지손가락이 심하게 이상하게 움직임.

**원인**:
- 손목 회전을 계산할 때 "검지MCP→새끼MCP 가로축"을 `Quaternion.LookRotation`의 up-hint로
  그대로 사용하고 있었음. 이건 손바닥의 가로축이지 손바닥이 실제로 향하는 방향(법선, palm
  normal)이 아니어서 방향이 틀어짐.
- 엄지는 검지/중지/약지/새끼 4개 손가락과 굽힘 축이 다른데(마주보는 관절 구조), 모든 손가락이
  하나의 공유 가로축을 굽힘 축으로 쓰고 있었음.

**해결**:
- `ComputePalmNormal()` 추가: `cross(indexMcp - wrist, pinkyMcp - wrist)` 정규화로 실제 손바닥
  법선을 계산 (`recognize/hand2/src/preprocess/features.py`의 `_palm_normal()`과 동일 공식).
- 엄지 전용 굽힘 축(`_restThumbAxisLeft/Right`)을 `cross(palmNormal, thumbDir)`로 별도 계산.
- `LookRotation` 방식 자체가 내부적으로 방향을 예측하기 어렵게 조합돼서, 이후 "방향을 먼저
  맞추고 롤 각도만 따로 계산"(SignedAngle 기반)하는 방식으로 교체.

---

## 2. 손목이 프레임 중간에 갑자기 한 바퀴 꼬임

**문제**: 왼손이 잘 따라가다가 특정 순간 갑자기 훅 돌아감(여러 바퀴 도는 것처럼 보임).

**진단**: `[TWIST진단]` 로깅을 코드에 추가해서(`LandmarkRetargeter.cs`, `logTwistDiagnostics`)
프레임별 회전 변화량을 추적, 아래 3가지 원인을 특정.

**원인 및 해결**:
1. **쿼터니언 이중 덮개(double-cover) 부호 반전**: Slerp 도중 `Quaternion.Dot`이 음수가 되면
   최단 경로 대신 먼 길로 회전 → `Dot < 0`이면 한쪽을 negate 후 Slerp.
2. **롤 각도 ±180° 경계에서 wrap**: `SignedAngle`이 -180/180 경계를 넘을 때 불연속 발생 →
   `Mathf.DeltaAngle` 기반 unwrap(`_prevRollAngle` 딕셔너리로 이전 각도 추적) 적용.
3. **글로스 클립 전환 지점에서 하드컷**: 로그상 점프가 클립 경계 프레임과 정확히 일치 →
   `SentencePlayer.PlayTransition`에 블렌딩 추가(처음엔 포인트 공간 선형보간, 이후 회전 공간
   Slerp로 업그레이드, 아래 3번 참고).
4. **루프 재시작 시 하드컷**: 루프마다 `ApplyIdlePose()`를 호출해서 포즈가 리셋되던 것 → 루프
   재생 중에는 idle pose를 호출하지 않고, 완전히 정지할 때만 호출하도록 변경.

---

## 3. 포인트 공간 블렌딩으로는 전환 시 회전 점프가 안 없어짐

**문제**: 글로스 클립 전환 구간에서 포인트(좌표)를 선형보간(lerp) 했는데도 회전값 기준으로
최대 162° 점프가 남아있음.

**원인**: 좌표 공간에서의 선형보간과, 그 좌표로부터 유도되는 회전값 사이에는 비선형 관계가
있어서, 중간 좌표를 보간해도 중간 회전이 자연스럽게 보간되지 않음.

**해결**: `ComputeBoneTargetLocalRotation`을 공용 로직으로 분리하고, `ComputeAllTargetRotations`
/ `ApplySpecificRotations`를 추가. `SentencePlayer.PlayTransition`이 좌표가 아니라 두 끝점의
**회전값 자체**를 직접 Slerp(부호 연속성 체크 포함)하도록 변경.

---

## 4. MediaPipe Z축 왜곡 (X는 납작, Z는 늘어남)

**문제**: 아바타가 정면에서 봤을 때 옆으로 납작해 보이고 깊이 방향(Z)으로만 과하게 늘어나
보임. 사용자가 스크린샷으로 확인.

**진단**: 수치로 확인 (X 표준편차 0.51 vs Z 표준편차 1.85). 원인 추적 결과:
- `landmarks.py`가 MediaPipe의 정규화된 `pose_landmarks`/`hand_landmarks`를 쓰고 있는데, 이
  Z값은 (x/y와 달리) 실제+합성 혼합 데이터가 아니라 **합성 데이터로만 학습**되어 신뢰도가 낮음
  (공식 문서에 명시된 내용).
- `normalize.py`의 `_norm()`이 X, Y는 어깨 중점 기준으로 센터링하는데 **Z는 센터링하지 않고
  스케일만** 적용하고 있었음.

**해결**: 사용자가 `normalize.py`/`landmarks.py` 원본은 "절대 바꾸지마"라고 명시적으로 요청 →
원본은 그대로 두고, 별도의 비파괴적 보정 스크립트로만 처리:
- `fix_z_scale.py`: Z를 NECK 포인트 기준으로 재센터링 후, X축 스프레드에 맞춰 경험적으로 재조정.
- `fix_wrist_anchor.py`: Pose 모델과 Hand 모델이 손목 위치를 독립적으로 추정해서 서로 어긋나는
  문제를, 손 랜드마크 블록 전체를 프레임마다 Pose 쪽 손목 위치에 강체 이동(rigid translation)
  시켜서 정렬 (손 모양 자체는 그대로 보존).

---

## 5. OpenPose 데이터로 교체 시도 (더 신뢰도 높은 3D)

**배경**: AIHub 수어 영상은 5대 카메라로 촬영되어, OpenPose 기반 3D 삼각측량 keypoint
(`pose_keypoints_3d`, `hand_left/right_keypoints_3d`)를 제공함. MediaPipe 단안(monocular) Z보다
훨씬 일관성 있는 것으로 확인되어 데이터 소스를 OpenPose로 전환 검토.

**진행**: 회전 매칭 방식은 유지한 채 데이터 소스만 OpenPose로 교체 테스트. 이후 다시 MediaPipe로
돌아옴 (최종적으로는 MediaPipe + 위 보정 스크립트 조합 유지).

---

## 6. AIHub 데이터 정책: WORD(단독 녹화) vs SEN(문장에서 자름)

**문제**: 학습/테스트용 문장을 구성할 단어들이 AIHub corpus에서 "문장을 잘라낸(SEN)" 형태로만
존재하는 경우가 있었음. 문장에서 자른 클립은 앞뒤 문맥에 영향을 받아 단독 동작과 미묘하게 다를
수 있음.

**결정 과정**:
- 처음엔 "WORD 우선, 없으면 SEN 폴백" 정책으로 설계하고 사용자 승인받음.
- 이후 사용자가 "지금 만드는 새 테스트 문장에는 절대 SEN에서 자른 단어를 쓰지 말라"고 재차 강조
  → 이 문장에 한해서는 순수 WORD 카테고리만 사용하도록 재제한.
- 최종적으로 "앞으로도 전부 WORD 단독 녹화 버전만 쓴다"는 방침으로 확정. 기존에 만들어둔
  SEN-폴백 결과물은 삭제하지 않고 그대로 보존(나중에 필요할 수 있어서).

**실행**: VM(`ssh -p 11000 surbjun@10.246.246.39`)에서 WORD 카테고리 24만개 파일을 읽기 전용으로
전수 검색(병렬화: `xargs -P 16 -n 500`, 백그라운드 detach로 SSH 세션 종료에도 안전하게 실행).
결과: "사람/병원/가다" 3개 단어만 WORD 단독 녹화가 존재 확인 → 이 3개로 "사람 병원 가다"(사람이
병원에 가다) 테스트 문장 구성 (`build_motion_library_word_only.py`).

---

## 7. 양손이 겹칠 때 앞뒤(깊이) 순서가 뒤바뀜

**문제**: "병원" 수어처럼 양손이 가까이 겹치는 동작에서, 원래 앞에 있어야 할 손(파란색=왼손)이
아바타에서는 뒤로 가는 등 앞뒤 순서가 원본과 다르게 보임.

**진단 과정**:
- 처음 작성한 진단 스크립트에 라벨링 버그(if 조건이 반대)가 있어서 "오른손이 앞"으로 잘못
  보고됨 → 직접 재확인해서 버그를 잡고, 실제로는 원본 데이터가 27프레임 내내 왼손(파란색)이
  일관되게 카메라에 더 가까움(Z-unity 값이 더 큼)을 확인. 즉 **원본 데이터 자체는 문제없음**.
- 진짜 원인은 순수 회전 기반(FK-only) 리타게팅의 구조적 한계: 각 팔을 독립적으로
  방향만 맞춰서 회전시키다 보니, 두 손의 상대적 위치(특히 겹칠 때의 앞뒤 관계)가 보존되지
  않음. 아바타와 원본 데이터의 팔 길이 비율이 이미 다르다는 점도 겹쳐서 문제를 키움.
- 논문 조사: "Contact-Aware Retargeting of Skinned Motion"(자기 접촉 보존 문제),
  Monzani et al. "Using an Intermediate Skeleton and Inverse Kinematics for Motion
  Retargeting"(FK+IK 하이브리드가 업계 표준 해법임을 확인).

**해결 시도 1 (실패, 되돌림)**: 처음엔 Unity 내장 Humanoid IK(`Animator.SetIKPosition`/
`SetIKPositionWeight`/`OnAnimatorIK`)를 쓰려 했으나, 확인해보니 이 프로젝트는 씬에 아바타
오브젝트 자체가 없고(`.vrm`을 런타임 로드) Animator Controller도 연결되어 있지 않아서,
`OnAnimatorIK`가 호출되려면 IK Pass가 켜진 Controller를 에디터에서 새로 만들어 수동 연결해야
하는 추가 설정이 필요함을 발견. 대신 기존 코드처럼 순수 C#으로 직접 조작하는 방식과 일관되게,
**해석적(analytic) 2-bone IK를 직접 구현**(`LandmarkRetargeter.cs`의 `ApplyHandIK`/
`SolveTwoBoneIK`, 2026-08-14). 캡처된 어깨-팔꿈치-손목 길이 합 대비 아바타 자신의 팔 길이 합
비율로 목표 위치를 스케일하고, 코사인 법칙으로 팔꿈치 굽힘각을 구해 적용한 뒤 어깨를 목표
방향으로 회전시켜 손목이 정확히 도달하게 만듦. 손목(팜) 자체의 회전은 IK 적용 전 값으로 복원.

→ 사용자 실측 결과 **오히려 더 나빠짐**: 양손이 심하게 꼬이는 현상 발생("아 더 이상해졌어",
2026-08-14). 팔꿈치 굽힘 평면을 FK가 만든 현재 평면(`cross(a-b, c-b)`)에서 그대로 가져오는
방식이, 프레임마다 팔이 거의 펴진 자세 근처를 지날 때(a-b-c가 거의 일직선) 평면 법선이
불안정하게 계산되어 튀었을 가능성이 높음(코드에도 이 상황을 대비한 fallback 축이 있었지만
불충분했던 것으로 보임). 원인을 더 파기 전에 사용자 요청으로 **코드를 완전히 제거하고 되돌림**
(순수 회전 매칭만 사용하던 이전 상태로 복귀 확인).

**해결 시도 2**: 사용자가 (b) 국소적 보정 방식을 선택. 두 손 사이 거리가 `handOverlapDistance`
(기본 8cm) 이내로 가까울 때만 동작하도록 범위를 크게 좁히고, 위팔에 아주 작은 각도(위팔-손
거리와 원하는 이동량으로 역산한 각도)만 추가로 회전시켜 손을 카메라축으로 밀어내는 방식으로
구현(`ApplyHandOverlapCorrection`/`NudgeHandAlongAxis`, 2026-08-14). 회전만 쓰고 위치를 직접
옮기지 않아 팔 길이가 보존되고, 손목 자체의 회전(팜 방향)은 위팔을 돌리기 전 값으로 복원.

→ 1차 구현에서 사용자 실측 결과 여전히 잘못됨("왼손이 앞이어야 하는데 뒤에 있다", 2026-08-14):
아바타 월드 공간의 "카메라 방향" 축을 `Vector3.forward`(월드 +Z)로 잘못 가정한 게 원인이었음.
씬 파일(`SampleScene.unity`)에서 Main Camera의 실제 Transform을 직접 확인하니 위치
`(0, 1, -10)`, 회전 identity로, 카메라가 월드 +Z 방향을 바라보고 있음을 확인 -- 즉 아바타
월드 공간에서는 **Z가 작을수록**(카메라의 -10 쪽) 카메라에 더 가까움. 반면 캡처 데이터 쪽은
Z가 클수록 카메라에 더 가깝다는 반대 관례를 쓰고 있어서(7번 항목 참고), 두 부호를 혼동해
비교식이 정반대로 동작했음. `leftIsFront` 판정과 `frontAxis`(`Vector3.back`으로 수정)를
씬 파일에서 확인한 실제 카메라 방향에 맞게 수정함.

→ 부호를 고친 뒤에도 사용자 재확인 결과 여전히 왼손이 뒤에 있음(2026-08-14). 두 가지 추가
결함을 발견:
1. 두 손이 "가까운지"를 3D 유클리드 거리로 판정하고 있었는데, 화면상 겹쳐 보여도 카메라
   방향(Z)으로 떨어져 있으면(바로 이게 고쳐야 할 상황인데) 3D 거리 자체가 커서 게이트가 아예
   안 걸리는 문제였음 -- 카메라가 보는 화면 평면(XY)만으로 겹침을 판정하도록 수정.
2. 밀어내는 양이 고정값(3cm)이었는데, 실제로 뒤집혀 있는 정도에 비해 부족한 경우 순서가 안
   뒤집힘 -- 고정값 대신 현재 Z 간격과 목표 간격(`handOverlapTargetZGap`)의 차이(deficit)를
   계산해서 항상 확실히 목표 간격이 나오도록 미는 방식으로 변경. Unity 실측 재검증 필요.

---

## 8. 손목이 물리적으로 불가능한 각도(거의 360도)까지 풀림

**문제**: "병원" 재생 중 손목이 완전히 한 바퀴 돌아간 것처럼 보임(2026-08-14, 사용자 실측).

**원인**: 2번 항목에서 손목 비틀림(roll) 각도의 ±180도 경계 튐을 막으려고 도입한 unwrap 로직
(`_prevRollAngle` 기준 `Mathf.DeltaAngle`로 이어붙이기)이, 노이즈 낀 프레임이 여러 프레임 연속
같은 방향으로 조금씩 값을 밀면 각도가 상한 없이 계속 누적되는 부작용이 있었음. 사람 손목이 실제
낼 수 없는 범위(거의 360도)까지 누적되면서 눈에 보이는 완전 회전으로 나타남.

**해결 시도 1**: `maxWristRollAngle` Inspector 슬라이더(기본 150도) 추가, 매 프레임 계산된
roll 각도를 이 범위로 클램프.

→ 사용자 재확인 결과 여전히 해결 안 됨(2026-08-14): 총 범위를 150도로 잘라도, 그 범위 안에서
한두 프레임 만에 -150→150처럼 각도가 크게 튀면 그 자체가 "스핀"처럼 보이는 문제는 그대로 남아
있었음 -- 즉 문제는 "총 각도 범위"가 아니라 "프레임당 변화 속도"였음.

**해결 시도 2**: `maxWristRollDeltaPerFrame`(기본 25도) 추가, unwrap된 목표 각도와 이전 프레임
적용값의 차이(delta)를 이 값으로 클램프해서 한 프레임에 너무 크게 바뀌지 못하게 제한. 방향은
그대로 대칭 허용(시계/반시계 둘 다 동일하게 델타 제한만 걸림, 반대 방향 회전 자체를 막는 게
아님). 총 범위 클램프(`maxWristRollAngle`)는 유지하되, 클램프된 최종값을 `_prevRollAngle`에
저장해서 다음 프레임의 unwrap/rate-limit 기준점도 같이 갇히게 함. Unity 실측 재검증 필요.

---

## 9. "병원" 손목이 프레임 튐이 아니라 처음부터 잘못된 방향으로 고정되어 있음

**문제**: 8번 항목의 rate-limit 수정 후 사용자가 재확인한 결과, 애초에 문제가 "프레임 간 튐"이
아니라 "병원" 글로스 자체가 재생 시작부터 손목이 잘못된(꼬인) 방향으로 고정되어 있는 것으로
재확인됨(2026-08-14) -- 즉 시간에 따라 변하는 문제가 아니라 정적인 계산 오류.

**진단**: 배포된 `StreamingAssets/MotionLibrary/병원.json`(=`motion_library_word_only_zfix`
버전)을 파이썬으로 직접 열어 "사람/병원/가다" 세 WORD 글로스의 첫 프레임 손 방향(손목->중지
MCP)을 비교함:
- 사람: 양손 방향이 거의 수직(+Y/-Y 근처)
- 가다: 양손 방향이 거의 수직(+Y/-Y 근처)
- **병원**: 양손 방향이 거의 수평(±X 근처) -- 나머지 둘과 확연히 다름

아바타의 기본 T포즈는 보통 팔이 옆으로(수평, X축) 뻗어있는 자세라서, 병원의 손 방향이 T포즈의
반대쪽(거의 정반대, 180도 근처)과 겹칠 가능성이 높음. `Quaternion.FromToRotation(restDir,
capturedDir)`은 두 벡터가 거의 정반대일 때 회전축을 수치적으로 불안정하게(사실상 임의로)
고르는 것으로 알려진 동작이라, 이게 병원에서만 유독 손목이 잘못된 방향으로 "고정"되어 보이는
원인으로 추정됨(방향 자체는 맞지만 그 축 선택에 따라 손바닥이 엉뚱한 쪽을 보게 됨).

**해결**: `RobustFromToRotation()` 헬퍼 추가 -- 두 벡터의 내적이 -0.9999 미만(거의 정반대)일
때는 Unity의 `FromToRotation`을 안 쓰고, `cross(from, Vector3.up)`(또는 그마저 0에 가까우면
`cross(from, Vector3.right)`)으로 항상 같은(결정적인) 축을 골라 180도 회전을 명시적으로
만들도록 함. 팔/손목 회전 계산 두 군데(`ComputeBoneTargetLocalRotation`의 손 분기와 일반
분기) 모두 교체. Unity 실측 재검증 필요.

---

## 10. 양손 겹침 보정 부호가 이 클립에서는 반대였음

**문제**: 7번 항목의 XY평면 게이트 + deficit 기반 보정 적용 후에도 사용자 재확인 결과 여전히
왼손이 뒤에 있음(2026-08-14). `ApplyHandOverlapCorrection`에 `[겹침진단]` 로그를 추가해서 실제
콘솔 값을 확인함.

**진단**: 콘솔 로그에 `leftShouldBeFront=False`가 계속 찍힘 -- 즉 코드는 "오른손이 앞이어야
한다"고 판단해서 그쪽으로 밀고 있었는데, 실제로 사용자가 요구하는 건 왼손이 앞. 7번 항목에서
"캡처 데이터는 Z가 클수록 카메라에 가깝다"고 확인했던 건 그 당시의(zfix 재처리 전) 다른 클립
기준이었고, 지금의 "병원"(zfix된 WORD 전용 클립)에는 그 부호가 안 맞았던 것으로 확인됨.

**해결**: `leftShouldBeFront` 판정 부호를 반대로 뒤집음(`capLeftWrist.z < capRightWrist.z`).
Unity 실측 재검증 필요.

---

## 11. "병원" 손목이 여전히 꼬여있음 -- RobustFromToRotation만으론 부족, 추가 진단 필요

**문제**: 9번 항목의 `RobustFromToRotation` 적용 후에도 사용자 재확인 결과 손목이 여전히
꼬여있음(2026-08-14). 콘솔의 `[TWIST진단]` 로그를 보면 frame=1에서만 `dotFlipped=True`가
찍히고 이후 프레임에서는 전혀 안 찍힘(targetJump가 45도를 넘는 경우 없음) -- 즉 재생 중 튀는
게 아니라 처음부터 계산된 목표 회전 자체가 정적으로 틀렸다는 게 다시 확인됨. `dotFlipped`는
Slerp 보간 경로(어느 쪽으로 도는지)에만 영향을 주고 최종 목표 회전 값 자체는 안 바꾸므로, 9번
항목의 가설(180도 근처 축 불안정)이 실제 원인이 맞는지 이 로그만으로는 확인이 안 됨.

**해결(진행 중)**: `ComputeBoneTargetLocalRotation`의 손 분기에 `[손목값진단]` 로그 추가 --
LeftHand 본에 대해 restDir/capturedDir/두 벡터의 내적(180도 근처인지 직접 확인 가능)/
restPalmNormal/palmNormal/rawRoll/finalRoll 값을 콘솔에 출력(10프레임마다 1번). 다음 테스트에서
이 숫자를 보고 RobustFromToRotation의 degenerate 분기가 실제로 발동했는지, 발동했다면
restNormalAfterPoint가 capturedDir과 거의 평행해져서 roll 계산 자체가 불안정한지 직접 확인할
예정.

---

## 12. MediaPipe 데이터 좌우반전(X축 미러) 시도

**배경**: 9~11번 항목에서 "병원" 손목/앞뒤 순서 버그를 개별적으로 계속 패치했지만 완전히
해결되지 않음. 사용자가 근본 원인으로 "미디어파이프를 좌우반전해서 적용해야 할 것 같다"고
판단(2026-08-14) -- 셀피/미러 뷰로 촬영된 원본 영상이라면 MediaPipe가 라벨링하는 손의 좌우가
실제 피사체 기준과 반대일 수 있고, 이게 지금까지 겪은 L/R 스왑(Unity 쪽 `L_HAND=33/R_HAND=12`
인덱스 스왑, 실측으로 확정했던 부분) 및 좌우 손 간 Z부호 혼동 문제들의 공통 원인일 가능성.

**실행**: `mirror_x_word_only.py` 작성 -- `motion_library_word_only_zfix/`(현재 StreamingAssets에
배포된 소스)의 사람/병원/가다 3개 클립을 읽어 모든 프레임의 모든 점의 X좌표만 부호 반전, 별도
폴더(`motion_library_word_only_mirrored/`)에 저장(원본 안 건드림). 이 3개 파일을 StreamingAssets에
배포하기 전, 기존 버전을 `hyoseon/preprocess/_streamingassets_backup_before_mirror/`에 백업한
뒤 교체.

**주의**: X축 미러는 점 순서/인덱스는 그대로 두고 좌표값만 뒤집는 거라, Unity 쪽 L/R 인덱스
스왑과는 독립적으로 작동함 -- 대신 팔/손 전체의 방향 계산(FromToRotation 대상 벡터, palm
normal의 cross product 부호 등)에 광범위하게 영향을 줌. 손목/앞뒤 순서 버그뿐 아니라 기존에
잘 동작하던 팔 동작 전반도 달라질 수 있어, Unity 실측으로 전체적인 자연스러움까지 같이 확인
필요. 안 좋으면 백업 폴더에서 복사만 하면 바로 되돌릴 수 있음.

---

## 13. 전체 좌우반전(X축 미러) 시도 후 되돌림

**진행**: 12번 항목의 3개 글로스 미러링에 이어 사용자가 "모든거 미디어파이프 좌우반전해서 해"로
전체 3029개 글로스에 확대 요청(2026-08-14). `mirror_x_streamingassets_all.py`로 StreamingAssets에
배포된 전체 모션 클립(이미 미러링된 사람/병원/가다 3개는 건너뜀) 일괄 X축 반전 실행, 3026개 처리
완료.

→ 사용자가 직후 "잠깐만"으로 중단 의사 표시, 이후 명시적으로 되돌리기 선택. **전체 되돌림**:
(1) 도착/여기/지하철.json은 미러링 전 상태로 복사해뒀던 임시본을 다시 미러링(반전은 자기 자신의
역연산이라 두 번 적용하면 원상복구)해서 정확히 오늘 작업 이전 상태로 복원 -- 이 3개는 git HEAD가
아니라 훨씬 이전(이번 대화 시작 전) noface_test 실험 결과물이라 git checkout으로 되돌리면 그
이전 작업까지 같이 날아갈 뻔했음, 그래서 git을 쓰지 않고 수학적 역연산으로 정확히 되돌림.
(2) 사람/병원/가다.json은 `_streamingassets_backup_before_mirror/`에서 복사 복원.
(3) 나머지 ~3023개 원래 깨끗했던 파일은 `git checkout --`으로 복원.
결과: git status가 오늘 작업 시작 전과 정확히 동일한 6개 수정 파일만 보여줌 -- 전체 미러링
시도는 어떤 흔적도 남기지 않고 완전히 되돌아감.

---

## 14. L/R 손 배정을 원래(비스왑) 상태로 재변경 -- "아바타 오른손 = 빨간손"

**요청**: 사용자가 "아바타의 오른손이 빨간손이 되게 해줘"로 지정(2026-08-14). 기존에는(1번
항목 주석, 2026-08-14 실측 확인) "빨간(파이썬 r_hand) 스켈레톤이 아바타 왼손을 따라가야
한다"로 스왑 상태였는데, 이번 요청은 정확히 반대(빨강 = 아바타 오른손).

**변경**: `LandmarkRetargeter.cs`의 54점 인덱스 상수를 스왑 이전(파이썬 원래 라벨 그대로)
상태로 되돌림 -- `L_SHOULDER=2/R_SHOULDER=3`, `L_ELBOW=4/R_ELBOW=5`, `L_WRIST=6/R_WRIST=7`,
`L_HAND=12/R_HAND=33`. 이렇게 하면 `LandmarkSkeletonVisualizer.cs`가 이미 쓰고 있던 자연스러운
라벨(L_HAND=12=파랑=왼손, R_HAND=33=빨강=오른손)과 일치해서, 시각화의 "오른손=빨강"과 아바타의
실제 오른손이 같은 데이터를 보게 됨.

**주의**: 손가락 굽힘 부호 규칙(`bool flip = isLeftBone; if (isThumbBone && !isLeftBone) flip =
!flip;`)은 "어느 물리적 데이터를 쓰느냐"에 맞춰 튜닝된 것이었지 "어느 아바타 본이냐"가 아니었다
-- L_HAND/R_HAND를 서로 바꾸면서 이 규칙도 반전(`!isLeftBone`, `isThumbBone && isLeftBone`)해서
같은 물리 데이터에는 같은 부호가 유지되도록 함(반전 안 하면 손가락이 반대로 굽어 보일 것).

**영향 범위**: 이 인덱스 배정 변경은 캡처 데이터의 물리적 좌우가 바뀌는 것이므로, 10번 항목에서
실측으로 확정했던 "leftShouldBeFront" Z부호 판정이나 손목 관련 진단값도 이제 다른 물리 손을
가리키게 되어 재검증이 필요할 수 있음. Unity 실측 필요.

→ 사용자가 실제 적용해보니 반대로 도는 것으로 확인(2026-08-14, "아바타 적용할땐 반대로 돌아간거
같거든") -- 즉 이 인덱스 스왑 변경은 잘못된 방향이었음. **원래 스왑 상태(L_HAND=33/R_HAND=12,
finger flip 규칙도 원래대로)로 복원**. 좌우 반전 요구 자체는 데이터 인덱스가 아니라 **아바타
지오메트리 자체를 거울처럼 뒤집는 방식**으로 다시 구현: `mirrorAvatarLeftRight` Inspector
토글(기본 켜짐) 추가, `Awake()`에서 `CacheRestPose()`(Start)보다 먼저 루트 `transform.localScale`의
X를 -1로 만듦 -- rest 캐시가 이미 반전된 지오메트리 기준으로 잡히도록 순서를 지킴. Unity에서
메쉬가 뒤집혀 이상하게(backface 등) 보이지 않는지, 좌우가 실제로 원하는 대로 반전됐는지 실측
필요.

---

## 15. LandmarkRetargeter.cs 전면 재작성

**배경**: 9~14번 항목처럼 손목/손 앞뒤 순서 문제를 개별 패치(클램프, rate-limit, 결정적 축
선택, 국소 보정, L/R 재스왑 등)로 계속 땜질했지만 근본적으로 해결되지 않고 오히려 코드가
점점 더 이해하기 어려워짐. 사용자가 "유니티 다 지워 다시하자"로 재작성 요청(2026-08-14).
씬/아바타 임포트/StreamingAssets 모션 데이터는 그대로 두고, 계속 문제였던 리타게팅
스크립트(`LandmarkRetargeter.cs`)만 새로 짜기로 범위 확정.

**근본 원인 재정리**: 기존 손목 계산은 "방향(point) 맞추기 + 별도 SignedAngle로 계산한
비틀림(roll) 각도"로 나눠서 처리했는데, 이 분리된 roll 계산이 방향 벡터가 거의 정반대(180도
근처)일 때 수치적으로 불안정해지는 게 핵심 문제였음(11번 항목에서 확인). 클램프/rate-limit은
증상만 완화했지 이 불안정성 자체를 없애지 못함.

**재작성 내용**: 팔(어깨/팔꿈치) 본에 이미 쓰던 검증된 패턴("월드 델타 회전 = restWorldRot을
capturedDir로 보내는 회전, targetWorldRot = 그 델타 * restWorldRot")을 손목에도 그대로
적용하되, 방향 벡터 하나가 아니라 (가리키는 방향, 손바닥 법선) 두 벡터로 만든 완전한 기저
전체로 확장:
```
capturedBasis = LookRotation(capturedDir, palmNormal)
restBasis = LookRotation(restDir, restPalmNormal)   // CacheRestPose에서 한 번만 캐시
basisDelta = capturedBasis * Inverse(restBasis)
targetWorldRot = basisDelta * restWorldRot
```
`LookRotation`은 "두 벡터 사이의 회전축을 찾는" 방식이 아니라 forward/up 두 벡터로 기저를
직접 구성하는 방식이라, `FromToRotation`이 180도 근처에서 겪던 회전축 불안정 문제 자체가
없음. 이 방식으로 roll을 별도로 풀 필요가 사라져서, 그에 딸려있던 패치들(각도 클램프,
프레임당 변화량 제한, 결정적 축 선택 `RobustFromToRotation`, unwrap 추적)을 전부 제거함 --
코드가 훨씬 짧아지고, 팔/손목이 같은 하나의 패턴을 공유하게 됨.

**같이 제거한 것**: 양손 겹침 국소 보정(`ApplyHandOverlapCorrection`/`NudgeHandAlongAxis`, 7·10번
항목) -- 구조적 FK 한계에 대한 임시방편이었고 이번 재작성에서는 일단 빼고 핵심(손목 방향)부터
검증하기로 함. 필요하면 나중에 별도로 다시 설계해서 추가 가능. 프레임별 상세 진단 로그
(`[TWIST진단]`, `[겹침진단]`, `[손목값진단]`)도 정리하고, Start 시점 1회성 rest-pose
진단(`logRestPoseDiagnostics`)만 남김.

**유지한 것**: 54점 인덱스/L-R 스왑 규칙, 손가락 Kalidokit 방식(고정 축 + 굽힘각), 본 매핑
(NextBone), 아바타 좌우반전(`mirrorAvatarLeftRight`), 쿼터니언 부호 연속성(Dot<0 체크),
SentencePlayer가 쓰는 공개 API(`ApplyFrame`/`ApplyIdlePose`/`ComputeAllTargetRotations`/
`ApplySpecificRotations`) -- 전부 그대로라 `SentencePlayer.cs` 등 다른 스크립트는 안 건드림.

**검증 필요**: Unity 실측 전혀 안 됨. 손목 방향/비틀림이 자연스러운지, 기존에 잘 되던 팔
동작이 안 깨졌는지, 양손 앞뒤 순서 문제가 (겹침 보정 없이도) 어떻게 보이는지 확인 필요.

---

## 16. 아바타 전체 방향(Yaw) 회전 옵션 추가

**요청**: "아바타 전체 몸을 돌려줘"(2026-08-14). `avatarYawDegrees` Inspector 필드(기본
180도) 추가 -- `mirrorAvatarLeftRight`와 같은 패턴으로 `Awake()`에서 `CacheRestPose()`보다
먼저 루트를 Y축 기준으로 회전시켜서, rest pose 캐시가 이미 회전된 지오메트리 기준으로
잡히게 함. 0으로 두면 회전 없음.

---

## 17. 아바타 방향 조작 설정(좌우반전/Yaw) 제거 -- 순수 출력으로 복귀

**요청**: "미디어파이프 내가 뭐 바꾸라고 했던 설정들 다 삭제시키고 그냥 순수하게
나오게해줘"(2026-08-14). 16번 항목까지 사용자 요청으로 추가했던 `mirrorAvatarLeftRight`
(좌우반전)와 `avatarYawDegrees`(Y축 회전) 두 Inspector 필드를 완전히 삭제하고, `Awake()`를
`_animator = GetComponent<Animator>(); BuildSpecs();` 두 줄만 남긴 원래 상태로 복귀. 아바타는
이제 추가 반전/회전 없이 임포트된 원래 방향 그대로 나온다.

---

## 18. 아바타 방향(Yaw) 회전 재도입

**요청**: "아바타 실행전 기본서있는걸 반대로 했으면 좋겠어"(2026-08-14). 17번 항목에서
지웠던 `avatarYawDegrees`(기본 180도)를 다시 추가 -- `Awake()`에서 `CacheRestPose()`보다
먼저 루트를 Y축 기준으로 회전시킴.

**주의**: 이건 Play 모드가 시작될 때(런타임) 적용되는 스크립트 동작이라, 에디터에서 Play를
누르기 전 씬 뷰에 보이는 아바타 모습 자체는 바뀌지 않는다. 그 아바타 GameObject가 씬
파일에 저장돼 있지 않아서(런타임에 `.vrm`을 수동으로 드래그해 넣는 구조로 추정) 파일로
직접 고칠 수 없음 -- Play 전부터 반대로 보이길 원하면 사용자가 에디터에서 직접 Transform
Rotation Y를 180으로 바꿔야 함.

---

## 19. 아바타 회전 후 스켈레톤 오버레이(MediaPipe 시각화)가 안 맞음

**문제**: "미디어파이프 아바타랑 좌표 안맞거든"(2026-08-14). 18번 항목에서 아바타 루트에
`avatarYawDegrees`(180도) 회전을 다시 넣었는데, `LandmarkSkeletonVisualizer.DrawFrame`은
캡처 좌표 오프셋(`pa * scale`)을 월드축 기준으로 그대로 앵커 위치에 더하고 있어서, 아바타는
돌아갔는데 스켈레톤 오버레이는 예전 방향 그대로 남아 서로 어긋남.

**해결**: 오프셋을 앵커에 더하기 전에 아바타의 현재 월드 회전(`transform.rotation` -- 이
컴포넌트는 항상 Animator가 붙은 아바타 루트 GameObject에 붙으므로 이게 곧 아바타 회전값)만큼
같이 돌려주도록 수정 (`basePos + avatarRot * (pa * scale)`). 이제 `avatarYawDegrees`가
몇 도든 스켈레톤이 아바타와 같은 방향을 향한다.

---

## 20. 아바타 Yaw 회전 다시 제거

**문제**: 18번 항목에서 재도입한 `avatarYawDegrees`(180도)를 실제 Play 모드에서 실행해보니
사용자가 원치 않는 결과("아바타 왜 180도 돌아가있어", 2026-08-14) -- 방향 요구사항을 잘못
해석했음. 바로 제거 요청받음.

**해결**: `avatarYawDegrees` 필드와 `Awake()`의 회전 적용 코드를 다시 삭제 (17번 항목과 동일
상태로 복귀). `LandmarkSkeletonVisualizer.cs`의 회전 보정 코드(19번 항목)는 회전값이 0이면
무연산이라 안전하게 그대로 둠.

---

## 21. Unity 프로젝트 전체 삭제 -- 처음부터 다시 시작

**배경**: 17~20번 항목처럼 아바타 방향(좌우반전/Yaw 회전) 관련 요청이 추가->제거->재추가->
재제거로 계속 뒤집히고, 스켈레톤 오버레이까지 어긋나는 등 반복적인 시행착오가 누적됨.
사용자가 "그냥 다시 처음부터 하자 다지워줘" -> "유니티만 지워"로 범위를 확정
(2026-08-14): `hyoseon/unity/SignAvatar/` 전체(아바타 임포트, 씬, StreamingAssets의 3029개
글로스 모션 데이터, 모든 스크립트) 삭제, `recognize/`, `preprocess/`,
`hyoseon/motion_library*`(Unity 밖의 원본 생성 데이터)는 그대로 유지.

**실행**: 삭제 전 범위를 명확히 확인(전체 삭제 vs 스크립트만)받은 뒤 `rm -rf
hyoseon/unity/SignAvatar/` 실행. 스크립트/씬/StreamingAssets 중 git에 커밋된 부분은 git
히스토리로 복구 가능하지만, 에디터에서 직접 만든 미커밋 로컬 상태(씬 배치 등)는 복구 불가.

**다음 단계**: Unity 프로젝트를 처음부터 새로 만들어야 함 -- 아바타(.vrm) 재임포트, Humanoid
리깅 설정, StreamingAssets에 모션 라이브러리 재배포(`hyoseon/motion_library*/`는 남아있으므로
복사만 하면 됨), 리타게팅 스크립트 재작성 필요.

---

## 22. 새 프로젝트 재구성 + 스켈레톤 시각화 좌우 라벨 불일치

**진행**: `hyoseon/unity/sign/`에 Unity 2022.3.62f3 + UniVRM v0.131.2로 새 프로젝트 생성,
`LandmarkRetargeter.cs`/`SentencePlayer.cs`/`MotionClip.cs`/`MotionLibraryLoader.cs`/
`AvatarPayload.cs`/`LandmarkSkeletonVisualizer.cs`를 이전 프로젝트 내용 기준으로 재작성,
StreamingAssets에 사람/병원/가다 WORD 클립 + 테스트 문장 배포. 아바타 배치와 `SentencePlayer`
부착은 사용자가 이미 열어둔 에디터에서 직접 진행(배치 모드 자동화가 "프로젝트가 이미 다른
인스턴스에서 열려있음" 충돌로 크래시나서 CLI 자동화를 포기하고 수동 안내로 전환).

**문제**: 재생해보니 "아바타랑 미디어파이프 좌우반전됐는데"(2026-08-14) -- 아바타 실제
왼손이 스켈레톤 오버레이에서는 빨강(오른손 라벨)으로 그려져 둘을 같이 보면 좌우가 반대로
보임.

**원인**: `LandmarkRetargeter.cs`는 아바타를 올바르게 움직이기 위해 좌우 스왑된 인덱스
(`L_HAND=33/R_HAND=12`)를 쓰는데, `LandmarkSkeletonVisualizer.cs`는 원본 라벨 그대로
(비스왑, `L_HAND=12/R_HAND=33`)로 색을 칠하고 있어서 둘의 "왼쪽/오른쪽" 기준이 서로 달랐음.

**해결**: `LandmarkSkeletonVisualizer.cs`의 인덱스 상수를 `LandmarkRetargeter.cs`와 동일한
스왑 상태로 맞춤. 아바타의 실제 왼손 움직임과 스켈레톤의 파랑(왼손 라벨) 선이 같은 데이터를
가리키게 됨 -- 순수 시각화 색상 매핑 수정이라 실제 리타게팅 동작에는 영향 없음.

---

## 23. 아바타를 수동 회전시키면 동작 방향이 반대로 보임

**문제**: 사용자가 아바타 GameObject의 Transform Rotation Y를 180도로 직접 수정한 뒤 재생해보니
"미디어파이프 방향대로 따라가게... 부호가 반대인거같아"(2026-08-14) -- 아바타가 캡처 데이터와
반대 방향으로 움직이는 것처럼 보임.

**원인**: 리타게팅 전체가 "캡처 좌표(x,y,z)는 아바타 루트가 회전하지 않았을 때의 월드
좌표계와 직접 비교 가능하다"는 가정 위에서 동작한다 -- `restDir`/`restWorldRot` 등은 아바타의
실제(현재) 월드 트랜스폼에서 측정하는데, `capturedDir`(캡처 데이터에서 유도한 방향)은 항상
원본 좌표계 그대로였다. 아바타 루트를 돌리지 않았을 때는 두 좌표계가 우연히 일치해서 문제가
없었지만, 사용자가 루트를 180도 돌리자 restDir(이미 돌아간 아바타 기준)과 capturedDir(원본
좌표계 그대로)의 기준이 서로 어긋나면서 계산된 델타 회전이 반대로 나옴.

**해결**: `ComputeBoneTargetLocalRotation`에서 `capturedDir`과 손목 분기의 `palmNormal`을
아바타 루트의 현재 회전(`transform.rotation`)만큼 같이 돌려주도록 수정. 특정 각도에
하드코딩하지 않고 매 프레임 아바타의 실제 회전값을 읽어오므로, 아바타를 에디터에서 몇 도로
돌리든(사용자가 수동으로 바꾸든, 나중에 스크립트로 바꾸든) 캡처 데이터가 의도한 상대적인
동작 방향이 항상 보존된다.

→ 사용자 실측 확인: "오른손이 빨간 됐다 잘됐다 이건 해결했어"(2026-08-14) -- 해결 확인됨.

---

## 24. 스켈레톤 오버레이 위치/크기 미세조정 -- 최종값 고정

**과정**: 아바타와 스켈레톤(MediaPipe 시각화)이 자꾸 안 맞는다는 피드백이 이어져서
`LandmarkSkeletonVisualizer.cs`에 조절 가능한 파라미터를 하나씩 추가하며 맞춰나감(2026-08-14):
- `verticalOffset`: 위/아래 높이 보정
- `xAxisStretch`/`yAxisStretch`: 각 축만 따로 늘이는 배율 (균일 `scale`과 별개)
- `depthOffset`: 아바타 앞/뒤 깊이 보정 -- 아바타의 현재 회전(`transform.rotation`)을 반영해서
  적용하므로 아바타를 몇 도로 돌려놔도 "뒤"의 의미가 유지됨
- `SentencePlayer.skeletonScale`은 완전히 제거함 -- 매 프레임 `LandmarkSkeletonVisualizer.scale`을
  덮어써서 Play 모드 중에 직접 조절해도 반영이 안 되는 문제가 있었음(중복 필드 자체를 없애서 해결)

**결과**: 사용자가 에디터에서 직접 슬라이더로 맞춰서 "아바타랑 거의 똑같다"고 확인
(스크린샷: `C:\Users\HYOSEON\Desktop\1.png`). 최종값을 코드 기본값으로 고정:
`scale=0.15, verticalOffset=0.13, xAxisStretch=2.03, yAxisStretch=1.2, depthOffset=-0.03`.

---

## 25. 엄지손가락이 굽는 각도(delta)는 정상인데 화면엔 거의 안 보임

**문제**: "엄지손가락 안굽어지는거같거든"(2026-08-14, 새 프로젝트에서 재확인). 예전 프로젝트에서
의심했던 "restThumbAxis가 0벡터" 가설은 진단 로그로 배제됨(경고 안 뜸).

**진단**: `[엄지진단]` 로그 추가해서 실제 계산값 확인 -- capturedBendAngle/restBendAngle의
차이(delta)가 프레임마다 10~45도 정도로 충분히 크게 나오고 있었음(축이 죽은 게 아니었음).
그런데 `LeftThumbIntermediate`/`LeftThumbDistal`의 `localAxis`가 거의 정확히 `(0.00, -1.00,
0.02)`로 찍힘 -- 거의 순수한 한 축.

**원인**: 엄지 3관절(Proximal/Intermediate/Distal)이 전부 같은 월드 축(`_restThumbAxisLeft/
Right`, Proximal 기준으로 한 번만 계산)을 공유하는데, 각 관절이 자기 부모의 회전으로 그
축을 로컬 변환하다 보니, Intermediate/Distal 관절에서는 그 축이 우연히 "본 자기 길이 방향"과
거의 평행하게 나옴. `AngleAxis(delta, 그 축)`으로 회전을 주면 옆으로 굽는 게 아니라 뼈 자신의
축을 중심으로 "비틂"이 되어버려서, delta 각도 자체는 정상인데 원통형 본이 그 자리에서 돌기만
할 뿐 화면상 변화가 거의 안 보임.

**해결**: `CacheRestPose`에서 엄지 굽힘축을 로컬로 변환하기 전에, 그 본의 rest 방향
(`_restDir[spec.bone]`)에 대해 Gram-Schmidt로 직교화(`restAxis - dot(restAxis,boneDir) *
boneDir`)해서 항상 본 방향과 수직인 성분만 남기도록 수정. 이러면 어떤 관절에서도 회전이
"비틂"이 아니라 "옆으로 굽힘"으로만 나오게 보장됨. 나머지 4개 손가락(공유 축을 그대로 쓰는
방식)은 지금까지 문제 보고가 없어 그대로 둠(엄지만 이 문제가 생긴 이유는 엄지 특유의 마주보는
관절 구조 때문으로 추정). Unity 실측 검증 필요.

---

## 26. 엄지 안 굽는 문제 재추적 -- Constraint/스키닝 배제, 노이즈 필터로 해결 시도

**재진단**: 25번 항목의 Gram-Schmidt 축 보정 후에도 "안굽어" 재확인됨(2026-08-14). 사용자가
"완전히 얼어붙은 것처럼 전혀 안 움직임"이라고 해서 컴포넌트 레벨 원인(다른 무언가가 매 프레임
값을 되돌림)으로 방향을 바꿈. VRM(glTF) 파일을 파이썬으로 직접 열어 확인:
- `VRMC_node_constraint` 확장 자체가 이 모델에 없음 -- Constraint 컴포넌트 가설 배제.
- 엄지 중간/끝 관절 노드가 스프링본 joints 목록에 없음 -- 스프링본 개입 가설도 배제.
- 스킨 가중치 확인 결과 엄지 중간/끝 관절에 실제로 상당한 정점 가중치가 걸려 있음(219, 318)
  -- 스키닝 자체는 정상.
- VRM 파일의 실제 노드 계층을 추적해서 정확한 Hierarchy 경로 제공: `Root > J_Bip_C_Hips >
  J_Bip_C_Spine > J_Bip_C_Chest > J_Bip_C_UpperChest > J_Bip_L_Shoulder > J_Bip_L_UpperArm >
  J_Bip_L_LowerArm > J_Bip_L_Hand > J_Bip_L_Thumb1 > J_Bip_L_Thumb2 > J_Bip_L_Thumb3`.

사용자가 Scene 뷰에서 해당 본을 직접 선택해서 재생 중 기즈모 회전을 확인한 결과 "회전
해"(본 자체는 실제로 회전하고 있음) -- 즉 "완전히 얼어붙음"은 메쉬 기준 인상이었고, 본
Transform 자체는 정상적으로 갱신되고 있었음. Constraint/스키닝 문제가 아니라, 25번 항목에서
이미 관찰했던 캡처 굽힘 각도의 심한 프레임간 요동(예: 5도->49도->9도->45도)이 진짜 원인일
가능성이 다시 유력해짐 -- 본이 매 프레임 흔들리기만 하고 한쪽으로 확실히 굽은 자세에 도달하지
못해 메쉬 상으로는 "안 굽는" 것처럼 보이는 것.

**해결**: `fingerAngleNoiseFilter`(기본 0.3) 추가 -- 캡처된 굽힘 각도 자체에 저역통과 필터를
적용해서(`_smoothedBendAngle` 딕셔너리로 이전 프레임 값과 블렌딩), 회전 목표 자체의 노이즈를
줄임. 기존 `fingerSmoothing`(최종 회전에 적용)과는 별개 단계 -- 목표 자체가 흔들리면 출력을
아무리 부드럽게 해도 흔들리는 목표를 계속 쫓아가느라 순 이동량이 상쇄되는 문제를 더 근본적으로
해결하기 위함. Unity 실측 검증 필요.

---

## 27. VM 서버 <-> Unity 통신 1단계 구축 (스텁)

**배경**: 전체 파이프라인("한국어 텍스트 -> KoBART kor2gloss -> 글로스 JSON -> Unity 재생")
중 Unity 재생(⑤)만 완성되어 있고, 그 앞단(음성인식, KoBART kor2gloss 학습, 서버화, Unity와의
통신)은 없었음. 사용자 요청으로 "Unity <-> VM 서버" 통신부터 먼저 만들기로 함(2026-08-14).

**VM 확인 결과**: `/home2/surbjun/KOREN`에 프로젝트가 이미 git 체크아웃되어 있고, conda 환경
`hand2`에 torch/transformers는 있지만 fastapi/uvicorn은 없었음(설치함). GPU(V100 16GB) 여유
있음. **kor2gloss/gloss2kor 학습된 KoBART 체크포인트가 아직 없음** -- 즉 진짜 번역 모델은 아직
없는 상태.

**해결(1단계, 스텁)**:
1. `recognize/hand2/src/server/serve.py` 추가 -- FastAPI로 `POST /translate` 엔드포인트.
   실제 KoBART 대신, 입력 텍스트에서 WORD 단독 녹화로 존재하는 글로스(사람/병원/가다)의
   활용형(가요/갑니다/가다/간다 등)을 찾아 등장 순서대로 `AvatarPayload`를 구성하는 규칙
   기반 스텁. `avatar_contract.py::build_payload()` 재사용. VM에서 `127.0.0.1:8765`에만
   바인딩(외부 노출 안 함).
2. VM에 새 방화벽 포트를 열지 않고, 이미 열려있는 SSH(11000)의 **로컬 포트 포워딩**으로 접근:
   `ssh -p 11000 -L 8765:127.0.0.1:8765 surbjun@10.246.246.39`. 이 터널이 켜져 있는 동안
   Unity(또는 curl)가 `http://localhost:8765/translate`로 요청하면 VM 서버로 그대로 전달됨.
3. `SentencePlayer.cs`에 `useServerPayload`/`serverUrl`/`inputText` 필드와
   `FetchPayloadFromServer()`(UnityWebRequest POST, JSON 파싱) 추가. 토글을 끄면 기존처럼
   로컬 `testPayloadPath` 파일을 그대로 쓰므로 서버 없이도 계속 테스트 가능 -- 이번 세션
   내내 지켜온 "되돌릴 수 있게" 원칙 유지.

**검증**: curl로 VM 자체(`127.0.0.1:8765`)와 SSH 터널을 통한 Windows 쪽(`localhost:8765`)
양쪽에서 `/translate`, `/health` 정상 응답 확인. "저 사람 병원 가요" -> 사람/병원/가다 3개
글로스 순서대로 정상 반환 확인(첫 시도에서 "가요"가 "가다"로 안 잡히는 활용형 매칭 버그
발견 후 수정). Unity Play 모드에서의 실측은 아직 필요.

**다음 단계**: kor2gloss KoBART가 학습되면 `serve.py`의 스텁 로직만 실제 모델 추론으로
교체(엔드포인트/스키마는 그대로 유지).

---

## 28. kor2gloss 학습 착수했으나 한국어 문장 텍스트 데이터 자체가 없어서 보류

**시도**: 27번 항목 서버에 진짜 KoBART kor2gloss 모델을 붙이려고 학습을 시작함(2026-08-14).
VM의 `recognize/hand2/data/aihub_morpheme/morpheme/`(18개 폴더, 42만 개 JSON, 카메라 앵글
5개 중복)에서 정면(F) 각도만 심볼릭 링크로 골라 중복 없는 84,000개 학습 후보 파일을 준비함.

**발견한 문제**: 학습 전 검증 절차로 실제 파일 스키마를 열어봤더니, `dataset.py::build_pairs`가
기대하는 필드(`sign_script.sign_gestures_strong`, `krlgg_sntenc.koreanText`)와 실제 파일
구조(`{metaData, data: [{start, end, attributes: [{name}]}]}`)가 다름. 특히 **문장 전체의
한국어 번역문(`koreanText`)이 파일 안에 아예 없음** -- 폴더 전체(25,000개)를 grep으로
확인해도 `koreanText` 문자열이 포함된 파일이 0개. `data/sen_gloss_pairs_input.jsonl`(2000개
뿐, 글로스만 있음), `aihub_sen_vocab*.json`(단어 목록뿐) 등 VM에 있는 다른 후보 파일들도
전부 한국어 문장 번역문은 없었음.

**결론**: kor2gloss 학습에 필요한 (한국어 문장, 글로스) 병렬 말뭉치 중 "한국어 문장" 쪽
데이터가 지금 VM에 다운로드된 범위 안에는 없다 -- 코드 버그가 아니라 데이터 자체가 없는
문제라 지금 당장 해결 불가. 사용자 확인 후 **kor2gloss 학습은 보류**, 다른 작업으로 전환.
필요한 데이터(문장 라벨/번역 주석)를 AIHub에서 추가로 받아와야 재시도 가능 -- Downloads의
`[라벨]` 계열 zip들(아직 내용 확인 안 함)이 후보일 수 있음.

---

## 30. 아바타 모션 데이터 소스를 MediaPipe -> AIHub 공식 OpenPose 3D로 전환 착수

**배경**: 사용자가 데이터 소스 전체를 MediaPipe에서 "AIHub가 준 keypoint"로 바꾸자고 요청.
처음엔 VM에 진짜 3D keypoint가 있는지 자체가 불확실했음 -- `recognize/hand2/data/`를
훑어봤을 때 `_openpose_check/`에 있던 건 "Mediapipe-to-OpenPose-JSON"이라는 깃허브 툴로
우리 MediaPipe 결과를 OpenPose 스키마로 재포장한 것처럼 보여서 처음엔 "진짜 3D 데이터가
없다"고 잘못 판단했음.

**재확인**: 사용자가 직접 위치를 알려줌 (`~/Downloads/수어 영상/1.Training/`,
`[라벨]NN_real_sen_keypoint.zip` 형식). 그 zip들을 이미 걸러서 뽑아둔 결과물이
`data/_openpose_check/extracted/01/`에 있었고, 프레임 json을 직접 열어보니
`pose_keypoints_2d` 말고 `pose_keypoints_3d`/`hand_left_keypoints_3d`/
`hand_right_keypoints_3d`/`camparam`(카메라 파라미터)까지 전부 들어있는 **진짜 5카메라
삼각측량 3D 데이터**였음. `tools/compare_mediapipe_openpose.py`(2D만 비교),
`tools/filter_openpose_keypoints.py`(zip에서 우리 어휘 글로스만 걸러 저장, 사용자가
수동으로 받은 zip을 처리) -- 관련 도구가 이미 VM `recognize/hand2/tools/`에 있었음
(로컬 git에는 없어서 이전 세션 요약에서 "스크립트를 못 찾음"으로 잘못 기록됐던 것).

**남은 문제**: 지금 다운로드된 keypoint zip은 SEN(문장) 11~16번뿐이고, 우리가 쓰는
WORD 단독 녹화 글로스(사람/병원/가다)는 WORD 카테고리라 아직 없음. WORD keypoint zip은
사용자가 AIHub 사이트에서 직접(로그인 필요) 받아야 함 -- SSH로 자동 다운로드 불가
(`tools/aihub_download_and_extract.py`의 filekey 방식은 **영상** 전용 상품이고, keypoint
라벨은 별도 상품이라 filekey를 모름). 또한 "provider 번호가 실제 화자와 무관한 임의
업로드 청크"라는 게 이전에 영상에서도 확인된 사실이라(#6 관련), 어느 WORD keypoint 청크에
사람/병원/가다가 들어있는지 미리 알 수 없음 -- `filter_openpose_keypoints.py --watch`가
어차피 934어휘(`aihub_sen_vocab_v2.json`, 사람/병원/가다 포함 확인됨) 기준으로 자동
필터링하므로 아무 청크나 받아서 감시 모드로 던져두면 됨.

**좌표계 변환**: OpenPose 3D 원시값 실측(z~2300~2400 같은 카메라 기준 절대 mm값) 결과,
MediaPipe와 달리 절대 좌표라 `normalize.py`의 "z는 재센터링 안 함" 규칙을 그대로 쓰면 안
됨 -- x/y/z 전부 어깨중심으로 재센터링 후 어깨너비로 스케일하도록 새로 작성
(`hyoseon/preprocess/build_motion_library_openpose.py`). y/z 부호 반전(`to_unity_space`)은
기존 MediaPipe용과 동일하게 재사용 가능함을 실측으로 확인(SEN0001 샘플 프레임 파싱 결과:
nose가 neck보다 y+로 높고, 팔이 아래로 갈수록 y 감소, 좌우 어깨 대칭, pose-wrist와
hand-wrist 위치가 서로 근접 -- 전부 물리적으로 타당함). body25->body12 매핑은
`compare_mediapipe_openpose.py`의 실측값 `BODY25_MAP=[0,1,5,2,6,3,7,4,16,15,18,17]` 재사용.

**다음 단계**: 사용자가 WORD keypoint zip을 받으면 `filter_openpose_keypoints.py`로
걸러낸 뒤 `build_motion_library_openpose.py --source-dir /tmp/keypoints_openpose_filtered`
실행 -> `hyoseon/motion_library_word_only_openpose/`에 결과 생성 (기존 MediaPipe 버전은
안 건드리고 유지, 비교/롤백 가능하게).

**진행(같은 날)**: WORD keypoint 다운로드는 사용자가 "일단 있는거나 적용해보고싶어"로
보류하고, 자동 다운로드 스크립트(`tools/aihub_download_word_keypoints.py`, filekey
39600~39616 -- `aihubshell -mode l -datasetkey 103`로 실측)만 준비해두고 실행은 안 함.
대신 이미 받아둔 SEN keypoint zip 11번(`[라벨]11_real_sen_keypoint.zip`, 10GB)을
`filter_openpose_keypoints.py`로 걸러보니 문장 2000개(REAL01 기준) 확보됨 -- 그 안에서
형태소 라벨을 뒤져 병원(22개 문장), 가다(206개), 사람(2개) 전부 발견함(WORD 없이도
SEN-cut으로 대체 가능 확인). 사용자가 "그중 하나만 해보자"고 해서 "택시 기본 오천원"
(SEN0037, 3글로스)을 선택 -> `build_motion_library_openpose.py`의 `WORDS` 딕셔너리를
이 문장으로 바꿔 실행, 검증 완료(택시 15프레임/기본 17프레임/오천원 28프레임).
`hyoseon/unity/sign/Assets/StreamingAssets/MotionLibrary/`에 `택시.json`/`기본.json`/
`오천원.json` 추가, 테스트 페이로드 `TestPayload/taxi_openpose_sentence.json` 추가
(`SentencePlayer.testPayloadPath`를 이걸로 바꾸면 재생됨). Unity Play 모드 확인은 아직
사용자 몫으로 남음.

---

## 31. "문장 하나 재생"에서 "글로스 나열 -> 아바타" 전체 라이브러리로 확장

**배경**: #30에서 만든 건 문장 하나(택시 기본 오천원)짜리 테스트였는데, 사용자의 실제
목표는 그게 아니라 "글로스나열->아바타" -- 임의의 gloss_sequence가 와도 각 글로스를 찾아
이어 재생할 수 있는 범용 라이브러리. `1.Training` 안의 keypoint zip **전부**(11~16번,
이미 다운로드됨) 대상으로 확장하기로 함.

**진행**:
1. `filter_openpose_keypoints.py`로 남은 zip 12~16번도 마저 필터링(각 10GB, 약 3분씩,
   전부 F뷰 2000개씩 통과 -- L/R/U/D 각도 4개를 뺀 나머지). 이상하게도 6개 zip을 다
   처리해도 REAL01(화자1) 기준 고유 문장 수는 2000개로 그대로였음 -- 6개 zip이 같은
   2000문장을 화자만 다르게(REAL02~20) 나눠 담고 있었던 것으로 보임(`filter_openpose_keypoints.py`
   의 멱등성 체크 덕에 중복 재작업 없이 그냥 스킵됨). REAL01만 써도 2000개 문장 확보,
   충분.
2. `build_gloss_library_openpose.py` 새로 작성: `build_motion_library.py`(MediaPipe판)와
   같은 패턴으로 문장들을 훑으며 처음 등장하는 글로스만 저장, 이미 확보한 글로스는 건너뜀.
3. **병렬화**(사용자 요청 "cpu 좀 써서 빠르게"): `--shard-index/--shard-count`로 영상
   목록을 16등분, `aihub_download_and_extract.py`와 같은 SHARD_COUNT=16 패턴 재사용.
   프로세스 간 공유 메모리가 없어서 "이미 확보한 글로스" 판단을 인메모리 dict 대신
   `OUT_DIR`에 그 파일이 이미 있는지로 검사(파일 존재 = 이미 확보). 완벽한 동시성은
   아니지만(같은 글로스를 두 샤드가 동시에 처음 발견하면 드물게 중복 작업) 결과 품질에는
   영향 없음. **taskset 코어고정은 의도적으로 안 씀** -- `aihub_download_and_extract.py`
   개발 중 실측으로 이미 27% 느려짐이 확인되어 금지된 방식(#7 근처 커밋 참고).
4. 16개 프로세스 동시 실행 -> 전부 수 초~수십 초 안에 완료, 최종 **318개 글로스** 확보
   (SEN 코퍼스가 원래 커버하도록 설계된 318어휘 전체 -- `filter_openpose_keypoints.py`의
   "SEN은 전체가 이미 318어휘 안" 주석과 정확히 일치, 완전 커버리지 확인). 용량 28MB.

**적용**: 기존 `hyoseon/unity/sign/Assets/StreamingAssets/MotionLibrary/`(MediaPipe 소스,
9개 파일)를 `_MotionLibrary_mediapipe_backup/`에 백업 후, 새 318개 OpenPose 글로스 클립
전체로 통째로 교체. 기존에 있던 9개(사람/병원/가다/여기/지하철/도착/택시/기본/오천원)
전부 새 318개 안에 포함되는 것 확인함 -> 데이터 소스가 완전히 MediaPipe에서 OpenPose로
전환됨. `MotionLibraryLoader`/`SentencePlayer`는 gloss_id 기반 파일 조회라 코드 변경
없이 그대로 작동.

---

## 32. Unity <-> 서버 연동: UI 클릭 -> 큐 폴링 -> WebSocket 실시간 push로 세 번 전환

**배경**: ①(텍스트->글로스) 서버 연동을 실제로 손으로 테스트해보고 싶다는 요청에서 시작해서,
세 가지 방식을 순서대로 시도/교체함.

1. **텍스트 입력 UI(InputField+Button)**: Unity 씬 안에 직접 입력창을 만들어 버튼 누르면
   `SentencePlayer.PlayFromText()` 호출. 씬에 UI 오브젝트 수동 배치가 필요해서 사용자가
   Hierarchy 조작에 어려움을 겪음(우클릭 메뉴 위치 헷갈림, "다 사라졌어" 등). 자동 연결용
   에디터 메뉴 스크립트(`Assets/Editor/WireTextInputUI.cs`, `[MenuItem]`)까지 만들었으나
   사용자가 "그냥 내가 드래그할게, 지워줘"로 결정 -- 삭제함. `TextInputUI.cs`/
   `SentencePlayer.PlayFromText()` 자체는 남겨둠(나중에 필요하면 재사용 가능).
2. **서버 큐 폴링**: "그냥 서버에서 원하는 글로스 요청하면 재생되게" 요청 -- Unity 씬 안에서
   아무것도 안 눌러도 되게, 서버에 `POST /queue`로 문장을 넣어두면 Unity가 `GET /queue/latest`
   를 주기적으로(`pollIntervalSeconds`, 기본 2초) 확인해서 새 id를 발견하면 자동 재생하는
   방식으로 전환. 이후로는 내가 SSH로 서버에 직접 글로스를 넣어주는 식으로 테스트 진행
   (Windows curl로 한글 넣으면 인코딩 깨지는 문제 발견 -- #29 참고, 파일로 우회).
3. **WebSocket**: 폴링 지연(최대 `pollIntervalSeconds`)이 거슬려서 주기를 줄일지 물어봤더니
   사용자가 "실시간이 중요해서 전환해야 할 것 같다"고 결정. `serve.py`에 `/ws` WebSocket
   엔드포인트 추가(`POST /queue`가 들어오면 연결된 모든 WebSocket 클라이언트에 즉시
   `_broadcast`, `websockets` 패키지 새로 설치 필요했음). Unity 쪽은 `System.Net.WebSockets.
   ClientWebSocket`을 백그라운드 `Task`로 돌리고, 수신 메시지는 스레드안전
   `ConcurrentQueue<string>`에 쌓아뒀다가 `Update()`(메인 스레드)에서 꺼내 파싱/재생 --
   Unity API가 메인 스레드에서만 호출 가능해서 필요한 구조. SSH 터널이 이 세션에서 여러 번
   끊긴 걸 겪어봐서, 연결이 끊기면 `webSocketReconnectSeconds`(기본 1초) 간격으로 자동
   재연결하는 루프로 처음부터 구현함. 폴링 코드는 지우지 않고 그대로 남김(폴백용, 토글로
   독립적으로 켜고 끌 수 있음).

**부수적으로 발견/수정한 문제**:
- **부분 문자열 오매칭**: 스텁의 글로스 매칭이 `in text` 방식이라, "하나"를 보내면 "나"까지,
  "장애인복지카드"를 보내면 "카드"까지 별개 글로스로 잡히는 문제(길이 내림차순 정렬만으로는
  안 막아짐 -- 순서만 바꿀 뿐 짧은 후보도 여전히 독립적으로 검사됐음). 긴 후보부터 먼저
  매칭시키고 그 글자 위치를 "소비됨"으로 표시해서, 이미 매칭된 구간 안의 더 짧은 글로스는
  건너뛰도록 수정(`_match_glosses`의 `consumed` 배열). "기본요금"에서 "기본"이 잡히는 것
  같은 정상적인 조사/활용형 부분매칭은 그대로 유지됨(충돌이 없는 케이스라).
- **대기 포즈가 T포즈로 멈춤**: `loopPlayback`을 끄면 재생 끝나고 `ApplyIdlePose()`가
  호출되는데, 원래 손목만 identity로 리셋하던 걸 "팔도 안 풀어줘서 그대로 멈춰있다"는
  리포트로 위팔/아래팔까지 identity 리셋하도록 확장했다가, 이 아바타의 rest pose 자체가
  T포즈(팔이 수평)라서 오히려 T포즈로 굳어버림(스크린샷으로 확인). `ComputeBoneTargetLocalRotation`
  의 일반 팔 분기와 같은 "rest 방향 -> 목표 방향 델타를 rest 회전에 곱한다" 패턴을 재사용해서,
  identity 대신 실제로 월드 아래(`Vector3.down`) 방향을 향하도록 위팔/아래팔 회전을 계산하는
  방식으로 다시 수정. 위팔을 먼저 적용해야 아래팔의 parent.rotation이 갱신된 값으로 읽힌다는
  점이 포인트.
- **SSH 로컬 포트포워딩 터널이 자주 끊김**: 원인 특정은 못 했지만(VM idle timeout 추정)
  반복적으로 발생 -- `ServerAliveInterval=30 -o ServerAliveCountMax=3` 옵션 추가 + 끊기면
  자동 재연결하는 `while true; do ssh ...; sleep 2; done` 루프로 감싸서 완화. WebSocket
  클라이언트 쪽도 별도로 자체 재연결 로직을 가지므로 이중으로 방어됨.

---

## 33. WebSocket 연동 후 실제 지연시간(latency) 측정

**배경**: WebSocket으로 전환한 뒤 "실시간이 되나?"를 실측으로 확인하고 싶다는 요청. 큐에
글로스를 넣는 시점(curl 요청 시작)부터 Unity가 실제로 재생을 시작하는 시점까지를 4단계로
쪼개서 측정: **요청→응답**(HTTP POST /queue 왕복), **응답→수신**(서버 브로드캐스트가
Unity WebSocket에 실제로 도달), **수신→재생**(Unity가 메시지 받고 재생 시작하기까지 내부
처리), **총합**.

**측정 방법**: Unity `Editor.log`(`%LOCALAPPDATA%/Unity/Editor/Editor.log`)에 이미
`Debug.Log`로 "WebSocket으로 새 문장 수신"/"문장 재생 시작" 줄이 실시간으로 찍히고 있다는
걸 이용 -- 별도 계측 코드 추가 없이, `tail -f`로 그 로그 파일을 감시하다가 해당 줄이
나타나는 순간의 시스템 시각(`date +%s.%N`)을 같이 찍고, curl 요청 보내기 직전/응답 받은
직후의 시각과 비교. 같은 로컬 머신이라 시계 동기화 문제가 없어서 이 방식으로 충분히
정확한 상대 시간차를 잴 수 있었음.

**측정값(글로스 20개 기준, 여러 번 반복)**:
| 구간 | 좋을 때 | 나쁠 때 |
|---|---|---|
| 요청→응답 | ~325ms | ~340ms (거의 고정비용) |
| 응답→수신 | ~11~201ms | ~686ms |
| 수신→재생 | ~92~100ms | ~247ms(에디터 창 비포커스 상태였을 때) |
| 총합 | ~600~650ms | ~1.1초 |

**발견 1 -- 에디터 창 포커스와 "수신→재생" 구간의 관계**: Unity는 에디터 창이 비활성
(포커스 없음)일 때 프레임레이트를 스스로 낮춘다. `SentencePlayer`는 WebSocket 수신을
백그라운드 스레드(Task)에서 받아 `ConcurrentQueue`에 쌓아두고, 메인 스레드의 `Update()`
(매 프레임 1회)에서 꺼내 재생을 시작하는 구조라 -- 프레임레이트가 낮으면 "다음 프레임까지
기다리는 시간"이 그만큼 늘어남. 에디터 창을 클릭해서 포커스하면 이 구간이 100ms 이하로
줄어드는 걸 확인. (참고로 스켈레톤 디버그 오버레이가 매 프레임 그리기 연산을 하고 있어서
프레임레이트 자체를 깎아먹고 있었을 수도 있음 -- `SentencePlayer.showSkeletonOverlay`
기본값을 `false`로 바꿔서 완화, 2026-08-15.)

**발견 2 -- SSH 터널이 오래 켜져 있을수록(또는 여러 번 끊겼다 재연결될수록) "응답→수신"
구간이 점점 느려짐**: 같은 조건에서 반복 측정했더니 11ms -> 284ms -> 686ms로 계속
나빠지다가, 터널을 완전히 새로 열자(기존 프로세스 종료 후 재연결) 다시 201ms로 회복됨.
정확한 원인(터널 내부 버퍼링 누적? 커널 소켓 상태?)은 특정 못 했지만, 터널이 오래된
것 같으면(응답 속도가 눈에 띄게 느려지면) 새로 여는 게 확실한 완화책임을 확인.

**결론**: 문자열 매칭 스텁 기준으로는 총 0.6~1.1초 -- "거의 실시간"에 가까움. 다만 지금
병목의 상당 부분(요청→응답, 응답→수신)은 테스트용으로 뚫어놓은 SSH 터널 자체의 한계라
실제 배포 환경에선 없어질 가능성이 높고, 반대로 아직 안 재본 진짜 병목(KoBART 실제 추론
시간)이 나중에 추가될 예정이라 "진짜 실시간이 되는지"는 kor2gloss 모델이 붙어야 최종
확인 가능.

---

## 34. 병렬 글로스 라이브러리 빌드가 파일 17개를 손상시킴 (동시 쓰기 경합)

**증상**: 영상 녹화용으로 20개 글로스를 재생했는데 그중 "항상"/"지갑" 두 개만
"모션 클립 없음"으로 재생이 안 됨. 근데 그 두 파일은 `StreamingAssets/MotionLibrary/`에
분명히 존재함 -- 파일이 없는 게 아니라 있는데도 못 읽는 상황.

**원인 조사**: 로컬에서 `항상.json`을 직접 `json.load()`로 열어보니 `Extra data: line 1
column 158142` 파싱 에러. JSON이 깨져있었음. 318개 전체를 훑어보니 17개가 같은 방식으로
손상되어 있었음(`3, 5분, 갈아타다, 공항, 국립박물관, 기본, 돈받다, 돈주다, 되다,
발생하다, 밤, 샛길, 영등포, 오케이, 지갑, 항상, 화나다`). `MotionLibraryLoader`가
파일명이 아니라 JSON 안의 `gloss_id` 필드를 키로 쓰는데, 파싱 자체가 실패하니 그 클립이
아예 딕셔너리에 안 들어가서 "없음"으로 보였던 것.

**근본 원인**: #31에서 만든 `build_gloss_library_openpose.py`를 16개 프로세스로 병렬
실행했을 때(샤딩, 각자 다른 영상을 담당), "이미 확보한 글로스인지"는 파일 존재 여부로만
검사했음. 만약 서로 다른 두 샤드가 정확히 같은 타이밍에 같은 글로스를 "아직 없음"으로
판단하고 동시에 `open(path, "w")`로 같은 파일에 쓰기 시작하면, 두 프로세스의 write()가
파일 하나에 겹쳐써져서 내용이 섞임(한쪽 JSON 뒤에 다른 쪽 JSON 일부가 붙는 형태 --
"Extra data" 에러랑 정확히 일치). 당시 코드 주석에 "중복 작업은 낭비일 뿐 결과물엔
영향 없음"이라고 적어뒀었는데 **틀린 가정**이었음 -- 동시 쓰기 자체가 파일을 깨뜨릴 수
있다는 걸 놓침.

**해결**: `build_gloss_library_openpose.py`를 임시 파일에 먼저 쓰고
`os.replace()`(원자적 교체)로 최종 경로에 덮어쓰도록 수정. 이러면 두 프로세스가 경합해도
마지막에 replace한 쪽의 완전한 내용만 남고 절대 안 섞임(운영체제가 파일 교체 자체를
원자적으로 보장). 손상된 17개 파일은 삭제 후 단일 프로세스로 재생성, VM/로컬/Unity
StreamingAssets 세 군데 전부 318개 JSON 유효성 재검증 완료(전부 정상).

**교훈**: "동시 쓰기가 있어도 결과물 품질엔 영향 없다"는 가정을 세울 때, 파일 쓰기 자체의
원자성까지 같이 확인했어야 함 -- 마지막에 이기는 프로세스가 "완전한 파일을 쓰는 것"과
"완전한 파일로 교체하는 것"은 다른 이야기였음.

---

## 29. 기타 자잘한 버그

- **스켈레톤 디버그 시각화가 아바타에서 멀리 떨어져 보임**: 앵커를 GameObject의 raw Transform이
  아니라 Animator의 `UpperChest`/`Chest`/`Hips` 본 위치로 변경해서 해결.
- **스켈레톤 오버레이 Z축이 아바타와 안 맞음**: MediaPipe의 절대 깊이 스케일과 아바타 로컬
  스케일이 달라서 발생 → NECK 포인트 기준으로 재센터링 후 스케일 적용.
- **에디터에서 스켈레톤 스케일 슬라이더를 움직여도 반영 안 됨**: `Awake()`에서 한 번만 값을
  복사해오던 게 원인 → 매 프레임 재동기화하도록 수정.
- **VM 전체 파일 검색(24만개)이 300초 근처에서 계속 타임아웃**: 단일 스레드 검색이 느려서
  발생 → `nohup ... & disown`으로 SSH 세션과 무관하게 완전히 분리 실행 + `xargs -P 16`으로
  병렬화해서 해결.
- **Windows curl로 한글 POST body 보내면 서버가 "error parsing the body"** (2026-08-15):
  `curl -d '{"text":"위험"}'` 형태로 커맨드라인에 한글을 직접 넣으면 Windows 쪽 인코딩
  문제로 서버(FastAPI)에 깨진 바이트가 도착함(ASCII만 있는 `{"text":"test"}`는 정상 동작
  해서 인코딩 문제로 좁힘). UTF-8로 파일에 먼저 써두고 `curl --data-binary @file.json`으로
  보내서 해결.

---

*이 문서는 계속 갱신됩니다. 새로운 문제가 생기고 해결되면 위 형식(문제/원인/해결)으로 이어서
추가하세요.*
