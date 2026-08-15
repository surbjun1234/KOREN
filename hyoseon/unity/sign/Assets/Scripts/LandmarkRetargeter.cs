using System.Collections.Generic;
using UnityEngine;

// 54점(MotionClip.cs 주석 참고) 랜드마크 위치를 Humanoid 본 로컬 회전으로 변환해 적용한다.
//
// 핵심 아이디어: 각 본의 "rest 방향"(T포즈에서 부모->본 끝 방향)과 "rest 월드 회전"을
// Start()에서 (아직 아무것도 포즈하기 전에) 실제 로드된 아바타에서 직접 캐시해 둔다.
// Python은 .vrm을 열지 않으므로 이 정보를 모른다 -- 그래서 회전이 아니라 위치만 굽고,
// 실제 리그를 쥐고 있는 Unity 쪽에서 위치->회전 변환을 한다.
//
// 팔(어깨/팔꿈치) 본: 프레임마다 capturedDir(자식점-부모점) 방향 하나로 계산한다.
//   worldDelta = FromToRotation(restDir, capturedDir); targetWorldRot = worldDelta * restWorldRotation
//   localRotation = Inverse(parent.rotation) * targetWorldRot  (parent는 이미 이번 프레임에 처리됨 -- top-down 순서 필수)
//
// 손목(Hand) 본: 위와 같은 패턴을 방향 하나가 아니라 (가리키는 방향, 손바닥 법선) 두 벡터로
// 만든 기저 전체로 확장한다. LookRotation(dir, up)으로 rest/캡처 각각의 기저를 만들고,
// 그 사이의 델타를 구해서 rest 월드 회전에 곱한다 -- FromToRotation 한 번으로 충분하던 팔의
// 패턴을 그대로 유지하면서 비틀림까지 함께 처리되는 셈이라, roll을 따로 풀 필요가 없다.
//   basisDelta = LookRotation(capturedDir, palmNormal) * Inverse(LookRotation(restDir, restPalmNormal))
//   targetWorldRot = basisDelta * restWorldRotation
//
// 손가락 본: 방향 벡터 하나로는 비틀림이 안 정해져서 축이 애매해지는 문제가 있어, 검증된
// 오픈소스 라이브러리 Kalidokit(github.com/yeemachine/kalidokit)의 방식을 따른다: 굽힘 축은
// rest 시점에 한 번만 정해서 고정하고(부모 로컬 프레임 기준), 매 프레임은 굽힘 "각도"라는
// 숫자 하나만 (이전점,시작점,끝점) 세 점으로 계산해 그 고정축으로 돌린다. 축을 매 프레임 다시
// 추정하지 않으므로 부호/애매함 문제가 원천적으로 없다.
//   targetLocalRot = AngleAxis(capturedBendAngle - restBendAngle, 고정된 로컬 굽힘축) * restLocalRotation
[RequireComponent(typeof(Animator))]
public class LandmarkRetargeter : MonoBehaviour
{
    // --- 54점 인덱스 (MotionClip.cs와 동일한 순서) ---
    // 몸통+손 전부 좌우 스왑해서 읽는다 (L_SHOULDER=3은 파이썬 r_shoulder 인덱스 등). 몸통과
    // 손은 항상 같은 규칙으로 스왑해야 한다 -- 한쪽만 스왑하면 손목(Hand) 본의 capturedDir이
    // 몸통 손목점과 반대쪽 손 데이터를 잇는 꼴이 돼서 방향 계산이 깨진다.
    private const int NOSE = 0, NECK = 1, L_SHOULDER = 3, R_SHOULDER = 2;
    private const int L_ELBOW = 5, R_ELBOW = 4, L_WRIST = 7, R_WRIST = 6;
    private const int L_HAND = 33, R_HAND = 12; // 각 손 21점 블록의 시작 인덱스 (몸통과 동일하게 좌우 반전)

    // 손 로컬 인덱스(0=wrist 기준) 손가락 체인 -- recognize/hand2 features.py FINGER_CHAINS와 동일
    private static readonly int[] ThumbChain = { 0, 1, 2, 3, 4 };
    private static readonly int[] IndexChain = { 0, 5, 6, 7, 8 };
    private static readonly int[] MiddleChain = { 0, 9, 10, 11, 12 };
    private static readonly int[] RingChain = { 0, 13, 14, 15, 16 };
    private static readonly int[] LittleChain = { 0, 17, 18, 19, 20 };

    private struct BoneSpec
    {
        public HumanBodyBones bone;
        public int fromPoint;
        public int toPoint;
        public int prevPoint; // 손가락 굽힘각 계산용 (fromPoint 이전 점). 손가락이 아니면 -1.
        public BoneSpec(HumanBodyBones bone, int fromPoint, int toPoint, int prevPoint = -1)
        {
            this.bone = bone; this.fromPoint = fromPoint; this.toPoint = toPoint; this.prevPoint = prevPoint;
        }
    }

    [Header("떨림 억제 (Slerp 계수 -- 1이면 목표 회전으로 바로 스냅, 낮을수록 부드럽지만 지연됨)")]
    [Tooltip("팔/어깨/손 본에 적용")]
    [Range(0.05f, 1f)] public float armSmoothing = 0.6f;
    [Tooltip("손가락 본에 적용 -- MediaPipe 손 인식 잡음이 커서 팔보다 훨씬 강하게 스무딩한다")]
    [Range(0.05f, 1f)] public float fingerSmoothing = 0.25f;
    [Tooltip("손가락 굽힘 '각도' 자체에 적용하는 저역통과 필터 계수(1이면 필터 없음, 낮을수록 노이즈를 강하게 걸러냄). " +
        "fingerSmoothing은 최종 회전을 부드럽게 하지만 목표 자체가 매 프레임 심하게 흔들리면(엄지에서 실측 확인) " +
        "계속 움직이는 목표를 쫓아가느라 순 이동량이 상쇄될 수 있어, 각도 신호 자체를 먼저 걸러낸다.")]
    [Range(0.05f, 1f)] public float fingerAngleNoiseFilter = 0.3f;

    [Header("진단 로그")]
    [Tooltip("아바타 Humanoid 본 매핑/rest pose 관련 경고를 Start 시점에 콘솔에 출력한다.")]
    public bool logRestPoseDiagnostics = true;

    private Animator _animator;
    private readonly List<BoneSpec> _specs = new List<BoneSpec>();
    private readonly Dictionary<HumanBodyBones, Vector3> _restDir = new Dictionary<HumanBodyBones, Vector3>();
    private readonly Dictionary<HumanBodyBones, Quaternion> _restWorldRot = new Dictionary<HumanBodyBones, Quaternion>();
    private readonly Dictionary<HumanBodyBones, Quaternion> _restLocalRot = new Dictionary<HumanBodyBones, Quaternion>();
    private readonly Dictionary<HumanBodyBones, Vector3> _localBendAxis = new Dictionary<HumanBodyBones, Vector3>();
    private readonly Dictionary<HumanBodyBones, float> _restBendAngle = new Dictionary<HumanBodyBones, float>();
    // 캡처된 굽힘 각도 자체에 낀 프레임간 노이즈를 걸러내는 저역통과 필터 상태(이전 프레임의
    // "필터링된" 각도). fingerSmoothing은 최종 회전값(Slerp의 목표)을 부드럽게 하지만, 그
    // 목표 자체가 매 프레임 노이즈로 크게 요동치면(실측 확인: 엄지 캡처 각도가 5도->49도->
    // 9도->45도 식으로 심하게 널뜀, 2026-08-14) 계속 움직이는 목표를 쫓아가느라 순 이동량이
    // 상쇄되어 "본은 흔들리는데 화면상 안 굽는 것처럼" 보인다. 목표를 만들기 전에 각도 자체를
    // 먼저 부드럽게 만들어서 이 문제를 원천적으로 줄인다.
    private readonly Dictionary<HumanBodyBones, float> _smoothedBendAngle = new Dictionary<HumanBodyBones, float>();
    private Vector3 _restKnuckleAxisLeft, _restKnuckleAxisRight;
    // 손바닥 법선(팜 방향). 검지-새끼 가로축과는 다른 벡터다 -- "손바닥이 향하는 방향"이 아니라
    // 손의 가로 방향이라 손목 회전에 그대로 쓰면 팜이 엉뚱한 쪽을 향한다.
    // recognize/hand2/src/preprocess/features.py::_palm_normal와 동일한 공식
    // (wrist->indexMCP x wrist->pinkyMCP)으로 실제 법선을 계산한다. 엄지는 나머지 4개
    // 손가락과 굽힘 평면이 달라(마주보는 구조) 이 법선을 기준으로 별도 축을 만든다.
    private Vector3 _restPalmNormalLeft, _restPalmNormalRight;
    private Vector3 _restThumbAxisLeft, _restThumbAxisRight;
    // 손목(Hand) 본의 rest "기저"(LookRotation(restDir, restPalmNormal)) -- 매 프레임 이걸
    // 캡처된 기저와 비교해서 델타를 구한다(파일 상단 주석 참고).
    private Quaternion _restHandBasisLeft, _restHandBasisRight;
    private bool _ready;

    private void Awake()
    {
        _animator = GetComponent<Animator>();
        BuildSpecs();
    }

    private void Start()
    {
        CacheRestPose();
    }

    private void BuildSpecs()
    {
        _specs.Clear();
        AddArmAndHand(isLeft: true);
        AddArmAndHand(isLeft: false);
    }

    private void AddArmAndHand(bool isLeft)
    {
        int shoulder = isLeft ? L_SHOULDER : R_SHOULDER;
        int elbow = isLeft ? L_ELBOW : R_ELBOW;
        int wrist = isLeft ? L_WRIST : R_WRIST;
        int handBase = isLeft ? L_HAND : R_HAND;

        _specs.Add(new BoneSpec(isLeft ? HumanBodyBones.LeftUpperArm : HumanBodyBones.RightUpperArm, shoulder, elbow));
        _specs.Add(new BoneSpec(isLeft ? HumanBodyBones.LeftLowerArm : HumanBodyBones.RightLowerArm, elbow, wrist));
        // 손 방향은 손목 -> 중지 MCP(로컬 인덱스 9)로 근사한다.
        _specs.Add(new BoneSpec(isLeft ? HumanBodyBones.LeftHand : HumanBodyBones.RightHand, wrist, handBase + 9));

        AddFinger(handBase, ThumbChain, isLeft, HumanBodyBones.LeftThumbProximal, HumanBodyBones.RightThumbProximal,
            HumanBodyBones.LeftThumbIntermediate, HumanBodyBones.RightThumbIntermediate,
            HumanBodyBones.LeftThumbDistal, HumanBodyBones.RightThumbDistal);
        AddFinger(handBase, IndexChain, isLeft, HumanBodyBones.LeftIndexProximal, HumanBodyBones.RightIndexProximal,
            HumanBodyBones.LeftIndexIntermediate, HumanBodyBones.RightIndexIntermediate,
            HumanBodyBones.LeftIndexDistal, HumanBodyBones.RightIndexDistal);
        AddFinger(handBase, MiddleChain, isLeft, HumanBodyBones.LeftMiddleProximal, HumanBodyBones.RightMiddleProximal,
            HumanBodyBones.LeftMiddleIntermediate, HumanBodyBones.RightMiddleIntermediate,
            HumanBodyBones.LeftMiddleDistal, HumanBodyBones.RightMiddleDistal);
        AddFinger(handBase, RingChain, isLeft, HumanBodyBones.LeftRingProximal, HumanBodyBones.RightRingProximal,
            HumanBodyBones.LeftRingIntermediate, HumanBodyBones.RightRingIntermediate,
            HumanBodyBones.LeftRingDistal, HumanBodyBones.RightRingDistal);
        // Unity의 HumanBodyBones는 새끼손가락을 "Little"로 표기한다 (MediaPipe의 pinky).
        AddFinger(handBase, LittleChain, isLeft, HumanBodyBones.LeftLittleProximal, HumanBodyBones.RightLittleProximal,
            HumanBodyBones.LeftLittleIntermediate, HumanBodyBones.RightLittleIntermediate,
            HumanBodyBones.LeftLittleDistal, HumanBodyBones.RightLittleDistal);
    }

    private void AddFinger(int handBase, int[] chain, bool isLeft,
        HumanBodyBones proxL, HumanBodyBones proxR, HumanBodyBones interL, HumanBodyBones interR, HumanBodyBones distL, HumanBodyBones distR)
    {
        // chain = [wrist(0), j1, j2, j3, tip] (로컬 인덱스). 각 본의 굽힘각은 (이전점,시작점,끝점) 세 점으로 잰다
        // (Kalidokit 방식: https://github.com/yeemachine/kalidokit).
        _specs.Add(new BoneSpec(isLeft ? proxL : proxR, handBase + chain[1], handBase + chain[2], handBase + chain[0]));
        _specs.Add(new BoneSpec(isLeft ? interL : interR, handBase + chain[2], handBase + chain[3], handBase + chain[1]));
        _specs.Add(new BoneSpec(isLeft ? distL : distR, handBase + chain[3], handBase + chain[4], handBase + chain[2]));
    }

    // 본 -> "다음 관절"(방향 측정용) 매핑. Transform.GetChild(0)에 의존하면 VRM 리그에 흔한
    // 트위스트/보조 본을 잘못 집을 수 있어, Humanoid 매핑을 통해 명시적으로 다음 관절을
    // 지정한다. 손가락 말단(Distal)만 다음 Humanoid 본이 없어 GetChild(0)로 대체한다
    // (대부분 진짜 리프 본이라 안전).
    private static readonly Dictionary<HumanBodyBones, HumanBodyBones> NextBone = new Dictionary<HumanBodyBones, HumanBodyBones>
    {
        { HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm },
        { HumanBodyBones.LeftLowerArm, HumanBodyBones.LeftHand },
        { HumanBodyBones.LeftHand, HumanBodyBones.LeftMiddleProximal },
        { HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm },
        { HumanBodyBones.RightLowerArm, HumanBodyBones.RightHand },
        { HumanBodyBones.RightHand, HumanBodyBones.RightMiddleProximal },

        { HumanBodyBones.LeftThumbProximal, HumanBodyBones.LeftThumbIntermediate },
        { HumanBodyBones.LeftThumbIntermediate, HumanBodyBones.LeftThumbDistal },
        { HumanBodyBones.LeftIndexProximal, HumanBodyBones.LeftIndexIntermediate },
        { HumanBodyBones.LeftIndexIntermediate, HumanBodyBones.LeftIndexDistal },
        { HumanBodyBones.LeftMiddleProximal, HumanBodyBones.LeftMiddleIntermediate },
        { HumanBodyBones.LeftMiddleIntermediate, HumanBodyBones.LeftMiddleDistal },
        { HumanBodyBones.LeftRingProximal, HumanBodyBones.LeftRingIntermediate },
        { HumanBodyBones.LeftRingIntermediate, HumanBodyBones.LeftRingDistal },
        { HumanBodyBones.LeftLittleProximal, HumanBodyBones.LeftLittleIntermediate },
        { HumanBodyBones.LeftLittleIntermediate, HumanBodyBones.LeftLittleDistal },

        { HumanBodyBones.RightThumbProximal, HumanBodyBones.RightThumbIntermediate },
        { HumanBodyBones.RightThumbIntermediate, HumanBodyBones.RightThumbDistal },
        { HumanBodyBones.RightIndexProximal, HumanBodyBones.RightIndexIntermediate },
        { HumanBodyBones.RightIndexIntermediate, HumanBodyBones.RightIndexDistal },
        { HumanBodyBones.RightMiddleProximal, HumanBodyBones.RightMiddleIntermediate },
        { HumanBodyBones.RightMiddleIntermediate, HumanBodyBones.RightMiddleDistal },
        { HumanBodyBones.RightRingProximal, HumanBodyBones.RightRingIntermediate },
        { HumanBodyBones.RightRingIntermediate, HumanBodyBones.RightRingDistal },
        { HumanBodyBones.RightLittleProximal, HumanBodyBones.RightLittleIntermediate },
        { HumanBodyBones.RightLittleIntermediate, HumanBodyBones.RightLittleDistal },
    };

    private void CacheRestPose()
    {
        _restDir.Clear();
        _restWorldRot.Clear();
        _restLocalRot.Clear();
        _localBendAxis.Clear();
        _restBendAngle.Clear();
        _smoothedBendAngle.Clear();

        // 손가락 기준 회전을 만들 때 쓸 "rest 상태의 손 가로축"을 먼저 캐시한다 (아래에서 손가락별 로컬
        // 굽힘축을 만들 때 필요).
        _restKnuckleAxisLeft = ComputeRestKnuckleAxis(HumanBodyBones.LeftIndexProximal, HumanBodyBones.LeftLittleProximal);
        _restKnuckleAxisRight = ComputeRestKnuckleAxis(HumanBodyBones.RightIndexProximal, HumanBodyBones.RightLittleProximal);
        _restPalmNormalLeft = ComputeRestPalmNormal(HumanBodyBones.LeftHand, HumanBodyBones.LeftIndexProximal, HumanBodyBones.LeftLittleProximal);
        _restPalmNormalRight = ComputeRestPalmNormal(HumanBodyBones.RightHand, HumanBodyBones.RightIndexProximal, HumanBodyBones.RightLittleProximal);
        _restThumbAxisLeft = ComputeRestThumbAxis(_restPalmNormalLeft, HumanBodyBones.LeftThumbProximal, HumanBodyBones.LeftThumbIntermediate);
        _restThumbAxisRight = ComputeRestThumbAxis(_restPalmNormalRight, HumanBodyBones.RightThumbProximal, HumanBodyBones.RightThumbIntermediate);

        // rest pose 캐시는 실제 위치 데이터가 아니라 "본 트랜스폼 자체의 현재(=아직 안 건드린) 상태"만 필요하므로
        // 랜드마크 값과 무관하다. "이 본 자신 -> 다음 관절"의 world position 차이를 rest 방향으로 쓴다.
        var missingBones = new List<HumanBodyBones>();
        foreach (BoneSpec spec in _specs)
        {
            Transform bone = _animator.GetBoneTransform(spec.bone);
            if (bone == null) { missingBones.Add(spec.bone); continue; }

            _restWorldRot[spec.bone] = bone.rotation;
            _restLocalRot[spec.bone] = bone.localRotation;

            Transform child = NextBone.TryGetValue(spec.bone, out HumanBodyBones nextBone)
                ? _animator.GetBoneTransform(nextBone)
                : FirstChildOrSelf(bone);

            if (child != null)
            {
                _restDir[spec.bone] = (child.position - bone.position).normalized;
            }

            if (IsFingerBone(spec.bone) && child != null && bone.parent != null)
            {
                // 손가락 굽힘축(부모 로컬 프레임 기준 고정값): rest 상태의 손 가로축을 부모의 world
                // 회전으로 "되돌려서" 부모-로컬 공간으로 옮긴다. 매 프레임 다시 계산하지 않는다 --
                // Kalidokit도 손가락 굽힘축은 고정하고 굽힘 "각도"만 매 프레임 계산한다.
                bool isLeftBone = spec.bone.ToString().Contains("Left");
                bool isThumbBone = spec.bone.ToString().Contains("Thumb");
                Vector3 restAxis = isThumbBone
                    ? (isLeftBone ? _restThumbAxisLeft : _restThumbAxisRight)
                    : (isLeftBone ? _restKnuckleAxisLeft : _restKnuckleAxisRight);

                if (isThumbBone && restAxis.sqrMagnitude > 1e-8f)
                {
                    // 엄지 3관절(Proximal/Intermediate/Distal)이 전부 같은 월드 축(restAxis)을
                    // 공유하는데, 각자 다른 부모 회전으로 로컬 변환하다 보니 특정 관절에서는
                    // 그 축이 "본 자기 길이 방향"과 거의 평행해지는 경우가 있다(실측 확인:
                    // Intermediate/Distal의 localAxis가 거의 정확히 (0,-1,0)로 나옴, 2026-08-14).
                    // 그 방향으로 AngleAxis 회전을 주면 굽힘이 아니라 뼈 축을 중심으로 한
                    // "비틂"이 되어 버려서 델타 각도는 정상인데 화면에는 거의 안 보인다. 축을
                    // 항상 본 방향과 수직이 되도록(Gram-Schmidt) 보정해서 이 문제를 원천적으로
                    // 막는다 -- 항상 옆으로 굽는 회전만 나오게.
                    Vector3 boneWorldDir = _restDir[spec.bone];
                    Vector3 ortho = restAxis - Vector3.Dot(restAxis, boneWorldDir) * boneWorldDir;
                    if (ortho.sqrMagnitude > 1e-8f) restAxis = ortho.normalized;
                }

                if (restAxis.sqrMagnitude > 1e-8f)
                {
                    _localBendAxis[spec.bone] = (Quaternion.Inverse(bone.parent.rotation) * restAxis).normalized;
                }

                // rest 상태에서 이 관절이 이미 얼마나 굽어 있는지(보통 0에 가깝지만 리그마다 다를 수 있어 측정해둔다).
                _restBendAngle[spec.bone] = Vector3.Angle(bone.position - bone.parent.position, child.position - bone.position);
            }
        }

        // 손목(Hand) 본의 rest 기저 -- ComputeBoneTargetLocalRotation에서 매 프레임 이걸 캡처된
        // 기저와 비교해 델타를 구한다. palmNormal이 없으면(0벡터) 방향만으로 만든 기저를 쓴다
        // (up이 임의값이어도 최소한 "가리키는 방향"은 맞게 나온다 -- 팜 방향/비틀림 정보만 없어짐).
        _restHandBasisLeft = ComputeLookBasis(_restDir.TryGetValue(HumanBodyBones.LeftHand, out Vector3 ld) ? ld : Vector3.forward, _restPalmNormalLeft);
        _restHandBasisRight = ComputeLookBasis(_restDir.TryGetValue(HumanBodyBones.RightHand, out Vector3 rd) ? rd : Vector3.forward, _restPalmNormalRight);

        _ready = _restWorldRot.Count > 0;
        if (!_ready)
        {
            Debug.LogWarning("LandmarkRetargeter: Humanoid 본을 하나도 찾지 못했다. Animator의 Avatar가 Humanoid인지 확인할 것.");
        }

        if (logRestPoseDiagnostics) LogRestPoseDiagnostics(missingBones);
    }

    // 아바타 Humanoid 매핑이 실제로 맞는지 콘솔에서 바로 확인하기 위한 진단 로그.
    private void LogRestPoseDiagnostics(List<HumanBodyBones> missingBones)
    {
        Debug.Log($"LandmarkRetargeter 진단: 매핑된 본 {_restWorldRot.Count}/{_specs.Count}개.");

        if (missingBones.Count > 0)
        {
            Debug.LogWarning($"LandmarkRetargeter: 아바타 Humanoid 매핑에 없는 본 {missingBones.Count}개 -- "
                + string.Join(", ", missingBones) + " (Avatar Configure에서 이 본들을 매핑했는지 확인할 것.)");
        }

        if (_restPalmNormalLeft.sqrMagnitude < 1e-8f || _restPalmNormalRight.sqrMagnitude < 1e-8f)
        {
            Debug.LogWarning("LandmarkRetargeter: restPalmNormal이 0벡터임 -- LeftHand/RightHand 또는 "
                + "Index/LittleProximal 본이 매핑 안 됐거나 같은 위치에 겹쳐있음. 손목 비틀림 정보 없이 "
                + "방향만 맞추는 상태로 동작한다.");
        }

        if (_restKnuckleAxisLeft.sqrMagnitude < 1e-8f || _restKnuckleAxisRight.sqrMagnitude < 1e-8f)
        {
            Debug.LogWarning("LandmarkRetargeter: restKnuckleAxis가 0벡터임 -- 손가락 굽힘축도 같은 이유로 fallback 상태.");
        }

        // 엄지 축은 cross(palmNormal, thumbDir)라서, 이 아바타의 rest pose에서 엄지가 손바닥
        // 법선과 거의 평행한 방향을 향하고 있으면 외적이 0에 가까워져 축이 깨진다.
        if (_restThumbAxisLeft.sqrMagnitude < 1e-8f || _restThumbAxisRight.sqrMagnitude < 1e-8f)
        {
            Debug.LogWarning($"LandmarkRetargeter: restThumbAxis가 0벡터임(Left={_restThumbAxisLeft.sqrMagnitude:F6}, "
                + $"Right={_restThumbAxisRight.sqrMagnitude:F6}) -- 이 아바타의 rest pose에서 엄지 방향이 "
                + "손바닥 법선과 거의 평행해서 굽힘축 계산(cross product)이 깨졌을 가능성이 높다.");
        }
    }

    private Vector3 ComputeRestKnuckleAxis(HumanBodyBones indexProximal, HumanBodyBones littleProximal)
    {
        Transform idx = _animator.GetBoneTransform(indexProximal);
        Transform little = _animator.GetBoneTransform(littleProximal);
        if (idx == null || little == null) return Vector3.zero;
        return (little.position - idx.position).normalized;
    }

    // 손바닥 법선(rest) -- wrist->indexMCP x wrist->pinkyMCP. recognize/hand2/src/preprocess/
    // features.py::_palm_normal와 동일 공식(본 위치 기준으로 근사).
    private Vector3 ComputeRestPalmNormal(HumanBodyBones handBone, HumanBodyBones indexProximal, HumanBodyBones littleProximal)
    {
        Transform wrist = _animator.GetBoneTransform(handBone);
        Transform idx = _animator.GetBoneTransform(indexProximal);
        Transform little = _animator.GetBoneTransform(littleProximal);
        if (wrist == null || idx == null || little == null) return Vector3.zero;
        Vector3 normal = Vector3.Cross(idx.position - wrist.position, little.position - wrist.position);
        return normal.sqrMagnitude < 1e-8f ? Vector3.zero : normal.normalized;
    }

    // 엄지 전용 굽힘축(rest, world space) -- 팜 법선과 엄지 뻗은 방향에 모두 수직인 축.
    // 나머지 4개 손가락의 굽힘축(가로축)과 달리 엄지는 마주보는 구조라 이 축이 따로 필요하다.
    private Vector3 ComputeRestThumbAxis(Vector3 restPalmNormal, HumanBodyBones thumbProximal, HumanBodyBones thumbIntermediate)
    {
        Transform prox = _animator.GetBoneTransform(thumbProximal);
        Transform inter = _animator.GetBoneTransform(thumbIntermediate);
        if (prox == null || inter == null || restPalmNormal.sqrMagnitude < 1e-8f) return Vector3.zero;
        Vector3 thumbDir = (inter.position - prox.position).normalized;
        Vector3 axis = Vector3.Cross(restPalmNormal, thumbDir);
        return axis.sqrMagnitude < 1e-8f ? Vector3.zero : axis.normalized;
    }

    private static Transform FirstChildOrSelf(Transform t) => t.childCount > 0 ? t.GetChild(0) : t;

    public void ApplyFrame(float[] points)
    {
        if (!_ready) CacheRestPose(); // SentencePlayer가 이 컴포넌트보다 먼저 Start될 수 있어 방어적으로 초기화
        if (!_ready || points == null || points.Length < 54 * 3) return;

        Vector3 leftPalmNormal = ComputePalmNormal(points, L_HAND);
        Vector3 rightPalmNormal = ComputePalmNormal(points, R_HAND);

        foreach (BoneSpec spec in _specs)
        {
            bool isFinger = IsFingerBone(spec.bone);
            Transform bone = _animator.GetBoneTransform(spec.bone);
            if (bone == null) continue;

            Quaternion? computed = ComputeBoneTargetLocalRotation(spec, points, leftPalmNormal, rightPalmNormal);
            if (computed == null) continue;
            Quaternion targetLocalRot = computed.Value;

            // 쿼터니언은 q와 -q가 같은 회전을 나타내는데, targetLocalRot을 매 프레임 새로 계산하다
            // 보니 부호가 우연히 뒤집혀 나올 때가 있다. 그 상태로 Slerp하면 "가까운 길"이 아니라
            // 거의 360도를 도는 "먼 길"로 보간돼서, 한 프레임만 손이 홱 한바퀴 꼬였다가 바로
            // 정상으로 돌아오는 것처럼 보인다. Dot < 0이면 부호를 맞춰서 항상 최단 경로로
            // 보간되게 한다.
            if (Quaternion.Dot(bone.localRotation, targetLocalRot) < 0f)
            {
                targetLocalRot = Negate(targetLocalRot);
            }

            float t = isFinger ? fingerSmoothing : armSmoothing;
            bone.localRotation = Quaternion.Slerp(bone.localRotation, targetLocalRot, t);
        }
    }

    // 특정 본 하나의 목표 로컬 회전을 순수 계산만 한다 (본에 적용/스무딩 없음).
    // ApplyFrame(프레임별 재생)과 아래 ComputeAllTargetRotations(전환 블렌딩용, SentencePlayer가
    // 호출) 둘 다 이 함수를 공유한다 -- 로직이 두 곳에서 갈라지면 또 버그난다.
    private Quaternion? ComputeBoneTargetLocalRotation(BoneSpec spec, float[] points, Vector3 leftPalmNormal, Vector3 rightPalmNormal)
    {
        Transform bone = _animator.GetBoneTransform(spec.bone);
        if (bone == null || !_restWorldRot.TryGetValue(spec.bone, out Quaternion restWorldRot)) return null;
        if (!_restDir.TryGetValue(spec.bone, out Vector3 restDir)) return null;

        Vector3 from = ReadPoint(points, spec.fromPoint);
        Vector3 to = ReadPoint(points, spec.toPoint);
        if (HasNaN(from) || HasNaN(to)) return null;

        Vector3 capturedDir = (to - from).normalized;
        if (capturedDir.sqrMagnitude < 1e-8f) return null;

        // 캡처 좌표는 "아바타 루트가 회전하지 않았을 때"의 월드 좌표계를 가정한다(restDir 등도
        // 그 가정 위에서 비교됨). 사용자가 카메라를 보도록 아바타 루트를 직접 돌리면(Y 180도 등)
        // 이 가정이 깨져서, restDir(이미 돌아간 아바타에서 측정됨)와 capturedDir(원본 좌표계
        // 그대로)의 좌표계가 서로 어긋나 동작 방향이 반대로 보인다(실측 확인, 2026-08-14).
        // 캡처 방향을 아바타 루트의 현재 회전만큼 같이 돌려주면, 아바타가 몇 도로 돌아가 있든
        // 캡처 데이터가 의도한 "상대적인" 동작 방향이 그대로 보존된다.
        capturedDir = transform.rotation * capturedDir;

        Transform parent = bone.parent;
        Quaternion parentWorldRot = parent != null ? parent.rotation : Quaternion.identity;
        bool isFinger = IsFingerBone(spec.bone);

        if (isFinger && spec.prevPoint >= 0
            && _localBendAxis.TryGetValue(spec.bone, out Vector3 localAxis)
            && _restLocalRot.TryGetValue(spec.bone, out Quaternion restLocalRot)
            && _restBendAngle.TryGetValue(spec.bone, out float restBendAngle))
        {
            Vector3 prevPos = ReadPoint(points, spec.prevPoint);
            float rawBendAngle = HasNaN(prevPos) ? restBendAngle : Vector3.Angle(from - prevPos, to - from);

            // 각도 신호 자체를 저역통과 필터로 부드럽게 만든다 (fingerSmoothing이 회전을
            // 부드럽게 하는 것과 별개로, "목표"가 되는 각도 신호 자체의 노이즈를 줄인다).
            float capturedBendAngle = _smoothedBendAngle.TryGetValue(spec.bone, out float prevSmoothed)
                ? Mathf.Lerp(prevSmoothed, rawBendAngle, fingerAngleNoiseFilter)
                : rawBendAngle;
            _smoothedBendAngle[spec.bone] = capturedBendAngle;

            float delta = capturedBendAngle - restBendAngle;
            bool isLeftBone = spec.bone.ToString().Contains("Left");
            bool isThumbBone = spec.bone.ToString().Contains("Thumb");
            bool flip = isLeftBone;
            if (isThumbBone && !isLeftBone) flip = !flip;
            if (flip) delta = -delta;

            return Quaternion.AngleAxis(delta, localAxis) * restLocalRot;
        }

        if (spec.bone == HumanBodyBones.LeftHand || spec.bone == HumanBodyBones.RightHand)
        {
            bool isLeft = spec.bone == HumanBodyBones.LeftHand;
            Vector3 palmNormal = isLeft ? leftPalmNormal : rightPalmNormal;
            // capturedDir과 같은 이유로 팜 법선도 아바타 루트 회전만큼 같이 돌려줘야 한다 --
            // 안 그러면 손 방향은 맞는데 손바닥이 향하는 쪽(비틀림)만 어긋난다.
            if (palmNormal.sqrMagnitude > 1e-8f) palmNormal = transform.rotation * palmNormal;
            Quaternion restBasis = isLeft ? _restHandBasisLeft : _restHandBasisRight;

            // 팔(어깨/팔꿈치)과 똑같은 "월드 델타를 rest 회전에 곱한다" 패턴을, 방향 하나가
            // 아니라 (가리키는 방향, 손바닥 법선) 두 벡터로 만든 기저 전체로 확장한 것.
            // basisDelta는 restBasis를 capturedBasis로 보내는 월드 회전이므로,
            // FromToRotation(restDir, capturedDir) * restWorldRot과 정확히 같은 형태다 --
            // 다만 팜 법선까지 같이 맞춰지므로 비틀림(roll)이 자동으로 포함된다.
            Quaternion capturedBasis = ComputeLookBasis(capturedDir, palmNormal);
            Quaternion basisDelta = capturedBasis * Quaternion.Inverse(restBasis);
            Quaternion targetWorldRot = basisDelta * restWorldRot;

            return Quaternion.Inverse(parentWorldRot) * targetWorldRot;
        }

        Quaternion worldDelta = Quaternion.FromToRotation(restDir, capturedDir);
        Quaternion generalTargetWorldRot = worldDelta * restWorldRot;
        return Quaternion.Inverse(parentWorldRot) * generalTargetWorldRot;
    }

    // forward 방향 + up 힌트로 완전한 회전(기저)을 만든다. up이 없거나(0벡터) forward와 거의
    // 평행하면 Unity의 LookRotation이 알아서 임의의 유효한 직교 기저로 fallback한다 -- 방향은
    // 항상 정확하고, 비틀림 정보만 의미가 없어지는 정도라 안전하다.
    private static Quaternion ComputeLookBasis(Vector3 forward, Vector3 up)
    {
        if (forward.sqrMagnitude < 1e-8f) return Quaternion.identity;
        if (up.sqrMagnitude < 1e-8f) up = Vector3.up;
        return Quaternion.LookRotation(forward, up);
    }

    // 전환 블렌딩(SentencePlayer.PlayTransition)용: 어떤 프레임 좌표든 그 순간의 "목표 회전"
    // 전체를 계산해서 돌려준다. 좌표(점) 단위로 선형보간한 뒤 회전을 다시 계산하면, 점은
    // 부드러워도 회전은 안 부드러운 경우가 있다 -- 그래서 각 끝 프레임의 회전을 먼저 구해서
    // 회전 자체를 Slerp로 보간하도록 한다.
    public Dictionary<HumanBodyBones, Quaternion> ComputeAllTargetRotations(float[] points)
    {
        var result = new Dictionary<HumanBodyBones, Quaternion>();
        if (!_ready || points == null || points.Length < 54 * 3) return result;

        Vector3 leftPalmNormal = ComputePalmNormal(points, L_HAND);
        Vector3 rightPalmNormal = ComputePalmNormal(points, R_HAND);

        foreach (BoneSpec spec in _specs)
        {
            if (result.ContainsKey(spec.bone)) continue; // 같은 본이 여러 BoneSpec에 안 걸리지만 방어적으로
            Quaternion? computed = ComputeBoneTargetLocalRotation(spec, points, leftPalmNormal, rightPalmNormal);
            if (computed != null) result[spec.bone] = computed.Value;
        }
        return result;
    }

    // ComputeAllTargetRotations로 구한 두 회전 집합을 Slerp로 이미 보간해서 넘겨주면 그대로
    // 본에 적용한다 (부호 연속성만 보장, 추가 스무딩 없음 -- SentencePlayer가 이미 여러 프레임에
    // 걸쳐 t를 나눠서 호출하는 방식으로 스무딩을 대신한다).
    public void ApplySpecificRotations(Dictionary<HumanBodyBones, Quaternion> rotations)
    {
        if (!_ready) return;
        foreach (var kv in rotations)
        {
            Transform bone = _animator.GetBoneTransform(kv.Key);
            if (bone == null) continue;
            Quaternion target = kv.Value;
            if (Quaternion.Dot(bone.localRotation, target) < 0f) target = Negate(target);
            bone.localRotation = target;
        }
    }

    private static Quaternion Negate(Quaternion q) => new Quaternion(-q.x, -q.y, -q.z, -q.w);

    // 그 프레임의 손바닥 법선 -- wrist->indexMCP x wrist->pinkyMCP. 손목 비틀림(손바닥이 향하는
    // 방향) 계산에 쓴다. recognize/hand2/src/preprocess/features.py::_palm_normal와 동일 공식.
    private Vector3 ComputePalmNormal(float[] points, int handBase)
    {
        Vector3 wrist = ReadPoint(points, handBase);
        Vector3 indexMcp = ReadPoint(points, handBase + 5);
        Vector3 pinkyMcp = ReadPoint(points, handBase + 17);
        if (HasNaN(wrist) || HasNaN(indexMcp) || HasNaN(pinkyMcp)) return Vector3.zero;

        Vector3 normal = Vector3.Cross(indexMcp - wrist, pinkyMcp - wrist);
        return normal.sqrMagnitude < 1e-8f ? Vector3.zero : normal.normalized;
    }

    private static bool IsFingerBone(HumanBodyBones bone)
    {
        string name = bone.ToString();
        return name.Contains("Thumb") || name.Contains("Index") || name.Contains("Middle")
            || name.Contains("Ring") || name.Contains("Little");
    }

    // 손목은 아바타(.vrm) 자체의 임포트된 rest pose가 이미 꺾여있는 경우가 있어서 대기 중엔
    // identity로 리셋한다. 손가락은 원래(아바타 임포트 그대로) 상태로 둔다 -- 리그에 따라
    // identity가 "곧은 손가락"이 아닐 수 있어서, 손가락까지 리셋하면 오히려 더 나빠질 수 있다.
    private static readonly HumanBodyBones[] IdleStraightenBones =
    {
        HumanBodyBones.LeftHand, HumanBodyBones.RightHand,
    };

    // 위팔/아래팔은 identity로 안 돌린다 -- 이 아바타의 rest pose(T포즈) 자체가 팔을 옆으로
    // 수평으로 뻗은 상태라서, identity로 리셋하면 T포즈 그대로 멈춰버린다(2026-08-15 스크린샷
    // 확인, 사용자 리포트: "이거 팔 내려줘 자연스럽게"). 대신 ComputeBoneTargetLocalRotation의
    // 일반 팔 분기와 똑같은 "월드 델타를 rest 회전에 곱한다" 패턴을 재사용해서, rest 방향
    // (restDir, 옆으로 뻗은 방향) -> 월드 아래 방향(Vector3.down)으로 향하게 하는 회전을
    // 계산한다. 위팔을 먼저 적용해야 아래팔의 parent.rotation이 갱신된 값으로 읽혀서, 아래팔도
    // 이어서 똑바로 아래를 향해 팔 전체가 몸통 옆에 자연스럽게 늘어진 모양이 된다.
    private static readonly HumanBodyBones[] IdleDownBones =
    {
        HumanBodyBones.LeftUpperArm, HumanBodyBones.RightUpperArm,
        HumanBodyBones.LeftLowerArm, HumanBodyBones.RightLowerArm,
    };

    public void ApplyIdlePose()
    {
        if (!_ready) CacheRestPose();
        if (!_ready) return;

        foreach (HumanBodyBones b in IdleDownBones)
        {
            ApplyIdlePoseDownDirection(b);
        }

        foreach (HumanBodyBones b in IdleStraightenBones)
        {
            Transform bone = _animator.GetBoneTransform(b);
            if (bone == null) continue;
            bone.localRotation = Quaternion.identity;
        }
    }

    private void ApplyIdlePoseDownDirection(HumanBodyBones boneId)
    {
        Transform bone = _animator.GetBoneTransform(boneId);
        if (bone == null) return;
        if (!_restWorldRot.TryGetValue(boneId, out Quaternion restWorldRot)) return;
        if (!_restDir.TryGetValue(boneId, out Vector3 restDir)) return;

        Transform parent = bone.parent;
        Quaternion parentWorldRot = parent != null ? parent.rotation : Quaternion.identity;

        Quaternion worldDelta = Quaternion.FromToRotation(restDir, Vector3.down);
        Quaternion targetWorldRot = worldDelta * restWorldRot;
        bone.localRotation = Quaternion.Inverse(parentWorldRot) * targetWorldRot;
    }

    private static Vector3 ReadPoint(float[] points, int pointIdx)
    {
        int i = pointIdx * 3;
        return new Vector3(points[i], points[i + 1], points[i + 2]);
    }

    private static bool HasNaN(Vector3 v) => float.IsNaN(v.x) || float.IsNaN(v.y) || float.IsNaN(v.z);
}
