using System.Collections.Generic;
using UnityEngine;

// 54점(MotionClip.cs 주석 참고) 랜드마크 위치를 Humanoid 본 로컬 회전으로 변환해 적용한다.
//
// 핵심 아이디어: 각 본의 "rest 방향"(T포즈에서 부모->본 끝 방향)과 "rest 월드 회전"을
// Start()에서 (아직 아무것도 포즈하기 전에) 실제 로드된 아바타에서 직접 캐시해 둔다.
// Python은 .vrm을 열지 않으므로 이 정보를 모른다 -- 그래서 회전이 아니라 위치만 굽고,
// 실제 리그를 쥐고 있는 Unity 쪽에서 위치->회전 변환을 한다.
//
// 팔/어깨/손 본: 프레임마다 capturedDir(자식점-부모점) 방향 하나로 계산한다.
//   worldDelta = FromToRotation(restDir, capturedDir); targetWorldRot = worldDelta * restWorldRotation
//   localRotation = Inverse(parent.rotation) * targetWorldRot  (parent는 이미 이번 프레임에 처리됨 -- top-down 순서 필수)
//
// 손가락 본 (animateFingers 켰을 때만): 방향 벡터 하나로는 비틀림이 안 정해져서 축이 애매해지는 문제를
// 세 가지 방식으로 시도하다 실패했다(2026-08-12~13, 손바닥법선/가로축+AngleAxis/LookRotation 전부 결과가
// 깨짐). 검증된 오픈소스 라이브러리 Kalidokit(github.com/yeemachine/kalidokit)의 방식을 그대로 따른다:
// 굽힘 축은 rest 시점에 한 번만 정해서 고정하고(부모 로컬 프레임 기준), 매 프레임은 굽힘 "각도"라는
// 숫자 하나만 (이전점,시작점,끝점) 세 점으로 계산해 그 고정축으로 돌린다. 축을 매 프레임 다시 추정하지
// 않으므로 부호/애매함 문제가 원천적으로 없다.
//   targetLocalRot = AngleAxis(capturedBendAngle - restBendAngle, 고정된 로컬 굽힘축) * restLocalRotation
[RequireComponent(typeof(Animator))]
public class LandmarkRetargeter : MonoBehaviour
{
    // --- 54점 인덱스 (MotionClip.cs와 동일한 순서) ---
    // 주의: MediaPipe가 카메라 기준으로 좌우를 라벨링해서 실제 아바타 기준과 반대로 나왔다
    // (실측 확인됨, 2026-08-12) -- 그래서 L/R 인덱스를 서로 바꿔서 읽는다.
    private const int NOSE = 0, NECK = 1, L_SHOULDER = 3, R_SHOULDER = 2;
    private const int L_ELBOW = 5, R_ELBOW = 4, L_WRIST = 7, R_WRIST = 6;
    private const int L_HAND = 33, R_HAND = 12; // 각 손 21점 블록의 시작 인덱스 (좌우 반전)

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

    [Header("손가락 개별 회전 -- 세 가지 축 계산 방식을 다 시도했지만 계속 깨져서(2026-08-12) 기본값 OFF.")]
    [Tooltip("켜면 손가락 마디를 캡처 데이터로 개별 회전시킨다. 끄면 손가락은 아바타의 자연스러운 기본 손모양을 그대로 유지하고, 팔/손 위치·방향만 재생한다.")]
    public bool animateFingers = false;
    [Tooltip("왼손 손가락이 반대로(펴야 할 때 굽는 등) 움직이면 켜본다. Kalidokit(검증된 참고 구현)은 왼손/오른손 굽힘 부호를 명시적으로 반대로 적용한다 -- Unity Humanoid 정규화가 이걸 이미 처리해줄 수도 있어서 토글로 빠르게 확인한다.")]
    public bool invertLeftFingerBend = false;

    [Header("떨림 억제 (Slerp 계수 -- 1이면 목표 회전으로 바로 스냅, 낮을수록 부드럽지만 지연됨)")]
    [Tooltip("팔/어깨/손 본에 적용")]
    [Range(0.05f, 1f)] public float armSmoothing = 0.6f;
    [Tooltip("손가락 본에 적용 -- MediaPipe 손 인식 잡음이 커서 팔보다 훨씬 강하게 스무딩한다")]
    [Range(0.05f, 1f)] public float fingerSmoothing = 0.25f;

    private Animator _animator;
    private readonly List<BoneSpec> _specs = new List<BoneSpec>();
    private readonly Dictionary<HumanBodyBones, Vector3> _restDir = new Dictionary<HumanBodyBones, Vector3>();
    private readonly Dictionary<HumanBodyBones, Quaternion> _restWorldRot = new Dictionary<HumanBodyBones, Quaternion>();
    private readonly Dictionary<HumanBodyBones, Quaternion> _restLocalRot = new Dictionary<HumanBodyBones, Quaternion>();
    private readonly Dictionary<HumanBodyBones, Vector3> _localBendAxis = new Dictionary<HumanBodyBones, Vector3>();
    private readonly Dictionary<HumanBodyBones, float> _restBendAngle = new Dictionary<HumanBodyBones, float>();
    private Vector3 _restKnuckleAxisLeft, _restKnuckleAxisRight;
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
        // 손 방향은 손목 -> 중지 MCP(로컬 인덱스 9)로 근사한다 (트위스트는 다루지 않음).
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
        // (Kalidokit 방식: https://github.com/yeemachine/kalidokit -- 검증된 손가락 리타겟팅 공식 참고, 2026-08-13).
        _specs.Add(new BoneSpec(isLeft ? proxL : proxR, handBase + chain[1], handBase + chain[2], handBase + chain[0]));
        _specs.Add(new BoneSpec(isLeft ? interL : interR, handBase + chain[2], handBase + chain[3], handBase + chain[1]));
        _specs.Add(new BoneSpec(isLeft ? distL : distR, handBase + chain[3], handBase + chain[4], handBase + chain[2]));
    }

    // 본 -> "다음 관절"(방향 측정용) 매핑. Transform.GetChild(0)에 의존하면 VRM 리그에 흔한
    // 트위스트/보조 본을 잘못 집을 수 있어(실측 확인됨: 한쪽 팔이 접혀 들어가는 버그), Humanoid
    // 매핑을 통해 명시적으로 다음 관절을 지정한다. 손가락 말단(Distal)만 다음 Humanoid 본이 없어
    // GetChild(0)로 대체한다(대부분 진짜 리프 본이라 안전).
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

        // 손가락 기준 회전을 만들 때 쓸 "rest 상태의 손 가로축"을 먼저 캐시한다 (아래에서 손가락별 로컬
        // 굽힘축을 만들 때 필요).
        _restKnuckleAxisLeft = ComputeRestKnuckleAxis(HumanBodyBones.LeftIndexProximal, HumanBodyBones.LeftLittleProximal);
        _restKnuckleAxisRight = ComputeRestKnuckleAxis(HumanBodyBones.RightIndexProximal, HumanBodyBones.RightLittleProximal);

        // rest pose 캐시는 실제 위치 데이터가 아니라 "본 트랜스폼 자체의 현재(=아직 안 건드린) 상태"만 필요하므로
        // 랜드마크 값과 무관하다. "이 본 자신 -> 다음 관절"의 world position 차이를 rest 방향으로 쓴다.
        foreach (BoneSpec spec in _specs)
        {
            Transform bone = _animator.GetBoneTransform(spec.bone);
            if (bone == null) continue;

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
                // Kalidokit도 손가락 굽힘축은 고정하고 굽힘 "각도"만 매 프레임 계산한다(2026-08-13 확인).
                Vector3 restKnuckleAxis = spec.bone.ToString().Contains("Left") ? _restKnuckleAxisLeft : _restKnuckleAxisRight;
                if (restKnuckleAxis.sqrMagnitude > 1e-8f)
                {
                    _localBendAxis[spec.bone] = (Quaternion.Inverse(bone.parent.rotation) * restKnuckleAxis).normalized;
                }

                // rest 상태에서 이 관절이 이미 얼마나 굽어 있는지(보통 0에 가깝지만 리그마다 다를 수 있어 측정해둔다).
                _restBendAngle[spec.bone] = Vector3.Angle(bone.position - bone.parent.position, child.position - bone.position);
            }
        }

        _ready = _restWorldRot.Count > 0;
        if (!_ready)
        {
            Debug.LogWarning("LandmarkRetargeter: Humanoid 본을 하나도 찾지 못했다. Animator의 Avatar가 Humanoid인지 확인할 것.");
        }
    }

    private Vector3 ComputeRestKnuckleAxis(HumanBodyBones indexProximal, HumanBodyBones littleProximal)
    {
        Transform idx = _animator.GetBoneTransform(indexProximal);
        Transform little = _animator.GetBoneTransform(littleProximal);
        if (idx == null || little == null) return Vector3.zero;
        return (little.position - idx.position).normalized;
    }

    private static Transform FirstChildOrSelf(Transform t) => t.childCount > 0 ? t.GetChild(0) : t;

    public void ApplyFrame(float[] points)
    {
        if (!_ready) CacheRestPose(); // SentencePlayer가 이 컴포넌트보다 먼저 Start될 수 있어 방어적으로 초기화
        if (!_ready || points == null || points.Length < 54 * 3) return;

        // 손목(Hand) 본은 방향 벡터 하나(손목->중지MCP)만으로는 "가리키는 방향"만 맞고 그 축을
        // 중심으로 한 비틀림(=손바닥이 어느 쪽을 보는지)은 안 정해진다. 손가락을 켜서 보니 손바닥이
        // 엉뚱한 방향(몸쪽)을 향하는 게 실측으로 확인돼서(2026-08-13), 손목도 손가락처럼 손 가로축을
        // 같이 써서 완전히 고정한다. (손가락 관절과 달리 손목은 한 곳뿐이라 매 프레임 축을 다시
        // 재도 잡음이 크게 증폭되지 않는다 -- 문제였던 건 15개 손가락 관절 각각에서 반복 누적된 것.)
        Vector3 leftKnuckleAxis = ComputeKnuckleAxis(points, L_HAND);
        Vector3 rightKnuckleAxis = ComputeKnuckleAxis(points, R_HAND);

        foreach (BoneSpec spec in _specs)
        {
            bool isFinger = IsFingerBone(spec.bone);
            if (isFinger && !animateFingers) continue; // 손가락은 건드리지 않고 rest 모양 그대로 둔다

            Transform bone = _animator.GetBoneTransform(spec.bone);
            if (bone == null || !_restWorldRot.TryGetValue(spec.bone, out Quaternion restWorldRot)) continue;
            if (!_restDir.TryGetValue(spec.bone, out Vector3 restDir)) continue;

            Vector3 from = ReadPoint(points, spec.fromPoint);
            Vector3 to = ReadPoint(points, spec.toPoint);
            if (HasNaN(from) || HasNaN(to)) continue; // 결측 프레임은 이전 포즈 유지

            Vector3 capturedDir = (to - from).normalized;
            if (capturedDir.sqrMagnitude < 1e-8f) continue;

            Transform parent = bone.parent;
            Quaternion parentWorldRot = parent != null ? parent.rotation : Quaternion.identity;
            Quaternion targetLocalRot;

            if (isFinger && spec.prevPoint >= 0
                && _localBendAxis.TryGetValue(spec.bone, out Vector3 localAxis)
                && _restLocalRot.TryGetValue(spec.bone, out Quaternion restLocalRot)
                && _restBendAngle.TryGetValue(spec.bone, out float restBendAngle))
            {
                // Kalidokit 방식(검증된 라이브러리, 2026-08-13 확인): 손가락은 축을 매 프레임 다시 재지
                // 않는다. 굽힘 "각도"라는 숫자 하나만 (이전점,시작점,끝점) 세 점으로 매 프레임 재고,
                // rest 때부터 고정해 둔 로컬 축을 그대로 돌린다. 부호/축 애매함이 아예 생기지 않는다.
                Vector3 prevPos = ReadPoint(points, spec.prevPoint);
                float capturedBendAngle = HasNaN(prevPos) ? restBendAngle : Vector3.Angle(from - prevPos, to - from);
                float delta = capturedBendAngle - restBendAngle;
                if (invertLeftFingerBend && spec.bone.ToString().Contains("Left")) delta = -delta;
                targetLocalRot = Quaternion.AngleAxis(delta, localAxis) * restLocalRot;
            }
            else if (spec.bone == HumanBodyBones.LeftHand || spec.bone == HumanBodyBones.RightHand)
            {
                bool isLeft = spec.bone == HumanBodyBones.LeftHand;
                Vector3 knuckleAxis = isLeft ? leftKnuckleAxis : rightKnuckleAxis;
                Vector3 restKnuckleAxis = isLeft ? _restKnuckleAxisLeft : _restKnuckleAxisRight;

                Quaternion worldDelta;
                if (knuckleAxis.sqrMagnitude > 1e-8f && restKnuckleAxis.sqrMagnitude > 1e-8f)
                {
                    Quaternion restBasis = Quaternion.LookRotation(restDir, restKnuckleAxis);
                    Quaternion capturedBasis = Quaternion.LookRotation(capturedDir, knuckleAxis);
                    worldDelta = capturedBasis * Quaternion.Inverse(restBasis);
                }
                else
                {
                    worldDelta = Quaternion.FromToRotation(restDir, capturedDir); // 손 랜드마크가 안 잡힌 드문 경우 대비책
                }

                Quaternion targetWorldRot = worldDelta * restWorldRot;
                targetLocalRot = Quaternion.Inverse(parentWorldRot) * targetWorldRot;
            }
            else
            {
                Quaternion worldDelta = Quaternion.FromToRotation(restDir, capturedDir);
                Quaternion targetWorldRot = worldDelta * restWorldRot;
                targetLocalRot = Quaternion.Inverse(parentWorldRot) * targetWorldRot;
            }

            float t = isFinger ? fingerSmoothing : armSmoothing;
            bone.localRotation = Quaternion.Slerp(bone.localRotation, targetLocalRot, t);
        }
    }

    // 그 프레임의 손 가로축(검지MCP<->새끼MCP) -- 손목 비틀림(손바닥 방향) 계산에 쓴다.
    private static Vector3 ComputeKnuckleAxis(float[] points, int handBase)
    {
        Vector3 indexMcp = ReadPoint(points, handBase + 5);
        Vector3 pinkyMcp = ReadPoint(points, handBase + 17);
        if (HasNaN(indexMcp) || HasNaN(pinkyMcp)) return Vector3.zero;

        Vector3 axis = pinkyMcp - indexMcp;
        return axis.sqrMagnitude < 1e-8f ? Vector3.zero : axis.normalized;
    }

    private static bool IsFingerBone(HumanBodyBones bone)
    {
        string name = bone.ToString();
        return name.Contains("Thumb") || name.Contains("Index") || name.Contains("Middle")
            || name.Contains("Ring") || name.Contains("Little");
    }

    // 재생 중이 아닐 때(대기/문장 종료 후) 팔을 T포즈 대신 자연스럽게 내린 자세로 둔다.
    private static readonly HumanBodyBones[] IdleArmBones =
    {
        HumanBodyBones.LeftUpperArm, HumanBodyBones.LeftLowerArm,
        HumanBodyBones.RightUpperArm, HumanBodyBones.RightLowerArm,
    };

    public void ApplyIdlePose()
    {
        if (!_ready) CacheRestPose();
        if (!_ready) return;

        foreach (HumanBodyBones b in IdleArmBones)
        {
            Transform bone = _animator.GetBoneTransform(b);
            if (bone == null || !_restWorldRot.TryGetValue(b, out Quaternion restWorldRot)) continue;
            if (!_restDir.TryGetValue(b, out Vector3 restDir)) continue;

            Quaternion worldDelta = Quaternion.FromToRotation(restDir, Vector3.down);
            Quaternion targetWorldRot = worldDelta * restWorldRot;

            Transform parent = bone.parent;
            Quaternion parentWorldRot = parent != null ? parent.rotation : Quaternion.identity;
            bone.localRotation = Quaternion.Inverse(parentWorldRot) * targetWorldRot;
        }
    }

    private static Vector3 ReadPoint(float[] points, int pointIdx)
    {
        int i = pointIdx * 3;
        return new Vector3(points[i], points[i + 1], points[i + 2]);
    }

    private static bool HasNaN(Vector3 v) => float.IsNaN(v.x) || float.IsNaN(v.y) || float.IsNaN(v.z);
}
