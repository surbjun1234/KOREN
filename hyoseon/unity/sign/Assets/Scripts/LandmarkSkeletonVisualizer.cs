using System.Collections.Generic;
using UnityEngine;

// ApplyFrame에 들어가는 원본 54점 캡처 좌표를 LineRenderer로 그려서, 아바타가 실제로 그
// 좌표를 따라가고 있는지 게임 뷰에서 바로 눈으로 비교할 수 있게 한다. hyoseon/preprocess/
// visualize_gloss_sequence.py(2D matplotlib 버전)의 3D/실시간 버전.
public class LandmarkSkeletonVisualizer : MonoBehaviour
{
    [Tooltip("스켈레톤을 그릴 기준 위치 (비워두면 아바타 Hips 본 위치를 자동으로 씀 -- 이 컴포넌트가 " +
        "붙은 GameObject의 Transform 위치는 아바타 실제 몸통 위치랑 다를 수 있어서(실측 확인: 스켈레톤이 " +
        "캐릭터랑 동떨어진 곳에 그려짐, 2026-08-14) Hips를 기본값으로 쓴다.")]
    public Transform origin;
    private Animator _animator;
    // 아래 5개 값은 사용자가 에디터에서 직접 맞춰서 아바타와 거의 일치한다고 확인한 값
    // (2026-08-14, C:\Users\HYOSEON\Desktop\1.png 인스펙터 스크린샷 기준)을 기본값으로 고정한
    // 것이다. 필요하면 계속 조절 가능.
    [Tooltip("정규화 좌표(어깨너비=1) -> 월드 단위 배율.")]
    [Range(0.01f, 0.5f)] public float scale = 0.15f;
    [Tooltip("스켈레톤 전체를 위(+)/아래(-)로 밀어내는 높이 보정(월드 단위). 아바타보다 낮게 보이면 이 값을 올린다.")]
    [Range(-0.5f, 0.5f)] public float verticalOffset = 0.13f;
    [Tooltip("X축(좌우)만 추가로 늘이는 배율. 1이면 변화 없음, 커질수록 스켈레톤이 좌우로 더 길어진다.")]
    [Range(0.5f, 3f)] public float xAxisStretch = 2.03f;
    [Tooltip("Y축(위아래)만 추가로 늘이는 배율. 1이면 변화 없음, 커질수록 스켈레톤이 위아래로 더 길어진다.")]
    [Range(0.5f, 3f)] public float yAxisStretch = 1.2f;
    [Tooltip("스켈레톤을 아바타 앞(-)/뒤(+)로 밀어내는 깊이 보정(월드 단위). 아바타보다 앞에 있는 것 같으면 값을 올려서 뒤로 보낸다. 아바타의 현재 방향(회전) 기준으로 적용된다.")]
    [Range(-1f, 1f)] public float depthOffset = -0.03f;
    [Tooltip("몸=검정, 왼손=파랑, 오른손=빨강 (Python 시각화 스크립트와 동일한 색 규칙)")]
    public Color bodyColor = Color.black;
    public Color leftHandColor = new Color(0.2f, 0.4f, 1f);
    public Color rightHandColor = new Color(1f, 0.2f, 0.2f);
    [Range(0.005f, 0.05f)] public float lineWidth = 0.01f;

    // LandmarkRetargeter.cs와 동일하게 좌우 스왑된 인덱스를 쓴다 -- 여기만 원래(비스왑) 라벨을
    // 쓰면 아바타의 실제 왼손이 여기서는 빨강(오른손 라벨)으로 그려져서, 아바타와 스켈레톤을
    // 같이 보면 좌우가 반대로 보인다(실측 확인, 2026-08-14).
    private const int NOSE = 0, NECK = 1, L_SHOULDER = 3, R_SHOULDER = 2;
    private const int L_ELBOW = 5, R_ELBOW = 4, L_WRIST = 7, R_WRIST = 6;
    private const int L_HAND = 33, R_HAND = 12;

    private static readonly (int, int)[] BodyBones =
    {
        (NOSE, NECK), (NECK, L_SHOULDER), (NECK, R_SHOULDER),
        (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
        (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
        (L_WRIST, L_HAND), (R_WRIST, R_HAND),
    };

    private static readonly int[][] FingerChains =
    {
        new[] { 0, 1, 2, 3, 4 },
        new[] { 0, 5, 6, 7, 8 },
        new[] { 0, 9, 10, 11, 12 },
        new[] { 0, 13, 14, 15, 16 },
        new[] { 0, 17, 18, 19, 20 },
    };

    private readonly List<(int a, int b, LineRenderer lr)> _bones = new List<(int, int, LineRenderer)>();

    private void Awake()
    {
        _animator = GetComponent<Animator>();
        BuildBoneList();
    }

    private void BuildBoneList()
    {
        foreach (var (a, b) in BodyBones) AddBone(a, b, bodyColor);
        foreach (int[] chain in FingerChains)
            for (int i = 0; i < chain.Length - 1; i++)
                AddBone(L_HAND + chain[i], L_HAND + chain[i + 1], leftHandColor);
        foreach (int[] chain in FingerChains)
            for (int i = 0; i < chain.Length - 1; i++)
                AddBone(R_HAND + chain[i], R_HAND + chain[i + 1], rightHandColor);
    }

    private void AddBone(int a, int b, Color color)
    {
        var go = new GameObject($"bone_{a}_{b}");
        go.transform.SetParent(transform, false);
        var lr = go.AddComponent<LineRenderer>();
        lr.positionCount = 2;
        lr.startWidth = lr.endWidth = lineWidth;
        lr.material = new Material(Shader.Find("Sprites/Default"));
        lr.startColor = lr.endColor = color;
        lr.useWorldSpace = true;
        _bones.Add((a, b, lr));
    }

    // LandmarkRetargeter.ApplyFrame에 넘기는 것과 동일한 points(길이 162 이상)를 받아 그린다.
    public void DrawFrame(float[] points)
    {
        if (points == null || points.Length < 54 * 3) return;

        // 캡처 좌표(pa, pb)는 "아바타가 회전하지 않았을 때"의 로컬 축 기준이다. 아바타 루트가
        // 회전되어 있으면 오프셋을 월드축 그대로 더하는 게 아니라 아바타의 현재 월드 회전만큼
        // 같이 돌려줘야 스켈레톤이 아바타와 같은 방향을 향한다. 이 컴포넌트는 항상 아바타
        // 루트(Animator가 붙은 GameObject)에 붙으므로 transform.rotation이 곧 그 회전값이다.
        // depthOffset도 같은 이유로 avatarRot을 적용해서, 아바타가 몇 도로 돌아가 있든 "아바타
        // 앞/뒤"라는 의미가 그대로 유지되게 한다(월드 Z를 그대로 더하면 아바타가 돌아갔을 때
        // 엉뚱한 방향으로 밀림).
        Quaternion avatarRot = transform.rotation;
        Vector3 basePos = ResolveAnchor() + new Vector3(0f, verticalOffset, 0f) + avatarRot * new Vector3(0f, 0f, depthOffset);

        // X,Y는 normalize.py가 어깨중심을 원점으로 잡아주는데 Z는 크기(어깨너비)만 나누고 원점을
        // 안 맞춘다. MediaPipe 소스는 Z가 원래 작아 안 티났지만, OpenPose 소스는 실제 mm 절대깊이라
        // Z가 -7 안팎으로 커서 스켈레톤이 아바타랑 완전히 동떨어져 보였다(실측 확인, 2026-08-14).
        // 리타게팅 자체는 두 점 차이만 쓰니 이 상수 오프셋이 상쇄돼 괜찮지만, 시각화는 절대값을
        // 그대로 그리므로 목(NECK) 기준으로 Z도 다시 원점을 맞춘다.
        float neckZ = ReadPoint(points, NECK).z;
        if (float.IsNaN(neckZ)) neckZ = 0f;

        foreach (var (a, b, lr) in _bones)
        {
            Vector3 pa = ReadPoint(points, a);
            Vector3 pb = ReadPoint(points, b);
            if (HasNaN(pa) || HasNaN(pb))
            {
                lr.enabled = false;
                continue;
            }
            pa.z -= neckZ;
            pb.z -= neckZ;
            lr.enabled = true;
            lr.SetPosition(0, basePos + avatarRot * ScalePoint(pa));
            lr.SetPosition(1, basePos + avatarRot * ScalePoint(pb));
        }
    }

    // scale은 세 축 전부에 균일하게 적용하고, xAxisStretch는 X축(캡처 좌표 기준 좌우)에만
    // 추가로 곱해서 스켈레톤을 좌우로만 더 늘이거나 줄일 수 있게 한다.
    private Vector3 ScalePoint(Vector3 p)
    {
        return new Vector3(p.x * scale * xAxisStretch, p.y * scale * yAxisStretch, p.z * scale);
    }

    private Vector3 ResolveAnchor()
    {
        if (origin != null) return origin.position;
        // 캡처 좌표 원점은 어깨 중심인데 Hips(엉덩이)를 기준점으로 쓰면 어깨-엉덩이 높이차만큼
        // 스켈레톤이 위로 붕 떠 보인다(실측 확인, 2026-08-14) -- 어깨에 더 가까운 UpperChest/Chest를
        // 우선 쓰고, 없으면 Hips로 대체한다.
        if (_animator != null)
        {
            Transform anchor = _animator.GetBoneTransform(HumanBodyBones.UpperChest)
                ?? _animator.GetBoneTransform(HumanBodyBones.Chest)
                ?? _animator.GetBoneTransform(HumanBodyBones.Hips);
            if (anchor != null) return anchor.position;
        }
        return transform.position;
    }

    private static Vector3 ReadPoint(float[] points, int idx)
    {
        int i = idx * 3;
        return new Vector3(points[i], points[i + 1], points[i + 2]);
    }

    private static bool HasNaN(Vector3 v) => float.IsNaN(v.x) || float.IsNaN(v.y) || float.IsNaN(v.z);
}
