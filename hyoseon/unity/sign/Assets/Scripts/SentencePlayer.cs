using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

// gloss_sequence를 순서대로 순회하며 각 gloss의 모션 클립을 재생한다. 클립 사이는 하드컷 대신
// 몇 프레임 회전 블렌딩으로 이어붙인다.
[RequireComponent(typeof(Animator))]
public class SentencePlayer : MonoBehaviour
{
    [Tooltip("StreamingAssets 기준 상대경로. 테스트용 AvatarPayload JSON.")]
    public string testPayloadPath = "TestPayload/sample_sentence.json";

    // ④(한국어->글로스) 서버 연동 -- 아직 실제 KoBART 모델은 학습 전이라, 텍스트에서 아는 글로스
    // 키워드만 찾아 순서대로 돌려주는 스텁 서버(recognize/hand2/src/server/serve.py)를 이용한다.
    // Unity와 서버가 같은 머신(VM)에서 돌 예정이라 serverUrl은 그냥 localhost -- 별도 SSH 터널
    // 필요 없음. 토글을 꺼두면 로컬 testPayloadPath 파일을 그대로 쓴다 -- 서버 없이도 항상
    // 테스트 가능하게 유지.
    [Header("서버 연동 (④ 한국어->글로스, 지금은 스텁)")]
    [Tooltip("켜면 로컬 JSON 대신 서버에 inputText를 보내서 AvatarPayload를 받아온다.")]
    public bool useServerPayload = true;
    [Tooltip("번역 스텁 서버 주소 (Unity와 같은 머신에서 돌면 localhost 그대로 쓰면 됨)")]
    public string serverUrl = "http://localhost:8765/translate";
    [Tooltip("서버로 보낼 테스트용 한국어 문장")]
    public string inputText = "저 사람 병원 가요";
    // 2026-08-15: 처음엔 "켜지면 바로 재생"이 편해서 기본 true로 뒀는데, 이게 매번 고정된
    // inputText(테스트 문장)를 자동으로 보내버려서 실제 음성인식 연동 흐름과는 안 맞는다는
    // 걸 깨닫고 다시 false로 되돌림. 진짜 텍스트는 STT 쪽에서 PlayFromText(text)를 직접
    // 호출해서 넣어줘야 한다 -- 그 연결은 아직 없음(STT 자체가 아직 없어서).
    [Tooltip("켜면 Play 시작하자마자 위 testPayloadPath(또는 서버) 문장을 자동 재생한다. " +
        "끄면 대기 자세로 가만히 있다가 PlayFromText 호출을 기다린다.")]
    public bool autoPlayOnStart = false;

    [Tooltip("라이브러리에 없는 gloss_id를 만나면 건너뛰고 경고만 남길지 여부")]
    public bool skipMissingClips = true;

    [Tooltip("문장 재생이 끝나면 자동으로 다시 재생할지 여부.")]
    public bool loopPlayback = false;
    [Tooltip("반복 재생 사이 대기 시간(초)")]
    public float loopDelaySeconds = 1f;

    [Tooltip("수어 재생 속도 배율. 1=원본 fps 그대로, 0.5=절반 속도(느리게), 2=두 배 속도(빠르게).")]
    [Range(0.1f, 3f)] public float playbackSpeed = 1f;

    [Tooltip("gloss 클립 사이 전환 시 보간할 프레임 수. 각 클립은 서로 다른 영상에서 따로 뽑혀서 " +
        "이어붙이는 경계에서 손 위치가 실제로 크게 점프한다 -- 하드컷 대신 이전 클립 마지막 자세 -> " +
        "다음 클립 첫 자세로 몇 프레임 보간해서 부드럽게 넘어간다.")]
    public int transitionBlendFrames = 8;

    [Tooltip("켜면 원본 캡처 좌표(54점 스켈레톤)를 아바타 옆에 선으로 그려서, 아바타가 실제로 그 " +
        "좌표를 따라가는지 게임 뷰에서 바로 비교할 수 있다.")]
    public bool showSkeletonOverlay = false;
    [Tooltip("스켈레톤을 아바타 기준 어디에 그릴지 (비워두면 이 GameObject 위치)")]
    public Transform skeletonOrigin;

    private MotionLibraryLoader _library;
    private LandmarkRetargeter _retargeter;
    private LandmarkSkeletonVisualizer _skeleton;
    private Coroutine _currentPlayback;

    private void Awake()
    {
        _library = GetComponent<MotionLibraryLoader>();
        if (_library == null)
        {
            _library = gameObject.AddComponent<MotionLibraryLoader>();
        }
        _retargeter = GetComponent<LandmarkRetargeter>();
        if (_retargeter == null)
        {
            _retargeter = gameObject.AddComponent<LandmarkRetargeter>();
        }
        if (showSkeletonOverlay)
        {
            _skeleton = GetComponent<LandmarkSkeletonVisualizer>();
            if (_skeleton == null)
            {
                _skeleton = gameObject.AddComponent<LandmarkSkeletonVisualizer>();
            }
            _skeleton.origin = skeletonOrigin;
        }
    }

    private void ApplyFrameWithOverlay(float[] points)
    {
        _retargeter.ApplyFrame(points);
        if (_skeleton != null)
        {
            // Awake에서 한 번만 복사해오면 Play 모드 중 Inspector에서 skeletonOrigin을 바꿔도
            // 반영이 안 된다 -- 매 프레임 다시 동기화한다. scale은 여기서 동기화하지 않는다 --
            // LandmarkSkeletonVisualizer.scale을 플레이 모드 중에 직접 만져도 매번 덮어써져서
            // 안 바뀌는 것처럼 보인다는 문제가 있어(2026-08-14), scale은 그쪽 컴포넌트의 값을
            // 그대로 유일한 기준으로 쓴다.
            _skeleton.origin = skeletonOrigin;
            _skeleton.DrawFrame(points);
        }
    }

    private void Start()
    {
        _retargeter.ApplyIdlePose(); // T포즈 대신 팔을 내린 대기 자세로 시작

        _library.LoadAll();

        if (autoPlayOnStart)
        {
            _currentPlayback = StartCoroutine(StartupSequence());
        }
    }

    // 텍스트 입력 UI(TextInputUI)에서 호출한다. 지금 재생 중인 문장(루프 포함)을 멈추고
    // 새 텍스트를 서버로 보내 그 응답 글로스를 재생한다. 기존 Start()/StartupSequence()
    // 흐름은 그대로 두고, 이 메서드는 그 위에 얹는 새 진입점일 뿐이다.
    public void PlayFromText(string text)
    {
        if (_currentPlayback != null)
        {
            StopCoroutine(_currentPlayback);
        }
        inputText = text;
        useServerPayload = true; // UI로 입력했다는 건 서버 번역을 쓰겠다는 뜻
        _currentPlayback = StartCoroutine(StartupSequence());
    }

    private IEnumerator StartupSequence()
    {
        AvatarPayload payload = null;

        if (useServerPayload)
        {
            yield return FetchPayloadFromServer(inputText, result => payload = result);
            if (payload == null)
            {
                Debug.LogWarning("서버에서 AvatarPayload를 못 받아와서 재생을 시작하지 않는다.");
                yield break;
            }
        }
        else
        {
            payload = LoadTestPayload();
            if (payload == null)
            {
                Debug.LogWarning("테스트 AvatarPayload를 찾지 못해 재생을 시작하지 않는다.");
                yield break;
            }
        }

        yield return PlaySentence(payload);
    }

    private AvatarPayload LoadTestPayload()
    {
        string path = Path.Combine(Application.streamingAssetsPath, testPayloadPath);
        if (!File.Exists(path))
        {
            Debug.LogWarning($"테스트 페이로드 없음: {path}");
            return null;
        }
        return AvatarPayload.FromJson(File.ReadAllText(path));
    }

    // 서버(스텁이든 나중에 진짜 KoBART든)에 한국어 텍스트를 POST하고 AvatarPayload JSON을
    // 받아온다. JsonUtility가 요구하는 필드명(snake_case)과 서버 응답 스키마
    // (avatar_contract.py::AvatarPayload.to_dict())가 정확히 일치해야 파싱된다.
    private IEnumerator FetchPayloadFromServer(string text, System.Action<AvatarPayload> onResult)
    {
        string body = JsonUtility.ToJson(new TranslateRequestBody { text = text });
        byte[] bodyBytes = Encoding.UTF8.GetBytes(body);

        using (var req = new UnityWebRequest(serverUrl, "POST"))
        {
            req.uploadHandler = new UploadHandlerRaw(bodyBytes);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");

            Debug.Log($"서버 요청: {serverUrl} <- \"{text}\"");
            yield return req.SendWebRequest();

            if (req.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning($"서버 요청 실패: {req.error} (serve.py가 {serverUrl}에서 실행 중인지 확인)");
                onResult(null);
                yield break;
            }

            string json = req.downloadHandler.text;
            Debug.Log($"서버 응답: {json}");
            onResult(AvatarPayload.FromJson(json));
        }
    }

    [System.Serializable]
    private class TranslateRequestBody
    {
        public string text;
    }

    private IEnumerator PlaySentence(AvatarPayload payload)
    {
        // order 순서를 보장 (계약상 이미 순서대로 오지만 방어적으로 정렬)
        payload.gloss_sequence.Sort((a, b) => a.order.CompareTo(b.order));

        // 루프가 반복될 때 이전 바퀴의 마지막 프레임 -- 다음 바퀴 첫 gloss와 블렌딩하는 데 쓴다.
        // ApplyIdlePose로 손목을 리셋해버리면 이 연결이 끊겨서 루프 재시작 지점마다 하드컷이
        // 생긴다 -- 그래서 반복 재생 중엔 대기 자세로 리셋하지 않고 마지막 자세를 그대로
        // 유지하다가 다음 바퀴 시작과 블렌딩한다. 진짜로 재생이 끝날 때만 대기 자세로 돌아간다.
        MotionFrame lastFrameOfPreviousLoop = null;

        do
        {
            Debug.Log($"문장 재생 시작: \"{payload.source_text}\" ({payload.gloss_sequence.Count} glosses)");
            MotionFrame previousLastFrame = lastFrameOfPreviousLoop;

            foreach (GlossToken token in payload.gloss_sequence)
            {
                if (!_library.TryGetClip(token.gloss_id, out MotionClip clip))
                {
                    Debug.LogWarning($"모션 클립 없음: gloss_id={token.gloss_id} (express={token.express})");
                    if (skipMissingClips) continue;
                    yield break;
                }

                if (previousLastFrame != null && clip.frames.Count > 0)
                {
                    yield return PlayTransition(previousLastFrame, clip.frames[0], clip.fps);
                }

                yield return PlayClip(clip);

                if (clip.frames.Count > 0)
                {
                    previousLastFrame = clip.frames[clip.frames.Count - 1];
                }
            }

            lastFrameOfPreviousLoop = previousLastFrame;
            Debug.Log("문장 재생 완료.");

            if (!loopPlayback)
            {
                _retargeter.ApplyIdlePose(); // 정말 끝나는 경우에만 T포즈 대신 대기 자세로 복귀
            }
            else
            {
                yield return new WaitForSeconds(loopDelaySeconds); // 마지막 자세 유지, 다음 바퀴 시작과 블렌딩됨
            }
        } while (loopPlayback);
    }

    private IEnumerator PlayClip(MotionClip clip)
    {
        float frameDuration = 1f / Mathf.Max(clip.fps, 1f) / Mathf.Max(playbackSpeed, 0.01f);

        foreach (MotionFrame frame in clip.frames)
        {
            ApplyFrameWithOverlay(frame.points);
            yield return new WaitForSeconds(frameDuration);
        }
    }

    // 이전 클립의 마지막 자세 -> 다음 클립의 첫 자세로 넘어간다. 양 끝 프레임의 "목표 회전"을
    // 먼저 각각 계산해두고, 회전 자체를 Slerp로 보간해서 적용한다 (좌표를 먼저 보간한 뒤 회전을
    // 다시 계산하면 점은 부드러워도 회전은 안 부드러울 수 있다). 스켈레톤 시각화는 순수 표시
    // 전용이라 여전히 점 보간을 쓴다(회전과 무관, 화면에 궤적만 보여주면 됨).
    private IEnumerator PlayTransition(MotionFrame fromFrame, MotionFrame toFrame, float fps)
    {
        if (transitionBlendFrames <= 0) yield break;
        if (fromFrame.points.Length != toFrame.points.Length) yield break;

        float frameDuration = 1f / Mathf.Max(fps, 1f) / Mathf.Max(playbackSpeed, 0.01f);

        Dictionary<HumanBodyBones, Quaternion> fromRotations = _retargeter.ComputeAllTargetRotations(fromFrame.points);
        Dictionary<HumanBodyBones, Quaternion> toRotations = _retargeter.ComputeAllTargetRotations(toFrame.points);

        float[] blendedPoints = new float[fromFrame.points.Length];
        var blendedRotations = new Dictionary<HumanBodyBones, Quaternion>();

        for (int i = 1; i <= transitionBlendFrames; i++)
        {
            float t = (float)i / (transitionBlendFrames + 1);

            blendedRotations.Clear();
            foreach (var kv in fromRotations)
            {
                if (!toRotations.TryGetValue(kv.Key, out Quaternion toRot)) continue;
                Quaternion fromRot = kv.Value;
                if (Quaternion.Dot(fromRot, toRot) < 0f)
                {
                    toRot = new Quaternion(-toRot.x, -toRot.y, -toRot.z, -toRot.w);
                }
                blendedRotations[kv.Key] = Quaternion.Slerp(fromRot, toRot, t);
            }
            _retargeter.ApplySpecificRotations(blendedRotations);

            if (_skeleton != null)
            {
                for (int j = 0; j < blendedPoints.Length; j++)
                {
                    blendedPoints[j] = Mathf.Lerp(fromFrame.points[j], toFrame.points[j], t);
                }
                _skeleton.origin = skeletonOrigin;
                _skeleton.DrawFrame(blendedPoints);
            }

            yield return new WaitForSeconds(frameDuration);
        }
    }
}
