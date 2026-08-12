using System.Collections;
using System.IO;
using UnityEngine;

// gloss_sequence를 순서대로 순회하며 각 gloss의 모션 클립을 하드컷으로 재생한다.
// 이번 프로토타입 범위: 손 동작(수지)만 재생, NMS(비수지)/블렌딩은 다루지 않는다 (계획 문서 참고).
[RequireComponent(typeof(Animator))]
public class SentencePlayer : MonoBehaviour
{
    [Tooltip("StreamingAssets 기준 상대경로. 테스트용 AvatarPayload JSON.")]
    public string testPayloadPath = "TestPayload/sample_sentence.json";

    [Tooltip("라이브러리에 없는 gloss_id를 만나면 건너뛰고 경고만 남길지 여부")]
    public bool skipMissingClips = true;

    private MotionLibraryLoader _library;
    private LandmarkRetargeter _retargeter;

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
    }

    private void Start()
    {
        _retargeter.ApplyIdlePose(); // T포즈 대신 팔을 내린 대기 자세로 시작

        _library.LoadAll();

        AvatarPayload payload = LoadTestPayload();
        if (payload == null)
        {
            Debug.LogWarning("테스트 AvatarPayload를 찾지 못해 재생을 시작하지 않는다.");
            return;
        }

        StartCoroutine(PlaySentence(payload));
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

    private IEnumerator PlaySentence(AvatarPayload payload)
    {
        Debug.Log($"문장 재생 시작: \"{payload.source_text}\" ({payload.gloss_sequence.Count} glosses)");

        // order 순서를 보장 (계약상 이미 순서대로 오지만 방어적으로 정렬)
        payload.gloss_sequence.Sort((a, b) => a.order.CompareTo(b.order));

        foreach (GlossToken token in payload.gloss_sequence)
        {
            if (!_library.TryGetClip(token.gloss_id, out MotionClip clip))
            {
                Debug.LogWarning($"모션 클립 없음: gloss_id={token.gloss_id} (express={token.express})");
                if (skipMissingClips) continue;
                yield break;
            }

            yield return PlayClip(clip);
        }

        Debug.Log("문장 재생 완료.");
        _retargeter.ApplyIdlePose(); // 재생 끝나면 T포즈로 돌아가지 않고 대기 자세로 복귀
    }

    private IEnumerator PlayClip(MotionClip clip)
    {
        float frameDuration = 1f / Mathf.Max(clip.fps, 1f);

        foreach (MotionFrame frame in clip.frames)
        {
            _retargeter.ApplyFrame(frame.points);
            yield return new WaitForSeconds(frameDuration);
        }
    }
}
