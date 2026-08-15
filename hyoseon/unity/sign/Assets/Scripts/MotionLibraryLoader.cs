using System.Collections.Generic;
using System.IO;
using UnityEngine;

// StreamingAssets/MotionLibrary/ 아래의 모든 <gloss>.json을 한 번에 읽어 gloss_id ->
// MotionClip 딕셔너리로 들고 있는다. 몇 천 개 규모라도 시작할 때 한 번만 전부 읽어서
// 메모리에 캐시해두는 게 재생 중간에 파일을 매번 읽는 것보다 간단하고 끊김이 없다.
public class MotionLibraryLoader : MonoBehaviour
{
    [Tooltip("StreamingAssets 기준 상대경로")]
    public string libraryFolder = "MotionLibrary";

    private readonly Dictionary<string, MotionClip> _clips = new Dictionary<string, MotionClip>();
    private bool _loaded;

    public void LoadAll()
    {
        if (_loaded) return;
        _loaded = true;
        _clips.Clear();

        string dir = Path.Combine(Application.streamingAssetsPath, libraryFolder);
        if (!Directory.Exists(dir))
        {
            Debug.LogWarning($"MotionLibraryLoader: 모션 라이브러리 폴더가 없음: {dir}");
            return;
        }

        string[] files = Directory.GetFiles(dir, "*.json", SearchOption.TopDirectoryOnly);
        foreach (string path in files)
        {
            MotionClip clip;
            try
            {
                clip = JsonUtility.FromJson<MotionClip>(File.ReadAllText(path));
            }
            catch (System.Exception e)
            {
                Debug.LogWarning($"MotionLibraryLoader: JSON 파싱 실패 {path} -- {e.Message}");
                continue;
            }

            // gloss_id가 JSON 안에 있으면 그걸 키로 쓰고, 비어있으면(구버전 데이터 등) 파일명으로
            // 대체한다.
            string key = string.IsNullOrEmpty(clip?.gloss_id)
                ? Path.GetFileNameWithoutExtension(path)
                : clip.gloss_id;

            if (clip == null || clip.frames == null || clip.frames.Count == 0)
            {
                Debug.LogWarning($"MotionLibraryLoader: 빈 클립 건너뜀: {key}");
                continue;
            }

            _clips[key] = clip;
        }

        Debug.Log($"모션 라이브러리 로드 완료: {_clips.Count}개 gloss");
    }

    public bool TryGetClip(string glossId, out MotionClip clip)
    {
        if (!_loaded) LoadAll();
        return _clips.TryGetValue(glossId, out clip);
    }
}
