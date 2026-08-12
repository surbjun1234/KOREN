using System.Collections.Generic;
using System.IO;
using UnityEngine;

// StreamingAssets/MotionLibrary/*.json 을 전부 읽어 gloss_id -> MotionClip 사전을 만든다.
// hyoseon/preprocess/build_motion_library.py 산출물을 이 폴더로 복사해 두고 쓴다.
public class MotionLibraryLoader : MonoBehaviour
{
    public Dictionary<string, MotionClip> Clips { get; private set; } = new Dictionary<string, MotionClip>();

    public void LoadAll()
    {
        Clips.Clear();

        string dir = Path.Combine(Application.streamingAssetsPath, "MotionLibrary");
        if (!Directory.Exists(dir))
        {
            Debug.LogWarning($"MotionLibrary 폴더 없음: {dir}");
            return;
        }

        foreach (string path in Directory.GetFiles(dir, "*.json"))
        {
            string json = File.ReadAllText(path);
            MotionClip clip = MotionClip.FromJson(json);

            if (clip == null || string.IsNullOrEmpty(clip.gloss_id))
            {
                Debug.LogWarning($"모션 클립 파싱 실패: {path}");
                continue;
            }

            Clips[clip.gloss_id] = clip;
        }

        Debug.Log($"모션 라이브러리 로드 완료: {Clips.Count}개 gloss");
    }

    public bool TryGetClip(string glossId, out MotionClip clip) => Clips.TryGetValue(glossId, out clip);
}
