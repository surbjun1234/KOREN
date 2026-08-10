using UnityEngine;
using System.IO;

public class LandmarkLoader : MonoBehaviour
{
    public BodyData bodyData;

    void Start()
    {
        string path = Path.Combine(Application.streamingAssetsPath, "body.json");

        if (!File.Exists(path))
        {
            Debug.LogError("body.json 없음 : " + path);
            return;
        }

        string json = File.ReadAllText(path);

        bodyData = JsonUtility.FromJson<BodyData>(json);

        Debug.Log("===== BODY INFO =====");
        Debug.Log("프레임 수 : " + bodyData.frames.Length);
        Debug.Log("포인트 수 : " + bodyData.frames[0].points.Length);

        Point3D p = bodyData.frames[0].points[0];

        Debug.Log($"첫 번째 랜드마크 : ({p.x}, {p.y}, {p.z})");
    }
}