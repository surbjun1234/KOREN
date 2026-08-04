using UnityEngine;
using System.IO;

public class LandmarkVisualizer : MonoBehaviour
{
    public GameObject pointPrefab;

    private GameObject[] points;

    private BodyData bodyData;

    int frame = 0;

    float timer = 0;

    public float fps = 30f;

    void Start()
    {
        string path = Path.Combine(Application.streamingAssetsPath, "body.json");

        string json = File.ReadAllText(path);

        bodyData = JsonUtility.FromJson<BodyData>(json);

        points = new GameObject[49];

        for (int i = 0; i < 49; i++)
        {
            points[i] = Instantiate(pointPrefab);

            points[i].name = "Point_" + i;
        }
    }

    void Update()
    {
        timer += Time.deltaTime;

        if (timer < 1f / fps)
            return;

        timer = 0;

        if (frame >= bodyData.frames.Length)
            frame = 0;

        Debug.Log($"Frame : {frame}");

        DrawFrame(frame);

        frame++;
    }

    void DrawFrame(int f)
    {
        for (int i = 0; i < 49; i++)
        {
            Point3D p = bodyData.frames[f].points[i];

            points[i].transform.position =
                new Vector3(
                    p.x,
                    -p.y,
                    p.z
                );
        }
    }
}