using UnityEngine;
using System.IO;

public class LandmarkPlayer : MonoBehaviour
{
    //--------------------------------
    // Body
    //--------------------------------

    private BodyData bodyData;

    //--------------------------------
    // Animator
    //--------------------------------

    private Animator animator;

    //--------------------------------
    // Bones
    //--------------------------------

    private Transform leftUpper;
    private Transform leftLower;

    private Transform rightUpper;
    private Transform rightLower;

    //--------------------------------
    // Frame
    //--------------------------------

    public float fps = 30f;

    private int frame = 0;

    private float timer = 0f;

    //--------------------------------

    void Start()
    {
        //--------------------------------
        // Animator
        //--------------------------------

        animator = GetComponent<Animator>();

        //--------------------------------
        // Bone
        //--------------------------------

        leftUpper =
            animator.GetBoneTransform(HumanBodyBones.LeftUpperArm);

        leftLower =
            animator.GetBoneTransform(HumanBodyBones.LeftLowerArm);

        rightUpper =
            animator.GetBoneTransform(HumanBodyBones.RightUpperArm);

        rightLower =
            animator.GetBoneTransform(HumanBodyBones.RightLowerArm);

        //--------------------------------
        // JSON
        //--------------------------------

        string path =
            Path.Combine(
                Application.streamingAssetsPath,
                "body.json");

        string json =
            File.ReadAllText(path);

        bodyData =
            JsonUtility.FromJson<BodyData>(json);

        Debug.Log("Frame = " + bodyData.frames.Length);
    }

    //--------------------------------

    void Update()
    {
        timer += Time.deltaTime;

        if (timer < 1f / fps)
            return;

        timer = 0f;

        if (frame >= bodyData.frames.Length)
            frame = 0;

        UpdateLeftArm(frame);

        frame++;
    }

    //--------------------------------

    void UpdateLeftArm(int f)
    {
        Point3D shoulder =
            bodyData.frames[f].points[43];

        Point3D elbow =
            bodyData.frames[f].points[45];

        Point3D wrist =
            bodyData.frames[f].points[47];

        Vector3 S =
            Convert(shoulder);

        Vector3 E =
            Convert(elbow);

        Vector3 W =
            Convert(wrist);

        Debug.DrawLine(S, E, Color.red);

        Debug.DrawLine(E, W, Color.green);

        leftUpper.localRotation =
            Quaternion.Euler(0, 30, 0);
    }

    //--------------------------------

    Vector3 Convert(Point3D p)
    {
        return new Vector3(
            p.x,
            -p.y,
            p.z
        );
    }
}