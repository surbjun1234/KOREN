[System.Serializable]
public class Frame
{
    public Point3D[] points;
}

[System.Serializable]
public class BodyData
{
    public Frame[] frames;
}