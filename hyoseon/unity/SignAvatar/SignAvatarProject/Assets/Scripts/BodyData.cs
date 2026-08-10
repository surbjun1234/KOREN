using System;

[Serializable]
public class Point3D
{
    public float x;
    public float y;
    public float z;
}

[Serializable]
public class BodyFrame
{
    public Point3D[] points;
}

[Serializable]
public class BodyData
{
    public BodyFrame[] frames;
}