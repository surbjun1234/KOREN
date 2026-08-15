using System;
using System.Collections.Generic;

// StreamingAssets/MotionLibrary/<gloss>.json 하나를 그대로 담는 데이터 클래스.
// JsonUtility로 역직렬화하므로 필드 이름이 JSON 키와 정확히 일치해야 한다.
//
// 54점 인덱스 레이아웃(LandmarkRetargeter.cs와 동일 순서, hyoseon/preprocess/build_motion_library.py
// 기준): 0=NOSE, 1=NECK, 2=R_SHOULDER, 3=L_SHOULDER, 4=R_ELBOW, 5=L_ELBOW, 6=R_WRIST,
// 7=L_WRIST, 8~11=예약, 12=R_HAND(21점 블록 시작), 33=L_HAND(21점 블록 시작). 각 손 21점
// 블록은 MediaPipe hand landmark 순서(0=wrist, 1~4=thumb, 5~8=index, 9~12=middle,
// 13~16=ring, 17~20=little)를 그대로 따른다. 좌표는 Python 쪽에서 to_unity_space로 이미
// 변환된 값(Unity 좌표계 기준)이라 Unity 스크립트는 추가 변환 없이 그대로 쓴다.
[Serializable]
public class MotionFrame
{
    public float[] points; // 길이 54*3=162
}

[Serializable]
public class MotionClip
{
    public string gloss_id;
    public float fps;
    public List<MotionFrame> frames = new List<MotionFrame>();
}
