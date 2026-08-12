using System;
using System.Collections.Generic;
using UnityEngine;

// hyoseon/preprocess/build_motion_library.py 가 굽는 <gloss_id>.json 하나의 스키마.
//
// 본 회전을 Python에서 미리 계산하지 않고 "관절 위치"만 굽는 이유: 로컬 본 회전은
// 아바타 리그의 T포즈(rest pose) 방향을 알아야 계산할 수 있는데, Python은 .vrm을 열지
// 않으므로 그 정보가 없다. 대신 Unity가 실제로 로드한 아바타에서 rest pose를 직접 읽어
// (LandmarkRetargeter) 위치 -> 회전 변환을 수행한다.
//
// points 순서(54점, MediaPipe 기준, x,-y,z로 이미 Unity 좌표계로 변환됨):
//   0~11  : 상체 12점 (nose, neck, l_shoulder, r_shoulder, l_elbow, r_elbow,
//           l_wrist, r_wrist, l_eye, r_eye, l_ear, r_ear) -- recognize/hand2 landmarks.py 순서
//   12~32 : 왼손 21점 (MediaPipe Hand 표준 인덱스: 0=wrist,1-4=thumb,5-8=index,9-12=middle,13-16=ring,17-20=pinky)
//   33~53 : 오른손 21점 (왼손과 동일한 로컬 순서)

[Serializable]
public class MotionFrame
{
    public float[] points; // 길이 162 (54점 x xyz), 순서는 위 주석 참고
}

[Serializable]
public class MotionClip
{
    public string gloss_id;
    public float fps = 30f;
    public List<MotionFrame> frames = new List<MotionFrame>();

    public static MotionClip FromJson(string json) => JsonUtility.FromJson<MotionClip>(json);
}
