using System;
using System.Collections.Generic;
using UnityEngine;

// recognize/hand2/src/contracts/avatar_contract.py의 스키마와 정확히 대응하는 C# 쪽 계약.
// ④(한국어->글로스) -> ⑤(3D 아바타) 인터페이스. JsonUtility로 역직렬화하므로 필드 이름이
// Python 쪽 dataclass 필드명과 정확히 같아야 한다(snake_case 그대로 유지).
[Serializable]
public class GlossToken
{
    public int order;
    public string gloss_id;
    public string express; // "s"=수지 "f"=지화 "d"=동적숫자 "n"=숫자
    public bool dominant = true; // strong(우세손) 기준 시퀀스이므로 기본 true
}

[Serializable]
public class NmsSpan
{
    public string type; // nms_script의 8종 키(Mmo/Hno/Mo1/Hs/EBf/Mctr/Ci/Ebu) 중 하나
    public int start_order;
    public int end_order;
}

[Serializable]
public class AvatarPayload
{
    public string source_text;
    public string sentence_type; // "statement" | "question" | "negation"
    public List<GlossToken> gloss_sequence = new List<GlossToken>();
    public List<NmsSpan> nms = new List<NmsSpan>();

    public static AvatarPayload FromJson(string json) => JsonUtility.FromJson<AvatarPayload>(json);
}
