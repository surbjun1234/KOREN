using System;
using System.Collections.Generic;
using UnityEngine;

// recognize/hand2/src/contracts/avatar_contract.py 의 AvatarPayload 스키마를 그대로 미러링한다.
// 필드 이름은 JsonUtility가 그대로 매칭할 수 있도록 Python dataclass의 snake_case를 유지한다.
// 이 스키마를 바꾸면 서범준님 쪽(④ 한국어→글로스) 코드가 깨지므로 임의로 필드를 추가/변경하지 않는다.

[Serializable]
public class GlossToken
{
    public int order;
    public string gloss_id;
    public string express; // "s"=수지 "f"=지화 "d"=동적숫자 "n"=숫자
    public bool dominant;
}

[Serializable]
public class NmsSpan
{
    public string type; // Mmo/Hno/Mo1/Hs/EBf/Mctr/Ci/Ebu 중 하나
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

    public static AvatarPayload FromJson(string json)
    {
        return JsonUtility.FromJson<AvatarPayload>(json);
    }
}
