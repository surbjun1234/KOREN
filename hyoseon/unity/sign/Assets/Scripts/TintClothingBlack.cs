using UnityEngine;

// 아바타 옷(Bottoms/Shoes/Tops CLOTH 머티리얼)을 런타임에 검은색으로 칠한다.
// VRM 머티리얼이 아바타 파일 안에 내장돼있어서 Project 창에서 직접 색을 편집할 수 없을 때
// 쓰는 방법 -- Renderer.materials(공유 아님, 인스턴스)로 접근해서 원본 에셋은 안 건드리고
// 화면에 보이는 색만 바꾼다.
public class TintClothingBlack : MonoBehaviour
{
    [Tooltip("머티리얼 이름에 이 문자열 중 하나라도 포함되면 색을 바꾼다")]
    public string[] targetNameContains = { "Bottoms", "Shoes", "Tops" };
    public Color color = Color.black;

    // MToon(VRM 셰이더)은 색 관련 속성이 여러 개다 -- Lit Color 하나만 바꾸면 Shade Color나
    // Emission이 원래 밝은 색 그대로 남아서 검게 안 보일 수 있다. 알려진 후보를 전부 시도한다.
    private static readonly string[] ColorPropertyCandidates =
    {
        "_Color", "_BaseColor", "_MainColor", "_ShadeColor", "_RimColor",
    };
    private static readonly string[] EmissionZeroCandidates =
    {
        "_EmissionColor", "_EmissiveColor",
    };

    private void Start()
    {
        var renderers = GetComponentsInChildren<Renderer>(true);
        int changed = 0;
        foreach (var r in renderers)
        {
            var mats = r.materials; // 접근하는 순간 인스턴스화됨(원본 에셋 안 건드림)
            foreach (var mat in mats)
            {
                if (mat == null) continue;

                bool isTarget = false;
                foreach (var key in targetNameContains)
                {
                    if (mat.name.Contains(key)) { isTarget = true; break; }
                }
                if (!isTarget) continue;

                // 진단: 이 머티리얼(셰이더: mat.shader.name)이 실제로 어떤 색 속성을 갖고 있는지.
                var found = new System.Collections.Generic.List<string>();
                int applied = 0;
                foreach (var prop in ColorPropertyCandidates)
                {
                    if (!mat.HasProperty(prop)) continue;
                    found.Add(prop);
                    Color c = color;
                    c.a = mat.HasProperty(prop) ? mat.GetColor(prop).a : 1f; // 알파는 유지
                    mat.SetColor(prop, c);
                    applied++;
                }
                foreach (var prop in EmissionZeroCandidates)
                {
                    if (!mat.HasProperty(prop)) continue;
                    mat.SetColor(prop, Color.black);
                    applied++;
                }

                Debug.Log($"[옷 색상] {mat.name} (shader={mat.shader.name}): 속성 [{string.Join(", ", found)}] 발견, {applied}개 적용");
                if (applied > 0) changed++;
            }
        }
        Debug.Log($"[옷 색상] 총 {changed}개 머티리얼 변경 성공");
    }
}
