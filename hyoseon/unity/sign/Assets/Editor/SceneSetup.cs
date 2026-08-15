using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// 배치 모드에서 -executeMethod로 호출해서, 아바타를 씬에 배치하고 SentencePlayer를 붙인 뒤
// 씬을 저장한다. 에디터 GUI를 직접 조작할 수 없는 환경(CLI)에서 씬 구성을 재현하기 위한
// 일회성 셋업 스크립트.
public static class SceneSetup
{
    private const string ScenePath = "Assets/Scenes/SampleScene.unity";
    private const string VrmAssetPath = "Assets/Scenes/sonavatar.vrm";

    public static void SetupAvatarScene()
    {
        var scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);

        GameObject vrmAsset = AssetDatabase.LoadAssetAtPath<GameObject>(VrmAssetPath);
        if (vrmAsset == null)
        {
            Debug.LogError($"SceneSetup: VRM 에셋을 못 찾음: {VrmAssetPath}");
            EditorApplication.Exit(1);
            return;
        }

        GameObject avatar = (GameObject)PrefabUtility.InstantiatePrefab(vrmAsset, scene);
        if (avatar == null)
        {
            // 일부 VRM 임포터 설정에서는 프리팹이 아니라 일반 GameObject 에셋으로 잡힐 수 있어
            // 그 경우는 그냥 Instantiate로 대체한다.
            avatar = Object.Instantiate(vrmAsset);
            SceneManager_MoveGameObjectToScene(avatar, scene);
        }
        avatar.name = "Avatar";
        avatar.transform.position = Vector3.zero;
        avatar.transform.rotation = Quaternion.identity;

        var animator = avatar.GetComponent<Animator>();
        if (animator == null)
        {
            Debug.LogError("SceneSetup: 아바타에 Animator 컴포넌트가 없음 -- VRM 임포트가 제대로 안 됐을 수 있음.");
            EditorApplication.Exit(1);
            return;
        }
        if (animator.avatar == null || !animator.avatar.isHuman)
        {
            Debug.LogError("SceneSetup: 아바타의 Avatar가 Humanoid로 설정되어 있지 않음.");
            EditorApplication.Exit(1);
            return;
        }
        Debug.Log($"SceneSetup: Humanoid 아바타 확인됨 (avatar.isValid={animator.avatar.isValid}, isHuman={animator.avatar.isHuman}).");

        avatar.AddComponent<SentencePlayer>();

        EditorSceneManager.MarkSceneDirty(scene);
        bool saved = EditorSceneManager.SaveScene(scene);
        Debug.Log($"SceneSetup: 씬 저장 {(saved ? "성공" : "실패")}: {ScenePath}");

        if (!saved)
        {
            EditorApplication.Exit(1);
        }
    }

    private static void SceneManager_MoveGameObjectToScene(GameObject go, UnityEngine.SceneManagement.Scene scene)
    {
        UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(go, scene);
    }
}
