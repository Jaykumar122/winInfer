import json
import os
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

os.environ["HF_HOME"] = r"D:\WinInfer\cache\huggingface"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"D:\WinInfer\cache\huggingface\hub"

api = HfApi()

candidates = [
    "Qwen/Qwen4-35B-A3B",
    "ggml-org/Qwen4-35B-A3B-GGUF",
    "yan2026/Qwen4-35B-A3B-GGUF",
    "OpenferenceLabs/Qwen4-35B-A3B-GGUF",
    "lmstudio-community/Qwen4-35B-A3B-GGUF",
    "mradermacher/Qwen4-35B-A3B-GGUF",
    "unsloth/Qwen4-35B-A3B-GGUF",
]

# Also search HF for Qwen4-35B-A3B-GGUF
try:
    found = list(api.list_models(search="Qwen4-35B-A3B", limit=20))
    for m in found:
        if m.id not in candidates and ("gguf" in m.id.lower() or "qwen4-35b-a3b" in m.id.lower()):
            candidates.append(m.id)
except Exception as e:
    print("Search error:", e)

results = {}
for repo in candidates:
    try:
        info = api.model_info(repo, files_metadata=True)
        files = []
        for s in info.siblings or []:
            files.append({
                "rfilename": s.rfilename,
                "size": s.size,
                "lfs_sha256": s.lfs.sha256 if s.lfs else None,
            })
        results[repo] = {
            "exists": True,
            "sha": info.sha,
            "lastModified": str(info.lastModified),
            "tags": info.tags,
            "cardData": info.cardData.to_dict() if info.cardData else None,
            "files": files,
        }
        print(f"[OK] {repo} | rev={info.sha[:12]} | files={len(files)}")
    except Exception as e:
        results[repo] = {"exists": False, "error": str(e)}
        print(f"[MISS] {repo} | {e}")

out_path = Path(r"D:\WinInfer\models\qwen4-35b-a3b\metadata\hf_repo_comparison.json")
out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved to", out_path)
