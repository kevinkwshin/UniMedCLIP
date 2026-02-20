from huggingface_hub import snapshot_download

MODELS = {
    "biomedbert": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
    "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
    "medcpt":     "ncbi/MedCPT-Article-Encoder",
    "bge-m3":     "BAAI/bge-m3",
}

base_dir = "./hugginface_models"
for name, repo in MODELS.items():
    print(f"Downloading {name}: {repo}")
    snapshot_download(
        repo_id=repo,
        local_dir=f"{base_dir}/{name}",
        local_dir_use_symlinks=False,  # 폴더째 이동/압축 쉬움
        revision="main",
    )
print("DONE")