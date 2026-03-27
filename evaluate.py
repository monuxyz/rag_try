import json
from rag_pipeline import generate_answer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

with open("golden_dataset.json") as f:
    dataset = json.load(f)

for item in dataset:
    gen, sources = generate_answer(item["question"])

    score = cosine_similarity(
        model.encode([gen]),
        model.encode([item["answer"]])
    )[0][0]

    print("\nQ:", item["question"])
    print("Expected:", item["answer"])
    print("Generated:", gen)
    print("Similarity:", score)
    print("Sources:", [s["source"] for s in sources])
    print("-" * 50)