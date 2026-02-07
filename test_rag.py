from rag_utils import RAGSystem

rag = RAGSystem()
query = "Some common knowledge about cats."
print(f"Vector store loaded. Number of docs: {rag.vector_store.index.ntotal}")
print(f"Querying: {query}")
results_with_score = rag.vector_store.similarity_search_with_score(query, k=10)
for i, (doc, score) in enumerate(results_with_score):
    print(f"Rank {i+1} | Score: {score}")
    print(f"Content snippet: {doc.page_content}...")
    if "猫" in doc.page_content:
        print(">>> FOUND TARGET CHUNK! <<<")
    print("-" * 20)

# result = rag.query(query)
# ...
