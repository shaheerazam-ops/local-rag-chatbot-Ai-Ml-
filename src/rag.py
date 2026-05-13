from retriever import retrieve
from reranker import rerank
from llm import generate_answer
import time

def rag_pipeline(query , history):

    # 1. Retrieve
    start = time.time()
    docs = retrieve(query, k=5)
    print("Retrieval:", time.time() - start)
    docs = retrieve(query, k=5)

    # 2. Rerank (LEVEL 2 upgrade)
    start = time.time()
    docs = rerank(query, docs)
    print("Rerank:", time.time() - start)


    # 3. Build context
    context = "\n\n".join([d.page_content for d in docs[:3]])

    # 4. Generate answer
    start = time.time()
    answer = generate_answer(context, query, history)
    print("LLM:", time.time() - start)

    return answer

"""
if __name__ == "__main__":
    history  = [] #memomry for history
    while True:
        q = input("\nAsk: ")
        answer = rag_pipeline(q,history)

        print("\n", answer)

        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": answer})
        history = history[-6:]
        """