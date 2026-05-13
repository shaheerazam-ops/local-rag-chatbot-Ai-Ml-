import ollama

def generate_answer(context, query, history):

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant. Use the provided context. If the answer is partially present, try to infer carefully. If completely unrelated, say 'I don't know'."
        }
    ]

    # 🧠 add past conversation
    messages.extend(history)

    # 📚 add current query + context
    messages.append({
        "role": "user",
        "content": f"""
Context:
{context}

Question:
{query}
"""
    })

    response = ollama.chat(
        model="phi3",
        messages=messages
    )

    return response["message"]["content"]