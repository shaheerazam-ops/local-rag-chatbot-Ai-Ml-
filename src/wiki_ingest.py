import wikipedia
from langchain_core.documents import Document

def load_wiki_topics(topics):
    docs = []

    for topic in topics:
        try:
            page = wikipedia.page(topic, auto_suggest=False)
            docs.append(Document(page_content=page.content, metadata={"source": topic}))
            print(f"✅ Loaded: {topic}")

        except wikipedia.exceptions.DisambiguationError as e:
            try:
                # pick first valid option
                page = wikipedia.page(e.options[0], auto_suggest=False)
                docs.append(Document(page_content=page.content, metadata={"source": e.options[0]}))
                print(f"⚡ Resolved ambiguity: {topic} → {e.options[0]}")
            except:
                print(f"❌ Failed after disambiguation: {topic}")

        except Exception:
            print(f"❌ Failed: {topic}")

    return docs