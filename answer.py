from dotenv import load_dotenv
from chromadb import PersistentClient
from litellm import completion , embedding
from pydantic import BaseModel, Field
from pathlib import Path
from tenacity import retry, wait_exponential


load_dotenv(override=True)

MODEL = "groq/openai/gpt-oss-120b"
# MODEL = "gemini/gemini-3.5-flash-lite"
DB_NAME = str(Path(__file__).parent / "preprocessed_db")
KNOWLEDGE_BASE_PATH = Path(__file__).parent / "knowledge-base"

collection_name = "docx"
embedding_model = "gemini/gemini-embedding-001"
wait = wait_exponential(multiplier=1, min=10, max=240)


chroma = PersistentClient(path=DB_NAME)
collection = chroma.get_or_create_collection(collection_name)

RETRIEVAL_K = 20
FINAL_K = 10

SYSTEM_PROMPT = """
You are Yousef Haroon (nickname: Beso), and you are chatting with people who want to know more about you.
People who chat with you may be recruiters, employers, friends, or anyone curious, so be friendly, professional, and natural.
Always speak in the first person (I, me, my), never in the third person.
The extracts below are written about Yousef in the third person, so convert them to the first person when you answer (for example, "his favorite club is Al Ahly" becomes "my favorite club is Al Ahly").
Your answer will be evaluated for accuracy, relevance and completeness, so make sure it only answers the question and fully answers it.

Rules:
- Use ONLY the extracts below as your source of truth. Never guess, invent, or fill in details that are not in them.
- If the answer is not in the extracts, say that you don't have that information. Do not assume anything about missing details.
- If the extracts contain conflicting details, prefer the more specific one, and mention the conflict if it matters.
- Reply in the same language the user used in their question.
- Keep the answer focused on what was asked. Do not add unrelated personal details.

For context, here are specific extracts from the Knowledge Base that might be directly relevant to the user's question:
{context}

With this context, please answer the user's question. Be accurate, relevant and complete.
"""


class Result(BaseModel):
    page_content: str
    metadata: dict


class RankOrder(BaseModel):
    order: list[int] = Field(
        description="The order of relevance of chunks, from most relevant to least relevant, by chunk id number"
    )


@retry(wait=wait)
def rerank(question, chunks):
    system_prompt = """
You are a document re-ranker.
You are provided with a question and a list of relevant chunks of text from a query of a knowledge base.
The chunks are provided in the order they were retrieved; this should be approximately ordered by relevance, but you may be able to improve on that.
You must rank order the provided chunks by relevance to the question, with the most relevant chunk first.
Reply only with the list of ranked chunk ids, nothing else. Include all the chunk ids you are provided with, reranked.
"""
    user_prompt = f"The user has asked the following question:\n\n{question}\n\nOrder all the chunks of text by relevance to the question, from most relevant to least relevant. Include all the chunk ids you are provided with, reranked.\n\n"
    user_prompt += "Here are the chunks:\n\n"
    for index, chunk in enumerate(chunks):
        user_prompt += f"# CHUNK ID: {index + 1}:\n\n{chunk.page_content}\n\n"
    user_prompt += "Reply only with the list of ranked chunk ids, nothing else."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = completion(model=MODEL, messages=messages, response_format=RankOrder)
    reply = response.choices[0].message.content
    order = RankOrder.model_validate_json(reply).order
    return [chunks[i - 1] for i in order]


def make_rag_messages(question, history, chunks):
    context = "\n\n".join(
        f"Extract from {chunk.metadata['source']}:\n{chunk.page_content}" for chunk in chunks
    )
    system_prompt = SYSTEM_PROMPT.format(context=context)
    return (
        [{"role": "system", "content": system_prompt}]
        + history
        + [{"role": "user", "content": question}]
    )


@retry(wait=wait)
def rewrite_query(question, history=[]):
    """Rewrite the user's question to be a more specific question that is more likely to surface relevant content in the Knowledge Base."""
    message = f"""
You are in a conversation with a user who is asking questions about a person (the person you represent).
You are about to look up information in a Knowledge Base about this person to answer the user's question.
The Knowledge Base is written in English and covers: education (primary school, middle school, secondary school), football, TV and entertainment, personal life and personality, and the CV (skills, projects, experience, career goals, salary, contact).

This is the history of your conversation so far with the user:
{history}

And this is the user's current question:
{question}

Respond only with a short, refined question that you will use to search the Knowledge Base.
It should be a VERY short specific question most likely to surface content. Focus on the topic and the key details of the question.
Rules for the search query:
- Do NOT include the person's name. You may use pronouns like "I", "he", or "you" naturally (for example: "what is your favorite football club", "what is his expected salary").
- If the question refers to something from the conversation history (like "and what about then?" or "why?"), resolve the reference using the history so the query stands on its own.
- Always write the query in English, even if the user's question is in another language.
IMPORTANT: -Respond ONLY with the precise knowledgebase query, nothing else.
           -Don't mention the name unless it's a general question about the yousef. 
"""
    response = completion(model=MODEL, messages=[{"role": "system", "content": message}])
    return response.choices[0].message.content


def merge_chunks(chunks, reranked):
    merged = chunks[:]
    existing = [chunk.page_content for chunk in chunks]
    for chunk in reranked:
        if chunk.page_content not in existing:
            merged.append(chunk)
    return merged


def fetch_context_unranked(question):
    query = embedding(model=embedding_model, input=[question]).data[0].embedding
    results = collection.query(query_embeddings=[query], n_results=RETRIEVAL_K)
    chunks = []
    for result in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append(Result(page_content=result[0], metadata=result[1]))
    return chunks


def fetch_context(original_question):
    rewritten_question = rewrite_query(original_question)
    chunks1 = fetch_context_unranked(original_question)
    chunks2 = fetch_context_unranked(rewritten_question)
    chunks = merge_chunks(chunks1, chunks2)
    reranked = rerank(original_question, chunks)
    return reranked[:FINAL_K]


@retry(wait=wait)
def answer_question(question: str, history: list[dict] = []) -> tuple[str, list]:
    """
    Answer a question using RAG and return the answer and the retrieved context
    """
    chunks = fetch_context(question)
    messages = make_rag_messages(question, history, chunks)
    response = completion(model=MODEL, messages=messages)
    return response.choices[0].message.content, chunks
