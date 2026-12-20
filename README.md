# AI-Based Legal Assistant

A RAG-based legal assistant that answers questions from the Consumer Protection Act, 2019 with page-level citations.

## How it works
PDF -> chunking -> embeddings (all-MiniLM-L6-v2) -> FAISS vector store -> retrieval -> Gemini -> grounded answer with page citations

## Features
- Answers only from the source document; says "I could not find this in the provided documents" for out-of-scope questions
- Page citations with every answer
- Expands retrieved chunks to adjacent pages so multi-page clauses are not cut off

## Tech stack
Python, LangChain, FAISS, sentence-transformers, Google Gemini API, Google Colab

## How to run
1. Open `AI_Legal_Assistant.ipynb` in Google Colab
2. Add your Gemini API key to Colab Secrets as `GOOGLE_API_KEY`
3. Run the cells in order and upload `A2019-35.pdf` when asked

## Limitations
- Only the Consumer Protection Act, 2019 is indexed
- Answers depend on question wording; definition-style questions for terms the Act does not define may return "not found"
- Legal information tool, not legal advice

## Team
- Subhiksha
- Varshni
- Susithra
