# hr-chatbot
A full-stack HR chatbot powered by fine-tuned LLaMA (QLoRA), ChromaDB RAG, FastAPI, and Streamlit with DeepEval evaluation.
🤖 HR Chatbot — AI-Powered Human Resources Assistant

A production-ready, full-stack HR chatbot that answers employee questions
about company policies, leave, benefits, onboarding, and compliance.

Built with:
- LLaMA 3.2 (fine-tuned with QLoRA on HR domain data)
- ChromaDB for Retrieval-Augmented Generation (RAG)
- FastAPI REST backend
- Streamlit conversational frontend
- DeepEval for LLM response evaluation

Features:
- Upload HR policy documents (PDF, TXT, Markdown) and chat with them
- Semantic search over company documents using ChromaDB vector store
- Fine-tune LLaMA on your own HR Q&A dataset using QLoRA (4-bit quantization)
- Evaluate response quality using 5 DeepEval metrics:
  Answer Relevancy, Faithfulness, Contextual Precision,
  Contextual Recall, and Hallucination
- Session memory to maintain multi-turn conversation context
- Docker Compose support for easy deployment

Tech Stack:
- Backend:  FastAPI, LLaMA 3.2, HuggingFace Transformers, PEFT, ChromaDB
- Frontend: Streamlit
- Training: QLoRA, BitsAndBytes, TRL, SFTTrainer
- Evaluation: DeepEval, GPT-4o-mini as judge model
- Infra:    Docker, Docker Compose
