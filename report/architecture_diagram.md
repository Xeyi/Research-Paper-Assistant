# Architecture Diagram

```mermaid
flowchart LR
    A[PDF Upload] --> B[PDF Text Extraction]
    B --> C[Chunking]
    C --> D[Retrieval Index]
    E[User Query] --> F[Retriever]
    D --> F
    F --> G[Evidence Chunks]
    G --> H[Answer Generator]
    H --> I[UI/CLI Output]
```
