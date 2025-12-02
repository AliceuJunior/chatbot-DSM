# Chatbot RAG para DSM

Assistente conversacional com RAG (Retrieval-Augmented Generation) para responder perguntas sobre temas do curso de DSM, usando um LLM local gratuito e busca vetorial com FAISS.

## Estrutura do Projeto

```
P3/
├── rag_chatbot.py          # Script principal (CLI)
├── chatbot_rag.ipynb       # Notebook Jupyter (alternativa)
├── requirements.txt        # Dependências do projeto
├── data/                   # Pasta para arquivos .txt do corpus DSM (opcional)
├── venv/                   # Ambiente virtual Python
├── faiss_index.bin         # Índice FAISS (gerado automaticamente)
├── chunks_meta.csv         # Metadados dos chunks (gerado automaticamente)
├── dialogo.jsonl           # Log das conversas
├── DOCUMENTACAO.html       # Documentação do projeto
└── README.md               # Este arquivo
```

## Instalação e Configuração

### 1. Ativar o ambiente virtual

```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Instalar dependências (se ainda não instaladas)

```powershell
pip install transformers sentence-transformers faiss-cpu torch pandas numpy
```

### 3. (Opcional) Adicionar textos do curso

Crie uma pasta `data` e adicione arquivos `.txt` com conteúdo sobre DSM:

```powershell
New-Item -ItemType Directory -Path "data" -ErrorAction Ignore
# Adicione seus arquivos .txt dentro de data/
```

Se não adicionar arquivos, o sistema usará um corpus de exemplo básico.

## Como Usar

### Executar o chatbot via terminal

```powershell
python rag_chatbot.py
```

O script irá:
1. Carregar ou criar o corpus DSM
2. Construir o índice FAISS (apenas na primeira execução)
3. Carregar o modelo de linguagem local (`distilgpt2`)
4. Iniciar um loop interativo

Digite suas perguntas e pressione Enter. Digite `sair` para encerrar.

## Arquivos Gerados

- **faiss_index.bin**: Índice vetorial para busca rápida (reutilizado entre execuções)
- **chunks_meta.csv**: Metadados dos chunks de texto indexados
- **dialogo.jsonl**: Log de todas as interações (1 linha JSON por turno)
- **DOCUMENTACAO.html**: Relatório explicativo gerado automaticamente

## Melhorando as Respostas

1. **Adicione mais conteúdo**: Coloque arquivos `.txt` na pasta `data/` com material do curso
2. **Reconstrua o índice**: Delete `faiss_index.bin` e `chunks_meta.csv`, depois execute novamente
3. **Modelo melhor**: Edite `rag_chatbot.py` e troque `distilgpt2` por um modelo maior (ex: `gpt2`, `TinyLlama`)

## Tecnologias Utilizadas

- **LLM Local**: `distilgpt2` via Transformers (Hugging Face)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Busca Vetorial**: FAISS (IndexFlatIP)
- **Frameworks**: PyTorch, Pandas, NumPy

## Limitações

- O modelo `distilgpt2` é pequeno; respostas podem ser menos coerentes
- Sem memória de contexto entre turnos
- Qualidade depende do corpus fornecido

**Não envie arquivos compactados (.zip/.rar).**
