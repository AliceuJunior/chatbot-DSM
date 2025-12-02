import os
import sys
import time
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# -----------------------------
# Configurações
# -----------------------------
DATA_DIR = Path(__file__).parent / 'data'
LLM_NAME = 'distilgpt2'
EMBED_MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
INDEX_PATH = Path(__file__).parent / 'faiss_index.bin'
META_PATH = Path(__file__).parent / 'chunks_meta.csv'
LOG_PATH = Path(__file__).parent / 'dialogo.jsonl'
DEVICE = 0 if os.environ.get('CUDA_VISIBLE_DEVICES') else -1

PROMPT_TEMPLATE = (
    "Você é um assistente de DSM. Responda usando apenas os contextos fornecidos. "
    "Se faltar informação, diga que não possui dados suficientes.\n\n"
    "Pergunta: {question}\n\n"
    "Contextos:\n{contexts}\n\n"
    "Resposta:"
)

# -----------------------------
# Utilidades
# -----------------------------

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """Chunking inteligente que mantém disciplinas completas juntas"""
    # Tenta dividir por blocos de disciplinas (começa com código tipo IES011)
    import re
    disc_pattern = r'([A-Z]{3}\d{3,4}\s*-\s*[^\n]+\n[^\n=]+)'
    matches = list(re.finditer(disc_pattern, text))
    
    if matches:
        chunks = []
        for match in matches:
            chunk = match.group(0).strip()
            if len(chunk) > 50:  # Evita chunks muito pequenos
                chunks.append(chunk)
        return chunks if chunks else [text]
    
    # Fallback para chunking tradicional
    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(text[start:end])
        if end == length:
            break
        start = end - overlap
    return chunks


def load_corpus() -> pd.DataFrame:
    rows = []
    if DATA_DIR.exists():
        for i, txt_file in enumerate(sorted(DATA_DIR.glob('*.txt'))):
            text = txt_file.read_text(encoding='utf-8', errors='ignore')
            rows.append({'id': i, 'title': txt_file.stem, 'text': text})
    else:
        example_text = (
            "Engenharia de Software aborda processos como Cascata e métodos Ágeis (Scrum, Kanban).\n"
            "Git é um sistema de controle de versão distribuído.\n"
            "Bancos de dados relacionais usam SQL para consultar dados.\n"
        )
        rows.append({'id': 0, 'title': 'DSM-Base', 'text': example_text})
    df = pd.DataFrame(rows)
    df['text'] = df['text'].str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    return df


def build_chunks_df(corpus_df: pd.DataFrame) -> pd.DataFrame:
    chunk_rows = []
    for _, row in corpus_df.iterrows():
        chunks = chunk_text(row['text'])
        for j, ch in enumerate(chunks):
            chunk_rows.append({
                'source_id': row['id'],
                'source_title': row['title'],
                'chunk_id': j,
                'text': ch
            })
    return pd.DataFrame(chunk_rows)


# -----------------------------
# Inicialização de Embeddings e Índice
# -----------------------------

def build_index(chunks_df: pd.DataFrame):
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embed_model.encode(chunks_df['text'].tolist(), convert_to_numpy=True, normalize_embeddings=True)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(INDEX_PATH))
    chunks_df.to_csv(META_PATH, index=False)
    return embed_model, index, embeddings


def load_index():
    index = faiss.read_index(str(INDEX_PATH))
    chunks_df = pd.read_csv(META_PATH)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return embed_model, index, chunks_df


# -----------------------------
# LLM Local
# -----------------------------

def load_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME)
    text_gen = pipeline('text-generation', model=model, tokenizer=tokenizer, device=DEVICE)
    return text_gen


# -----------------------------
# RAG: Recuperação e Resposta
# -----------------------------

def format_contexts(ctxs: List[Dict]) -> str:
    return "\n".join([f"- ({c['source_title']}#{c['chunk_id']}) {c['text']}" for c in ctxs])


def retrieve(query: str, embed_model: SentenceTransformer, index: faiss.Index, chunks_df: pd.DataFrame, k: int = 3) -> List[Dict]:
    q_emb = embed_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, idxs = index.search(q_emb, k)
    idxs = idxs[0]
    scores = scores[0]
    contexts = []
    used = set()
    for score, i in zip(scores, idxs):
        if i == -1:
            continue
        meta = chunks_df.iloc[int(i)]
        key = (meta['source_id'], meta['chunk_id'])
        if key in used:
            continue
        used.add(key)
        contexts.append({
            'score': float(score),
            'text': meta['text'],
            'source_title': meta['source_title'],
            'chunk_id': int(meta['chunk_id'])
        })
    return contexts


def answer(question: str, text_gen, embed_model, index, chunks_df, max_new_tokens: int = 150) -> str:
    import re
    q_lower = question.lower()
    
    # REGRA 1: Lista de disciplinas por semestre - BUSCA DIRETA NO ARQUIVO
    if any(word in q_lower for word in ['quais', 'liste', 'tem', 'terei', 'tem']) and 'semestre' in q_lower:
        # Identifica qual semestre
        semestre_map = {
            'primeiro': 'PRIMEIRO SEMESTRE', '1º': 'PRIMEIRO SEMESTRE', '1': 'PRIMEIRO SEMESTRE',
            'segundo': 'SEGUNDO SEMESTRE', '2º': 'SEGUNDO SEMESTRE', '2': 'SEGUNDO SEMESTRE',
            'terceiro': 'TERCEIRO SEMESTRE', '3º': 'TERCEIRO SEMESTRE', '3': 'TERCEIRO SEMESTRE',
            'quarto': 'QUARTO SEMESTRE', '4º': 'QUARTO SEMESTRE', '4': 'QUARTO SEMESTRE',
            'quinto': 'QUINTO SEMESTRE', '5º': 'QUINTO SEMESTRE', '5': 'QUINTO SEMESTRE',
            'sexto': 'SEXTO SEMESTRE', '6º': 'SEXTO SEMESTRE', '6': 'SEXTO SEMESTRE',
        }
        
        semestre_alvo = None
        for key, value in semestre_map.items():
            if key in q_lower:
                semestre_alvo = value
                break
        
        if semestre_alvo:
            try:
                with open('data/grade_curricular_dsm.txt', 'r', encoding='utf-8') as f:
                    content = f.read()
                
                # Extrai seção do semestre
                pattern = f'=== {semestre_alvo} ===(.*?)(?:===|$)'
                match = re.search(pattern, content, re.DOTALL)
                
                if match:
                    secao = match.group(1)
                    disc_pattern = r'^([A-Z]{3}\d{3,4})\s*-\s*(.+)$'
                    disciplinas = []
                    for line in secao.split('\n'):
                        line = line.strip()
                        m = re.match(disc_pattern, line)
                        if m:
                            disciplinas.append(f"• {m.group(1)} - {m.group(2)}")
                    
                    if disciplinas:
                        return "\n".join(disciplinas)
            except Exception as e:
                print(f"Erro: {e}")
        
        return "Não encontrei disciplinas para este semestre."
    
    # REGRA 2: Detalhes de disciplina específica (ex: "o que vou aprender em Design Digital")
    if any(word in q_lower for word in ['aprender', 'ensinad', 'sobre']) and 'semestre' not in q_lower:
        try:
            with open('data/grade_curricular_dsm.txt', 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extrai nome da disciplina da pergunta (remove palavras comuns)
            palavras_remover = ['o', 'que', 'vou', 'aprender', 'em', 'sobre', 'da', 'de', 'a', 'na', 'no', 'do', '?', ',', '.']
            palavras = [p.strip('?,.:;!') for p in question.lower().split() if p.strip('?,.:;!') not in palavras_remover]
            
            if palavras:
                # Busca por cada palavra-chave no arquivo
                linhas = content.split('\n')
                for i, linha in enumerate(linhas):
                    # Verifica se é uma linha de título de disciplina
                    if re.match(r'^[A-Z]{3}\d{3,4}\s*-', linha):
                        # Verifica se alguma palavra da pergunta está no nome da disciplina
                        nome_disciplina = linha.split(' - ', 1)[1].lower() if ' - ' in linha else ''
                        match = False
                        for palavra in palavras:
                            if len(palavra) >= 3 and palavra in nome_disciplina:
                                match = True
                                break
                        
                        if match and i + 1 < len(linhas):
                            # Retorna o título + descrição
                            titulo = linha.strip()
                            descricao = linhas[i + 1].strip()
                            if descricao and not descricao.startswith('==='):
                                return f"{titulo}\n\n{descricao}"
        except Exception as e:
            print(f"Erro: {e}")
    
    # REGRA 3: "o que vou aprender no X semestre?" - Lista disciplinas com descrições resumidas
    if 'aprender' in q_lower and 'semestre' in q_lower:
        semestre_map = {
            'primeiro': 'PRIMEIRO SEMESTRE', '1º': 'PRIMEIRO SEMESTRE', '1': 'PRIMEIRO SEMESTRE',
            'segundo': 'SEGUNDO SEMESTRE', '2º': 'SEGUNDO SEMESTRE', '2': 'SEGUNDO SEMESTRE',
            'terceiro': 'TERCEIRO SEMESTRE', '3º': 'TERCEIRO SEMESTRE', '3': 'TERCEIRO SEMESTRE',
            'quarto': 'QUARTO SEMESTRE', '4º': 'QUARTO SEMESTRE', '4': 'QUARTO SEMESTRE',
            'quinto': 'QUINTO SEMESTRE', '5º': 'QUINTO SEMESTRE', '5': 'QUINTO SEMESTRE',
            'sexto': 'SEXTO SEMESTRE', '6º': 'SEXTO SEMESTRE', '6': 'SEXTO SEMESTRE',
        }
        
        semestre_alvo = None
        for key, value in semestre_map.items():
            if key in q_lower:
                semestre_alvo = value
                break
        
        if semestre_alvo:
            try:
                with open('data/grade_curricular_dsm.txt', 'r', encoding='utf-8') as f:
                    content = f.read()
                
                pattern = f'=== {semestre_alvo} ===(.*?)(?:===|$)'
                match = re.search(pattern, content, re.DOTALL)
                
                if match:
                    secao = match.group(1)
                    linhas = secao.split('\n')
                    resposta = []
                    i = 0
                    while i < len(linhas):
                        linha = linhas[i].strip()
                        # Detecta linha de disciplina (código - nome)
                        m = re.match(r'^([A-Z]{3}\d{3,4})\s*-\s*(.+)$', linha)
                        if m:
                            codigo = m.group(1)
                            nome = m.group(2)
                            # Pega descrição (próxima linha)
                            if i + 1 < len(linhas):
                                desc = linhas[i + 1].strip()
                                if desc and not desc.startswith('==='):
                                    resposta.append(f"• {nome}: {desc[:80]}...")
                        i += 1
                    
                    if resposta:
                        return "\n\n".join(resposta)
            except Exception as e:
                print(f"Erro: {e}")
    
    # REGRA 4: Perguntas sobre competências, áreas ou informações gerais do curso
    if any(palavra in q_lower for palavra in ['competências', 'competencia', 'apto', 'egresso', 'áreas', 'area']):
        try:
            with open('data/grade_curricular_dsm.txt', 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Busca por competências
            if 'competências' in q_lower or 'competencia' in q_lower or 'apto' in q_lower or 'egresso' in q_lower:
                pattern = r'=== COMPETÊNCIAS DESENVOLVIDAS ===(.*?)(?:===|$)'
                match = re.search(pattern, content, re.DOTALL)
                if match:
                    secao = match.group(1)
                    linhas = [linha.strip() for linha in secao.split('\n') if linha.strip() and linha.strip().startswith('-')]
                    if linhas:
                        resposta = "O egresso do curso DSM estará apto a:\n\n"
                        for linha in linhas:
                            resposta += f"  {linha}\n"
                        return resposta.strip()
            
            # Busca por áreas
            if 'áreas' in q_lower or 'area' in q_lower:
                pattern = r'=== ÁREAS DE CONHECIMENTO DO CURSO ===(.*?)(?:===|$)'
                match = re.search(pattern, content, re.DOTALL)
                if match:
                    secao = match.group(1)
                    linhas = [linha.strip() for linha in secao.split('\n') if linha.strip() and linha.strip().startswith('-')]
                    if linhas:
                        resposta = "O curso abrange as seguintes áreas:\n\n"
                        for linha in linhas:
                            resposta += f"  {linha}\n"
                        return resposta.strip()
        except Exception as e:
            print(f"Erro: {e}")
    
    # REGRA 5: "em qual semestre vou aprender X?" - Identifica o semestre de uma disciplina
    if any(palavra in q_lower for palavra in ['qual semestre', 'que semestre', 'quando']) and any(palavra in q_lower for palavra in ['aprender', 'cursar', 'ter', 'vou']):
        try:
            with open('data/grade_curricular_dsm.txt', 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Extrai nome da disciplina da pergunta
            palavras_remover = ['em', 'qual', 'que', 'semestre', 'vou', 'aprender', 'cursar', 'ter', 'a', 'o', 'da', 'de', 'do', 'na', 'no', '?', ',', '.', 'quando']
            palavras = [p.strip('?,.:;!') for p in question.lower().split() if p.strip('?,.:;!') not in palavras_remover]
            
            if palavras:
                # Procura a disciplina em cada semestre
                semestres = ['PRIMEIRO SEMESTRE', 'SEGUNDO SEMESTRE', 'TERCEIRO SEMESTRE', 'QUARTO SEMESTRE', 'QUINTO SEMESTRE', 'SEXTO SEMESTRE']
                
                for semestre in semestres:
                    pattern = f'=== {semestre} ===(.*?)(?:===|$)'
                    match = re.search(pattern, content, re.DOTALL)
                    
                    if match:
                        secao = match.group(1)
                        linhas = secao.split('\n')
                        
                        for i, linha in enumerate(linhas):
                            if re.match(r'^[A-Z]{3}\d{3,4}\s*-', linha):
                                nome_disciplina = linha.split(' - ', 1)[1].lower() if ' - ' in linha else ''
                                # Verifica se alguma palavra da pergunta está no nome
                                for palavra in palavras:
                                    if len(palavra) >= 3 and palavra in nome_disciplina:
                                        # Encontrou a disciplina!
                                        titulo = linha.strip()
                                        semestre_nome = semestre.lower().replace(' semestre', '')
                                        return f"{titulo}\n\nEsta disciplina é oferecida no {semestre_nome} semestre do curso."
        except Exception as e:
            print(f"Erro: {e}")
    
    # FALLBACK: Usa RAG genérico
    ctxs = retrieve(question, embed_model, index, chunks_df, k=3)
    if ctxs:
        best_context = ctxs[0]['text']
        sentences = best_context.split('.')
        return '. '.join(sentences[:3]).strip() + '.'
    
    return "Não encontrei informações sobre isso na base de conhecimento."


# -----------------------------
# CLI
# -----------------------------

def main():
    print("[RAG DSM] Inicializando...")
    corpus_df = load_corpus()
    if not INDEX_PATH.exists() or not META_PATH.exists():
        print("Construindo índice FAISS pela primeira vez...")
        chunks_df = build_chunks_df(corpus_df)
        embed_model, index, _ = build_index(chunks_df)
    else:
        print("Carregando índice FAISS existente...")
        embed_model, index, chunks_df = load_index()

    text_gen = load_llm()

    print("\nPronto! Digite suas perguntas (ou 'sair' para terminar).\n")
    LOG_PATH.write_text('', encoding='utf-8')  # limpa log
    while True:
        try:
            q = input('Você: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nEncerrando...')
            break
        if q.lower() == 'sair':
            print('Chatbot: Até a próxima!')
            break
        resp = answer(q, text_gen, embed_model, index, chunks_df)
        print(f"Chatbot: {resp}\n" + '-'*60)
        entry = {'ts': time.time(), 'question': q, 'answer': resp}
        with LOG_PATH.open('a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
