import os
import io
import json
import re
import uuid
import base64
from typing import List, Dict, Any, Optional

import streamlit as st
from pydantic import BaseModel, Field, ValidationError

# --- NLP / IR ---
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from rank_bm25 import BM25Okapi

# --- PDF / DOCX / PDF Export ---
import pdfplumber
from pypdf import PdfReader
from docx import Document
from docx.shared import Pt
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4

# --- HTTP / LLM ---
import httpx

# =========================
# Config & Secrets
# =========================
st.set_page_config(page_title="DR.M — Petições com RAG (JSON)", layout="wide")

# Provider & Models
DEFAULT_PROVIDER = st.secrets.get("LLM_PROVIDER", os.getenv("LLM_PROVIDER", "sabia")).lower()
OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY", ""))
SABIA_API_KEY = st.secrets.get("SABIA_API_KEY", os.getenv("SABIA_API_KEY", ""))
SABIA_BASE_URL = st.secrets.get("SABIA_BASE_URL", os.getenv("SABIA_BASE_URL", ""))

MODEL_GPT = st.secrets.get("MODEL_GPT", os.getenv("MODEL_GPT", "gpt-4o-mini"))
MODEL_SABIA = st.secrets.get("MODEL_SABIA", os.getenv("MODEL_SABIA", "sabia-3.1"))

EMBEDDING_MODEL = st.secrets.get(
    "EMBEDDING_MODEL",
    os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
)

# RAG params
CHUNK_SIZE = int(st.secrets.get("CHUNK_SIZE", os.getenv("CHUNK_SIZE", 1100)))
CHUNK_OVERLAP = int(st.secrets.get("CHUNK_OVERLAP", os.getenv("CHUNK_OVERLAP", 200)))
TOP_K = int(st.secrets.get("TOP_K", os.getenv("TOP_K", 6)))
USE_BM25 = (str(st.secrets.get("USE_BM25", os.getenv("USE_BM25", "true"))).lower() == "true")

# =========================
# Novos modelos de dados (JSON estruturado)
# =========================
class CaseParty(BaseModel):
    role: str                       # "plaintiff" ou "defendant"
    name: str
    person_type: str                # "PF" ou "PJ"
    id: Optional[str] = None        # CPF/CNPJ
    address: Optional[str] = None
    emails: Optional[List[str]] = None

class Claim(BaseModel):
    title: str
    type: str
    details: Optional[str] = None

class CaseValue(BaseModel):
    currency: str
    value: float

class CaseData(BaseModel):
    forum: str
    parties: List[CaseParty]
    facts_summary: str
    claims: List[Claim]
    case_value: Optional[CaseValue] = None
    urgency: bool = False

class AgentConfig(BaseModel):
    temperature: float = 0.4

class Agents(BaseModel):
    writer: AgentConfig
    reviewer_merit: AgentConfig
    reviewer_proc: AgentConfig
    reviewer_format: AgentConfig

class Attachment(BaseModel):
    filename: str
    content: str        # PDF em base64

class StructuredInput(BaseModel):
    case_data: CaseData
    agents: Agents
    attachments: List[Attachment] = []

# =========================
# Utils
# =========================
def clean_json_string(s: str) -> str:
    """
    Remove caracteres invisíveis e normaliza a string para evitar erros de JSON.
    """
    if not s:
        return ""
    # Substitui Non-breaking space (\xa0) por espaço simples
    s = s.replace("\u00a0", " ").replace(" ", " ")
    # Substitui aspas curvas por retas
    s = s.replace("“", '"').replace("”", '"')
    # Remove zero-width space e outros controles
    s = s.replace("\u200b", "")
    return s.strip()

def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace("\x00", "")).strip()

def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(len(words), start + size)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks

def read_pdf_text(file_bytes: bytes) -> str:
    # 1) pypdf
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        txt = "\n".join((page.extract_text() or "") for page in reader.pages)
        txt = normalize_text(txt)
        if txt:
            return txt
    except Exception:
        pass

    # 2) pdfplumber
    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            txt = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
        txt = normalize_text(txt)
        if txt:
            return txt
    except Exception:
        pass

    # 3) Sem OCR no Cloud por padrão
    return ""

# =========================
# VectorIndex (FAISS + BM25)
# =========================
class VectorIndex:
    def __init__(self, embedder_name: str):
        self.model = SentenceTransformer(embedder_name)
        self.index = None
        self.doc_meta: List[Dict[str, Any]] = []
        self.emb_dim = self.model.get_sentence_embedding_dimension()
        self.bm25 = None

    def _build_bm25(self):
        tokenized = [m["text"].lower().split() for m in self.doc_meta]
        self.bm25 = BM25Okapi(tokenized)

    def add(self, texts: List[str], metas: List[Dict[str, Any]]):
        embs = self.model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.emb_dim)
        self.index.add(embs)
        self.doc_meta.extend(metas)
        if USE_BM25:
            self._build_bm25()
        # reindexa idx
        for i, m in enumerate(self.doc_meta):
            m["idx"] = i

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not self.doc_meta or self.index is None:
            return []
        q = self.model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        D, I = self.index.search(q, min(top_k, len(self.doc_meta)))
        vec_res = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx < 0:
                continue
            meta = dict(self.doc_meta[idx])
            meta["score_vec"] = float(score)
            vec_res.append(meta)

        if USE_BM25 and self.bm25 is not None:
            bm = self.bm25.get_scores(query.lower().split())
            bmin, bmax = float(np.min(bm)), float(np.max(bm))
            denom = (bmax - bmin) or 1.0
            bm_norm = (bm - bmin) / denom
            fused = {}
            for r in vec_res:
                idx = r["idx"]
                r["score_fused"] = 0.5 * r["score_vec"] + 0.5 * float(bm_norm[idx])
                fused[idx] = r
            for idx in np.argsort(-bm_norm)[:top_k].tolist():
                if idx not in fused and idx < len(self.doc_meta):
                    r = dict(self.doc_meta[idx])
                    r["score_vec"] = 0.0
                    r["score_fused"] = float(bm_norm[idx])
                    fused[idx] = r
            return sorted(
                fused.values(), key=lambda x: x["score_fused"], reverse=True
            )[:top_k]
        return vec_res[:top_k]

# =========================
# LLM Providers
# =========================
class LLMMessage(BaseModel):
    role: str
    content: str

def sabia_chat(messages: List[LLMMessage], model: str, temperature: float, max_tokens: int) -> str:
    base = (SABIA_BASE_URL or "").strip()
    key = (SABIA_API_KEY or "").strip()
    if not base.startswith("http"):
        base = "https://" + base
    if not base or not key:
        raise RuntimeError(
            "Configure SABIA_BASE_URL e SABIA_API_KEY em st.secrets ou variáveis de ambiente."
        )
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [m.model_dump() for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    with httpx.Client(timeout=120) as c:
        r = c.post(base, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return json.dumps(data, ensure_ascii=False)

def openai_chat(messages: List[LLMMessage], model: str, temperature: float, max_tokens: int) -> str:
    key = (OPENAI_API_KEY or "").strip()
    if not key:
        raise RuntimeError("Configure OPENAI_API_KEY em st.secrets ou variável de ambiente.")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [m.model_dump() for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    url = "https://api.openai.com/v1/chat/completions"
    with httpx.Client(timeout=120) as c:
        r = c.post(url, headers=headers, json=payload)
        r.raise_for_status()
        data = r.json()
    return data["choices"][0]["message"]["content"]

def llm_chat(provider: str, messages: List[LLMMessage], temperature: float, max_tokens: int) -> str:
    if provider == "gpt":
        return openai_chat(messages, MODEL_GPT, temperature, max_tokens)
    return sabia_chat(messages, MODEL_SABIA, temperature, max_tokens)

# =========================
# Prompts
# =========================
PROMPT_WRITER = """Você é um advogado sênior brasileiro. Redija uma PETIÇÃO completa e objetiva, com as seções:
1) Endereçamento
2) Qualificação das partes
3) Dos fatos
4) Do direito (fundamentos jurídicos)
5) Dos pedidos (numeração)
6) Valor da causa
7) Requerimentos finais (citação/justiça gratuita/tutela/antecipação, se aplicável)
8) Rol de documentos anexos

Regras:
- Linguagem técnica clara e respeitosa.
- Utilize as **fontes recuperadas** quando pertinentes e cite-as no formato [Fonte: <doc> <chunk_id>] ao final do parágrafo correspondente.
- Não invente fatos. Baseie-se apenas no resumo do caso, nos pedidos e nos trechos recuperados.
- Se houver urgência, inclua seção de tutela de urgência.
"""

PROMPT_REVIEW_MERIT = """Você é um revisor jurídico focado em MÉRITO. Avalie criticamente a minuta abaixo.
Responda em JSON com:
{
 "issues": ["..."],
 "suggested_fixes": ["..."],
 "quality_notes": {"clareza":0-10,"aderencia":0-10,"riscos":"..."}
}
Seja específico. Aponte fundamentos legais, súmulas e precedentes aplicáveis. Não reescreva a peça inteira.
"""

PROMPT_REVIEW_PROC = """Você é um revisor jurídico focado em PROCEDIMENTO/FORMALIDADES. Verifique:
- Endereçamento adequado (foro/competência)
- Qualificação das partes
- Estrutura (fatos, direito, pedidos)
- Pedidos compatíveis (citação, tutela, justiça gratuita, provas)
- Valor da causa
- Lista de anexos
Responda em JSON com:
{
 "issues": ["..."],
 "suggested_fixes": ["..."],
 "quality_notes": {"conformidade":0-10,"riscos_processuais":"..."}
}
"""

PROMPT_REVIEW_FORMAT = """Você é um revisor de FORMATAÇÃO. Ajuste a minuta para:
- Cabeçalhos/seções bem definidas
- Parágrafos com espaçamento adequado
- Numeração e alinhamento dos pedidos
- Preservar citações [Fonte: <doc> <chunk_id>]
- Português jurídico claro e padronizado
Responda com o **texto final formatado**, sem comentários.
"""

# =========================
# UI — Sidebar
# =========================
st.sidebar.title("Configurações")
provider = st.sidebar.selectbox(
    "Provider", ["sabia", "gpt"], index=0 if DEFAULT_PROVIDER == "sabia" else 1
)
st.sidebar.caption("Chaves devem estar em st.secrets ou variáveis de ambiente.")

with st.sidebar.expander("Parâmetros do RAG", expanded=False):
    top_k = st.slider("TOP_K (RAG)", 1, 12, int(TOP_K), 1)

# =========================
# UI — Entrada JSON
# =========================
st.header("DR.M — Petições com RAG (entrada JSON estruturada)")
st.markdown("Cole abaixo o JSON estruturado'.")

example_json = """{
  "case_data": {
    "forum": "Comarca de São Paulo - Foro Central Cível",
    "parties": [
      {
        "role": "plaintiff",
        "name": "João da Silva",
        "person_type": "PF",
        "id": "123.456.789-00",
        "address": "Rua das Flores, 123, Bairro Jardim, São Paulo/SP",
        "emails": ["joao.silva@email.com"]
      },
      {
        "role": "plaintiff",
        "name": "Maria Souza",
        "person_type": "PF",
        "id": "987.654.321-00",
        "address": "Av. Paulista, 456, Bela Vista, São Paulo/SP",
        "emails": ["maria.souza@email.com"]
      },
      {
        "role": "defendant",
        "name": "Banco Financeiro S/A",
        "person_type": "PJ",
        "id": "12.345.678/0001-99",
        "address": "Av. das Nações, 1000, Centro, São Paulo/SP",
        "emails": ["contato@bancofinanceiro.com.br", "juridico@bancofinanceiro.com.br"]
      }
    ],
    "facts_summary": "Os autores foram indevidamente cobrados por um empréstimo não contratado junto ao banco réu, resultando em restrição indevida nos órgãos de crédito e abalo moral.",
    "claims": [
      {
        "title": "Indenização por Danos Morais",
        "type": "danos_morais",
        "details": "Os autores sofreram constrangimento e abalo de crédito em razão da inscrição indevida de seus nomes nos órgãos de proteção ao crédito, requerendo indenização de R$ 10.000,00 para cada autor."
      },
      {
        "title": "Declaração de Inexistência de Débito",
        "type": "declaratoria",
        "details": "Requer-se que seja declarada a inexistência do contrato de empréstimo e, por consequência, do débito cobrado pelo banco réu."
      },
      {
        "title": "Tutela de Urgência",
        "type": "obrigacao_de_fazer",
        "details": "Solicita-se, liminarmente, a exclusão imediata dos nomes dos autores dos cadastros de inadimplentes, até decisão final do processo."
      }
    ],
    "case_value": {
      "currency": "BRL",
      "value": 20000
    },
    "urgency": true
  },
  "agents": {
    "writer": {
      "temperature": 0.7
    },
    "reviewer_merit": {
      "temperature": 0.6
    },
    "reviewer_proc": {
      "temperature": 0.5
    },
    "reviewer_format": {
      "temperature": 0.4
    }
  },
  "attachments": []
}"""

json_input = st.text_area(
    "JSON do caso",
    value=example_json,
    height=500
)

go = st.button("Gerar Petição a partir do JSON")

# =========================
# Execução
# =========================
if go:
    # 1) Limpeza e Parse do JSON
    try:
        # Tenta limpar o JSON antes de validar (remove \xa0 e aspas curvas)
        cleaned_input = clean_json_string(json_input)
        structured = StructuredInput.model_validate_json(cleaned_input)
    
    except json.JSONDecodeError as e:
        st.error(f"Erro de Sintaxe no JSON: {e}")
        st.warning("Verifique se não há vírgulas extras no final de listas ou chaves sem aspas.")
        st.stop()
    except ValidationError as e:
        st.error("JSON inválido (campos faltando ou tipo incorreto).")
        st.code(e.json(), language="json")
        st.stop()
    except Exception as e:
        st.error(f"Erro inesperado ao analisar JSON: {e}")
        st.stop()

    case = structured.case_data
    agents = structured.agents
    attachments = structured.attachments

    t_writer = agents.writer.temperature
    t_merit = agents.reviewer_merit.temperature
    t_proc = agents.reviewer_proc.temperature
    t_format = agents.reviewer_format.temperature

    with st.spinner("Processando..."):
        # 2) Ingestão → Index (RAG) a partir de attachments base64
        vindex = VectorIndex(EMBEDDING_MODEL)
        all_passages: List[Dict[str, Any]] = []
        anexos_nomes: List[str] = []

        if attachments:
            for att in attachments:
                try:
                    b = base64.b64decode(att.content)
                except Exception:
                    st.warning(f"Falha ao decodificar base64 de: {att.filename}")
                    continue

                txt = read_pdf_text(b)
                if not txt:
                    st.warning(f"Sem texto extraído de: {att.filename} (OCR não habilitado).")
                    continue

                chunks = chunk_text(txt, CHUNK_SIZE, CHUNK_OVERLAP)
                metas = []
                for i, ch in enumerate(chunks):
                    metas.append({
                        "doc_path": att.filename,
                        "chunk_id": f"{att.filename}#chunk={i}",
                        "text": ch,
                        "idx": len(vindex.doc_meta) + i
                    })
                vindex.add([m["text"] for m in metas], metas)
                all_passages.extend(metas)
                anexos_nomes.append(att.filename)
        else:
            st.info("Nenhum attachment enviado — a peça será gerada sem citações a documentos anexos.")

        # 3) Query para RAG
        claims_texts = []
        for c in case.claims:
            base = c.title
            if c.details:
                base += f": {c.details}"
            claims_texts.append(normalize_text(base))

        query = case.facts_summary + " " + " ".join(claims_texts)
        passages = vindex.search(query, top_k=top_k) if vindex.doc_meta else []

        # 4) Montagem do RESUMO textual
        plaintiffs = [p for p in case.parties if p.role.lower() == "plaintiff"]
        defendants = [p for p in case.parties if p.role.lower() == "defendant"]

        def fmt_party(p: CaseParty) -> str:
            tipo = "Pessoa Física" if p.person_type == "PF" else "Pessoa Jurídica"
            doc_id = p.id or "-"
            addr = p.address or "-"
            return f"{p.name} ({tipo})  CPF/CNPJ: {doc_id}  ENDEREÇO: {addr}"

        autores_txt = "\n".join(f"- {fmt_party(p)}" for p in plaintiffs) or "-"
        reus_txt = "\n".join(f"- {fmt_party(p)}" for p in defendants) or "-"

        if case.case_value:
            valor_causa_str = f"{case.case_value.currency} {case.case_value.value}"
        else:
            valor_causa_str = "-"

        resumo = f"""
FORO/COMARCA: {case.forum}
ÁREA: Não especificada

AUTORES:
{autores_txt}

RÉUS:
{reus_txt}

CAUSA DE PEDIR:
{case.facts_summary}

PEDIDOS:
- """ + "\n- ".join(claims_texts) + f"""

VALOR DA CAUSA: {valor_causa_str}

URGÊNCIA: {'SIM' if case.urgency else 'NÃO'}
"""

        passages_txt = "\n".join(
            [f"- [{p['chunk_id']}] '{p['doc_path']}': {p['text'][:800]}..." for p in passages]
        ) or "(Nenhum trecho recuperado)"

        # 5) Writer
        draft = llm_chat(
            provider,
            [
                LLMMessage(role="system", content=PROMPT_WRITER),
                LLMMessage(
                    role="user",
                    content=(
                        f"RESUMO E DADOS DO CASO:\n{resumo}\n\n"
                        f"TRECHOS RECUPERADOS (use se pertinente):\n{passages_txt}"
                    )
                )
            ],
            temperature=t_writer,
            max_tokens=2200,
        )

        # 6) Reviewer — Mérito
        rev_merit_raw = llm_chat(
            provider,
            [
                LLMMessage(role="system", content=PROMPT_REVIEW_MERIT),
                LLMMessage(role="user", content=draft),
            ],
            temperature=t_merit,
            max_tokens=1200,
        )
        try:
            rev_merit = json.loads(rev_merit_raw)
        except Exception:
            rev_merit = {
                "issues": [],
                "suggested_fixes": [],
                "quality_notes": {"raw": rev_merit_raw[:800]},
            }

        # 7) Reviewer — Procedimento
        rev_proc_raw = llm_chat(
            provider,
            [
                LLMMessage(role="system", content=PROMPT_REVIEW_PROC),
                LLMMessage(role="user", content=draft),
            ],
            temperature=t_proc,
            max_tokens=1200,
        )
        try:
            rev_proc = json.loads(rev_proc_raw)
        except Exception:
            rev_proc = {
                "issues": [],
                "suggested_fixes": [],
                "quality_notes": {"raw": rev_proc_raw[:800]},
            }

        # 8) Reviewer — Formatação
        payload_format = f"""
MINUTA:
{draft}

REVISOR MÉRITO (issues/sugestões):
{json.dumps(rev_merit, ensure_ascii=False)}

REVISOR PROCEDIMENTO (issues/sugestões):
{json.dumps(rev_proc, ensure_ascii=False)}
"""
        final_formatted = llm_chat(
            provider,
            [
                LLMMessage(role="system", content=PROMPT_REVIEW_FORMAT),
                LLMMessage(role="user", content=payload_format),
            ],
            temperature=t_format,
            max_tokens=2200,
        )

        st.success("Petições geradas! Veja abaixo.")

        # Exibir resultados
        with st.expander("Minuta (DRAFT)", expanded=True):
            st.write(draft)

        colA, colB = st.columns(2)
        with colA:
            st.subheader("Revisor — Mérito")
            st.json(rev_merit)
        with colB:
            st.subheader("Revisor — Procedimental")
            st.json(rev_proc)

        st.subheader("Versão Final (Formatada)")
        st.write(final_formatted)

        # 9) Export DOCX
        def export_docx(text: str, passages: List[Dict[str, Any]], anexos: List[str]) -> bytes:
            doc = Document()
            style = doc.styles["Normal"]
            style.font.name = "Calibri"
            style.font.size = Pt(11)
            doc.add_heading("Petição — Versão Final", level=1)
            for para in text.split("\n\n"):
                doc.add_paragraph(para)

            if anexos:
                doc.add_heading("Rol de Documentos Anexos", level=2)
                for a in anexos:
                    doc.add_paragraph(f"- {os.path.basename(a)}")

            if passages:
                doc.add_heading("Apêndice — Trechos Recuperados (RAG)", level=2)
                for p in passages:
                    doc.add_paragraph(f"[{p['chunk_id']}] {os.path.basename(p['doc_path'])}")
                    doc.add_paragraph(
                        p["text"][:1800] + ("..." if len(p["text"]) > 1800 else "")
                    )

            mem = io.BytesIO()
            doc.save(mem)
            mem.seek(0)
            return mem.read()

        # 10) Export PDF simples
        def export_pdf(text: str) -> bytes:
            mem = io.BytesIO()
            c = canvas.Canvas(mem, pagesize=A4)
            width, height = A4
            x, y = 50, height - 50
            for line in text.split("\n"):
                if y < 60:
                    c.showPage()
                    y = height - 50
                c.drawString(x, y, line[:110])
                y -= 14
            c.showPage()
            c.save()
            mem.seek(0)
            return mem.read()

        docx_bytes = export_docx(final_formatted, passages, anexos_nomes)
        pdf_bytes = export_pdf(final_formatted)

        colD, colE = st.columns(2)
        with colD:
            st.download_button(
                "⬇️ Baixar DOCX",
                data=docx_bytes,
                file_name=f"Peticao_Final_{uuid.uuid4().hex[:8]}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        with colE:
            st.download_button(
                "⬇️ Baixar PDF",
                data=pdf_bytes,
                file_name=f"Peticao_Final_{uuid.uuid4().hex[:8]}.pdf",
                mime="application/pdf",
            )
