import argparse
import base64
import io
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Sequence

import faiss
import httpx
import numpy as np
import pdfplumber
from docx import Document
from docx.shared import Pt
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from sentence_transformers import SentenceTransformer

# =========================
# Configuração via variáveis de ambiente
# =========================
DEFAULT_PROVIDER = os.getenv("LLM_PROVIDER", "sabia").lower()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
SABIA_API_KEY = os.getenv("SABIA_API_KEY", "")
SABIA_BASE_URL = os.getenv("SABIA_BASE_URL", "")
MODEL_GPT = os.getenv("MODEL_GPT", "gpt-4o-mini")
MODEL_SABIA = os.getenv("MODEL_SABIA", "sabia-3.1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1100))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
TOP_K_DEFAULT = int(os.getenv("TOP_K", 6))
USE_BM25 = os.getenv("USE_BM25", "true").lower() == "true"
TEMP_WRITER = float(os.getenv("TEMP_WRITER", 0.4))
TEMP_REVIEW_MERIT = float(os.getenv("TEMP_REVIEW_MERIT", 0.2))
TEMP_REVIEW_PROC = float(os.getenv("TEMP_REVIEW_PROC", 0.1))
TEMP_REVIEW_FORMAT = float(os.getenv("TEMP_REVIEW_FORMAT", 0.2))

# =========================
# Modelos de dados
# =========================
class Party(BaseModel):
    nome: str
    tipo: str = Field(description="Pessoa Física ou Jurídica")
    cpf_cnpj: str | None = None
    endereco: str | None = None
    email: str | None = None


class CaseInfo(BaseModel):
    foro_comarca: str
    area: str = "Cível"
    autores: List[Party]
    reus: List[Party]
    causa_de_pedir: str
    pedidos: List[str]
    valor_da_causa: str | None = None
    urgencia: bool = False
    observacoes: str | None = None


class Attachment(BaseModel):
    filename: str
    content: bytes


# =========================
# Utils
# =========================
def normalize_text(s: str | None) -> str:
    if not s:
        return ""
    return " ".join(s.replace("\x00", "").split())


def chunk_text(text: str, size: int, overlap: int) -> List[str]:
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + size)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def read_pdf_text(file_bytes: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        txt = "\n".join((page.extract_text() or "") for page in reader.pages)
        txt = normalize_text(txt)
        if txt:
            return txt
    except Exception:
        pass

    try:
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            txt = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
        txt = normalize_text(txt)
        if txt:
            return txt
    except Exception:
        pass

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

    def _build_bm25(self) -> None:
        tokenized = [m["text"].lower().split() for m in self.doc_meta]
        self.bm25 = BM25Okapi(tokenized)

    def add(self, texts: Sequence[str], metas: Sequence[Dict[str, Any]]) -> None:
        embs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.emb_dim)
        self.index.add(embs)
        self.doc_meta.extend(metas)
        if USE_BM25:
            self._build_bm25()
        for i, m in enumerate(self.doc_meta):
            m["idx"] = i

    def search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not self.doc_meta or self.index is None:
            return []

        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        D, I = self.index.search(q, min(top_k, len(self.doc_meta)))
        vec_res: List[Dict[str, Any]] = []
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
            fused: Dict[int, Dict[str, Any]] = {}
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
            return sorted(fused.values(), key=lambda x: x["score_fused"], reverse=True)[:top_k]
        return vec_res[:top_k]


# =========================
# LLM Providers
# =========================
class LLMMessage(BaseModel):
    role: str
    content: str


def sabia_chat(messages: List[LLMMessage], model: str, temperature: float, max_tokens: int) -> str:
    base = SABIA_BASE_URL.strip()
    key = SABIA_API_KEY.strip()
    if base and not base.startswith("http"):
        base = "https://" + base
    if not base or not key:
        raise RuntimeError("Configure SABIA_BASE_URL e SABIA_API_KEY nas variáveis de ambiente.")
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
    key = OPENAI_API_KEY.strip()
    if not key:
        raise RuntimeError("Configure OPENAI_API_KEY nas variáveis de ambiente.")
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
# Geração de petição
# =========================
def format_party_block(label: str, parties: Sequence[Party]) -> str:
    if not parties:
        return f"{label}: -"
    lines = [f"{idx+1}) {p.nome} ({p.tipo})" for idx, p in enumerate(parties)]
    for idx, p in enumerate(parties):
        doc = p.cpf_cnpj or "-"
        end = p.endereco or "-"
        email = p.email or "-"
        lines[idx] += f"  CPF/CNPJ: {doc}  Endereço: {end}  E-mail: {email}"
    return f"{label}:\n" + "\n".join(lines)


def build_case_info(payload: Dict[str, Any]) -> CaseInfo:
    case_data = payload.get("case_data", payload)

    parties = case_data.get("parties", [])
    autores: List[Party] = []
    reus: List[Party] = []
    for party in parties:
        role = normalize_text(party.get("role", "")).lower()
        tipo = normalize_text(party.get("person_type", "PF"))
        tipo_legivel = "Pessoa Física" if tipo.upper() == "PF" else "Pessoa Jurídica"
        email_list = party.get("emails") or []
        email = ", ".join(email_list) if isinstance(email_list, list) else str(email_list)
        model = Party(
            nome=normalize_text(party.get("name")),
            tipo=tipo_legivel,
            cpf_cnpj=normalize_text(party.get("id")),
            endereco=normalize_text(party.get("address")),
            email=normalize_text(email),
        )
        if role in {"autor", "autora", "autores", "plaintiff"}:
            autores.append(model)
        elif role in {"reu", "réu", "reus", "ré", "réus", "defendant"}:
            reus.append(model)
        else:
            reus.append(model)

    claims = case_data.get("claims", [])
    pedidos: List[str] = []
    for claim in claims:
        title = normalize_text(claim.get("title"))
        details = normalize_text(claim.get("details"))
        if title and details:
            pedidos.append(f"{title}: {details}")
        elif title:
            pedidos.append(title)
        elif details:
            pedidos.append(details)

    case_value = case_data.get("case_value") or {}
    valor_da_causa = None
    if case_value:
        currency = normalize_text(case_value.get("currency") or "BRL")
        value = case_value.get("value")
        if isinstance(value, (int, float)):
            valor_da_causa = f"{currency} {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
        elif value:
            valor_da_causa = f"{currency} {value}"

    return CaseInfo(
        foro_comarca=normalize_text(case_data.get("forum") or case_data.get("foro_comarca") or ""),
        area=normalize_text(case_data.get("area") or "Cível"),
        autores=autores,
        reus=reus,
        causa_de_pedir=normalize_text(case_data.get("facts_summary") or case_data.get("causa_de_pedir")),
        pedidos=pedidos,
        valor_da_causa=valor_da_causa,
        urgencia=bool(case_data.get("urgency", False)),
        observacoes=normalize_text(case_data.get("observations")),
    )


def decode_attachments(payload: Dict[str, Any]) -> List[Attachment]:
    raw_atts = payload.get("attachments", [])
    attachments: List[Attachment] = []
    for idx, att in enumerate(raw_atts):
        filename = att.get("filename") or f"anexo_{idx}.pdf"
        content_b64 = att.get("content")
        if not content_b64:
            continue
        try:
            content = base64.b64decode(content_b64)
        except Exception as exc:
            raise ValueError(f"Falha ao decodificar anexo '{filename}': {exc}") from exc
        attachments.append(Attachment(filename=filename, content=content))
    return attachments


def build_summary(info: CaseInfo) -> str:
    return (
        f"FORO/COMARCA: {info.foro_comarca}\n"
        f"ÁREA: {info.area}\n\n"
        f"{format_party_block('AUTORES', info.autores)}\n\n"
        f"{format_party_block('RÉUS', info.reus)}\n\n"
        f"CAUSA DE PEDIR:\n{info.causa_de_pedir}\n\n"
        f"PEDIDOS:\n- " + "\n- ".join(info.pedidos or ["(não informado)"]) + "\n\n"
        f"VALOR DA CAUSA: {info.valor_da_causa or '-'}\n\n"
        f"URGÊNCIA: {'SIM' if info.urgencia else 'NÃO'}\n"
        f"OBSERVAÇÕES: {info.observacoes or '-'}"
    )


def assemble_payload_format(draft: str, rev_merit: Dict[str, Any], rev_proc: Dict[str, Any]) -> str:
    return (
        "MINUTA:\n"
        f"{draft}\n\n"
        "REVISOR MÉRITO (issues/sugestões):\n"
        f"{json.dumps(rev_merit, ensure_ascii=False)}\n\n"
        "REVISOR PROCEDIMENTO (issues/sugestões):\n"
        f"{json.dumps(rev_proc, ensure_ascii=False)}"
    )


def export_docx(text: str, passages: Sequence[Dict[str, Any]], anexos: Sequence[str]) -> bytes:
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
            snippet = p["text"][:1800]
            if len(p["text"]) > 1800:
                snippet += "..."
            doc.add_paragraph(snippet)

    mem = io.BytesIO()
    doc.save(mem)
    mem.seek(0)
    return mem.read()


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


def generate_petition(
    info: CaseInfo,
    attachments: Sequence[Attachment],
    provider: str,
    top_k: int,
    t_writer: float,
    t_merit: float,
    t_proc: float,
    t_format: float,
) -> Dict[str, Any]:
    vindex = VectorIndex(EMBEDDING_MODEL)
    if attachments:
        for att in attachments:
            txt = read_pdf_text(att.content)
            if not txt:
                continue
            chunks = chunk_text(txt, CHUNK_SIZE, CHUNK_OVERLAP)
            metas: List[Dict[str, Any]] = []
            for i, ch in enumerate(chunks):
                metas.append(
                    {
                        "doc_path": att.filename,
                        "chunk_id": f"{att.filename}#chunk={i}",
                        "text": ch,
                        "idx": len(vindex.doc_meta) + i,
                    }
                )
            vindex.add([m["text"] for m in metas], metas)
    passages = []
    if vindex.doc_meta:
        query = info.causa_de_pedir + " " + " ".join(info.pedidos)
        passages = vindex.search(query, top_k=top_k)

    resumo = build_summary(info)
    passages_txt = "\n".join(
        [f"- [{p['chunk_id']}] '{p['doc_path']}': {p['text'][:800]}..." for p in passages]
    ) or "(Nenhum trecho recuperado)"

    draft = llm_chat(
        provider,
        [
            LLMMessage(role="system", content=PROMPT_WRITER),
            LLMMessage(
                role="user",
                content=f"RESUMO E DADOS DO CASO:\n{resumo}\n\nTRECHOS RECUPERADOS (use se pertinente):\n{passages_txt}",
            ),
        ],
        temperature=t_writer,
        max_tokens=2200,
    )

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
        rev_merit = {"issues": [], "suggested_fixes": [], "quality_notes": {"raw": rev_merit_raw[:800]}}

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
        rev_proc = {"issues": [], "suggested_fixes": [], "quality_notes": {"raw": rev_proc_raw[:800]}}

    final_formatted = llm_chat(
        provider,
        [
            LLMMessage(role="system", content=PROMPT_REVIEW_FORMAT),
            LLMMessage(role="user", content=assemble_payload_format(draft, rev_merit, rev_proc)),
        ],
        temperature=t_format,
        max_tokens=2200,
    )

    anexos_nomes = [att.filename for att in attachments]
    docx_bytes = export_docx(final_formatted, passages, anexos_nomes)
    pdf_bytes = export_pdf(final_formatted)

    return {
        "draft": draft,
        "review_merit": rev_merit,
        "review_proc": rev_proc,
        "final_text": final_formatted,
        "passages": passages,
        "docx_bytes": docx_bytes,
        "pdf_bytes": pdf_bytes,
        "attachments": anexos_nomes,
    }


# =========================
# CLI
# =========================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gerador de petições com RAG a partir de JSON e anexos.")
    parser.add_argument("input", help="Arquivo JSON com os dados do caso e anexos (base64).")
    parser.add_argument(
        "--provider",
        choices=["sabia", "gpt"],
        default=DEFAULT_PROVIDER,
        help="Provider LLM a ser utilizado (default via variável de ambiente LLM_PROVIDER).",
    )
    parser.add_argument("--top-k", type=int, default=TOP_K_DEFAULT, help="Quantidade de trechos a recuperar via RAG.")
    parser.add_argument("--writer-temp", type=float, default=TEMP_WRITER, help="Temperatura do escritor.")
    parser.add_argument("--merit-temp", type=float, default=TEMP_REVIEW_MERIT, help="Temperatura do revisor de mérito.")
    parser.add_argument("--proc-temp", type=float, default=TEMP_REVIEW_PROC, help="Temperatura do revisor processual.")
    parser.add_argument("--format-temp", type=float, default=TEMP_REVIEW_FORMAT, help="Temperatura do revisor de formatação.")
    parser.add_argument(
        "--output-dir",
        default="saida_peticao",
        help="Diretório onde os arquivos DOCX/PDF serão salvos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Arquivo de entrada não encontrado: {input_path}")

    with input_path.open("r", encoding="utf-8") as f:
        raw_payload = json.load(f)

    try:
        info = build_case_info(raw_payload)
        attachments = decode_attachments(raw_payload)
    except ValidationError as exc:
        raise ValueError(f"Erro ao validar dados do caso: {exc}") from exc

    result = generate_petition(
        info,
        attachments,
        provider=args.provider,
        top_k=args.top_k,
        t_writer=args.writer_temp,
        t_merit=args.merit_temp,
        t_proc=args.proc_temp,
        t_format=args.format_temp,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    docx_path = output_dir / f"Peticao_Final_{uid}.docx"
    pdf_path = output_dir / f"Peticao_Final_{uid}.pdf"
    with docx_path.open("wb") as f_docx:
        f_docx.write(result["docx_bytes"])
    with pdf_path.open("wb") as f_pdf:
        f_pdf.write(result["pdf_bytes"])

    print("=== DRAFT ===")
    print(result["draft"])
    print("\n=== REVISOR MÉRITO ===")
    print(json.dumps(result["review_merit"], ensure_ascii=False, indent=2))
    print("\n=== REVISOR PROCESSUAL ===")
    print(json.dumps(result["review_proc"], ensure_ascii=False, indent=2))
    print("\n=== TEXTO FINAL ===")
    print(result["final_text"])
    print("\nArquivos salvos:")
    print(f"- DOCX: {docx_path}")
    print(f"- PDF : {pdf_path}")


if __name__ == "__main__":
    main()
