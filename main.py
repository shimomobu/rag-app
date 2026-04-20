import os
import re
import tempfile
import concurrent.futures
import urllib.parse
from io import BytesIO
from datetime import date

os.environ["DEEPEVAL_RESULTS_FOLDER"] = "/tmp"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

import httpx
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, Response
from pydantic import BaseModel
from typing import List
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from phoenix.otel import register
from openinference.instrumentation.langchain import LangChainInstrumentor
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama-service.ollama.svc.cluster.local:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant-service.mlops.svc.cluster.local:6333")
PHOENIX_URL = os.getenv("PHOENIX_COLLECTOR_ENDPOINT", "http://phoenix-service.mlops.svc.cluster.local:4317")
PHOENIX_HTTP_URL = os.getenv("PHOENIX_HTTP_URL", "http://phoenix-service.mlops.svc.cluster.local:6006")
PHOENIX_PROJECT_ID = os.getenv("PHOENIX_PROJECT_ID", "UHJvamVjdDoy")

tracer_provider = register(project_name="rag-app", endpoint=PHOENIX_URL)
LangChainInstrumentor().instrument(tracer_provider=tracer_provider)

os.makedirs("/app/static", exist_ok=True)

app = FastAPI(title="RAG API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="/app/static"), name="static")

@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse("/app/static/index.html")

embeddings = OllamaEmbeddings(base_url=OLLAMA_URL, model="nomic-embed-text")
llm = OllamaLLM(base_url=OLLAMA_URL, model=os.getenv("OLLAMA_MODEL", "gemma3"))
cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

class QuestionRequest(BaseModel):
    question: str
    collection: str = "documents"
    k: int = 5
    top_n: int = 3

class EvalCase(BaseModel):
    question: str
    ground_truth: str

class EvalRequest(BaseModel):
    test_cases: List[EvalCase]
    collection: str = "documents"
    k: int = 5
    top_n: int = 3

class ProposeRequest(BaseModel):
    client_name: str
    industry: str
    scale: str
    current_state: str
    issues: str
    solution: str = ""
    strength: str = ""
    notes: str = ""

class ExportRequest(BaseModel):
    client_name: str
    analysis: str
    proposal: str

def calc_similarity(text1: str, text2: str) -> float:
    vecs = sentence_model.encode([text1, text2])
    return float(cosine_similarity([vecs[0]], [vecs[1]])[0][0])

def calc_context_precision(question: str, contexts: List[str], ground_truth: str) -> float:
    scores = [calc_similarity(question + " " + ground_truth, ctx) for ctx in contexts]
    return float(np.mean(scores)) if scores else 0.0

def calc_context_recall(contexts: List[str], ground_truth: str) -> float:
    combined = " ".join(contexts)
    return calc_similarity(combined, ground_truth)

def calc_answer_relevancy(question: str, answer: str) -> float:
    return calc_similarity(question, answer)

def calc_faithfulness(answer: str, contexts: List[str]) -> float:
    combined = " ".join(contexts)
    return calc_similarity(answer, combined)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
def upload_document(file: UploadFile = File(...), collection: str = "documents"):
    suffix = ".pdf" if file.content_type == "application/pdf" else ".txt"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = file.file.read()
            tmp.write(content)
            tmp_path = tmp.name
        if suffix == ".pdf":
            loader = PyPDFLoader(tmp_path)
        else:
            loader = TextLoader(tmp_path)
        docs = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=30)
        chunks = splitter.split_documents(docs)
        QdrantVectorStore.from_documents(chunks, embeddings, url=QDRANT_URL, collection_name=collection)
        return {"status": "ok", "chunks": len(chunks)}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.post("/ask")
def ask(req: QuestionRequest):
    try:
        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embeddings, url=QDRANT_URL, collection_name=req.collection
        )
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Collection '{req.collection}' not found: {e}")
    retriever = vectorstore.as_retriever(search_kwargs={"k": req.k})
    candidates = retriever.invoke(req.question)
    pairs = [[req.question, doc.page_content] for doc in candidates]
    scores = cross_encoder.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    reranked_docs = [doc for _, doc in ranked[:req.top_n]]
    prompt = "\n\n".join([doc.page_content for doc in reranked_docs])
    result = llm.invoke(f"以下の文書をもとに質問に答えてください。\n\n{prompt}\n\n質問: {req.question}")
    return {"answer": result, "reranked_chunks": len(reranked_docs), "k": req.k, "top_n": req.top_n}

@app.post("/evaluate")
def evaluate_rag(req: EvalRequest):
    vectorstore = QdrantVectorStore.from_existing_collection(
        embedding=embeddings, url=QDRANT_URL, collection_name=req.collection
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": req.k})
    results = []
    for case in req.test_cases:
        candidates = retriever.invoke(case.question)
        pairs = [[case.question, doc.page_content] for doc in candidates]
        scores = cross_encoder.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        reranked_docs = [doc for _, doc in ranked[:req.top_n]]
        contexts = [doc.page_content for doc in reranked_docs]
        prompt = "\n\n".join(contexts)
        answer = llm.invoke(f"以下の文書をもとに質問に答えてください。\n\n{prompt}\n\n質問: {case.question}")
        cp = calc_context_precision(case.question, contexts, case.ground_truth)
        cr = calc_context_recall(contexts, case.ground_truth)
        ar = calc_answer_relevancy(case.question, answer)
        fa = calc_faithfulness(answer, contexts)
        passed = all([cp >= 0.7, cr >= 0.7, ar >= 0.7, fa >= 0.7])
        results.append({
            "question": case.question,
            "answer": answer,
            "scores": {
                "context_precision": round(cp, 3),
                "context_recall": round(cr, 3),
                "answer_relevancy": round(ar, 3),
                "faithfulness": round(fa, 3),
            },
            "pass": passed
        })
        try:
            span_res = httpx.get(
                f"{PHOENIX_HTTP_URL}/v1/projects/{PHOENIX_PROJECT_ID}/spans",
                params={"sort_col": "startTime", "sort_dir": "desc", "limit": 1},
                timeout=5.0,
            )
            if span_res.status_code == 200:
                spans = span_res.json().get("data", [])
                if spans:
                    span_id = spans[0]["context"]["span_id"]
                    for metric_name, score in [
                        ("context_precision", cp), ("context_recall", cr),
                        ("answer_relevancy", ar), ("faithfulness", fa),
                    ]:
                        httpx.post(
                            f"{PHOENIX_HTTP_URL}/v1/span_annotations",
                            json={"data": [{"span_id": span_id, "name": metric_name,
                                "annotator_kind": "CODE",
                                "result": {"score": round(score, 3),
                                           "label": "pass" if score >= 0.7 else "fail"}}]},
                            timeout=5.0,
                        )
        except httpx.HTTPError:
            pass
    return {"results": results, "test_cases": len(req.test_cases), "k": req.k, "top_n": req.top_n}

@app.post("/propose")
def propose(req: ProposeRequest):
    client_info = f"""
顧客名：{req.client_name}
業種：{req.industry}
従業員規模：{req.scale}
現状・背景：{req.current_state}
課題・ニーズ：{req.issues}
提案サービス：{req.solution}
自社の強み：{req.strength}
特記事項：{req.notes}
"""

    analysis_prompt = f"""あなたはマッキンゼーのシニアコンサルタントです。
以下の顧客情報を分析し、商談前の顧客分析レポートを日本語で作成してください。
絵文字・顔文字は使わないでください。ビジネス文書として適切な文体で記述してください。

各セクションは必ず以下の形式で出力してください：
[SO WHAT] 結論を一文で
[WHY] 根拠を3点、箇条書きで
[ACTION] 推奨アクションを一文で

セクション構成：
## 顧客概要
## 現状分析
## 課題の構造化
## AI導入の機会領域
## 競合・リスク観点

{client_info}"""

    proposal_prompt = f"""あなたはマッキンゼーのシニアコンサルタントです。
以下の顧客情報をもとに、提案書のたたき台を日本語で作成してください。
絵文字・顔文字は使わないでください。ビジネス文書として適切な文体で記述してください。

各セクションは必ず以下の形式で出力してください：
[SO WHAT] 結論を一文で
[WHY] 根拠を3点、箇条書きで
[ACTION] 推奨アクションを一文で

セクション構成：
## エグゼクティブサマリー
## 現状と課題
## 解決の方向性
## 提案内容
## 期待効果
## 導入ステップ
## 次のアクション

{client_info}"""

    with concurrent.futures.ThreadPoolExecutor() as executor:
        future_analysis = executor.submit(llm.invoke, analysis_prompt)
        future_proposal = executor.submit(llm.invoke, proposal_prompt)
        analysis = future_analysis.result()
        proposal = future_proposal.result()

    return {"analysis": analysis, "proposal": proposal}

# ===== PPTX カラーパレット・サイズ定数 =====
_C_DARK  = RGBColor(0x00, 0x33, 0x66)
_C_MID   = RGBColor(0x00, 0x66, 0xCC)
_C_LIGHT = RGBColor(0xE8, 0xF0, 0xF8)
_C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
_C_BLACK = RGBColor(0x1A, 0x1A, 0x1A)
_C_GRAY  = RGBColor(0x66, 0x66, 0x66)
_C_LGRAY = RGBColor(0xCC, 0xCC, 0xCC)
_STEP_COLORS = [
    RGBColor(0x00, 0x33, 0x66),
    RGBColor(0x00, 0x44, 0x99),
    RGBColor(0x00, 0x66, 0xCC),
    RGBColor(0x33, 0x88, 0xCC),
]

_W = Inches(13.33)
_H = Inches(7.5)


# ===== PPTX 描画ユーティリティ =====

def _blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])

def _fill_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color

def _add_rect(slide, x, y, w, h, color):
    s = slide.shapes.add_shape(1, x, y, w, h)
    s.fill.solid()
    s.fill.fore_color.rgb = color
    s.line.fill.background()
    return s

def _add_text(slide, text, x, y, w, h, size, color,
              bold=False, align=PP_ALIGN.LEFT, font="Calibri", italic=False):
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', str(text)) if text else ""
    txb = slide.shapes.add_textbox(x, y, w, h)
    tf  = txb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = font
    return txb

def _add_multiline(slide, lines, x, y, w, h, size, color, font="Calibri"):
    txb = slide.shapes.add_textbox(x, y, w, h)
    tf  = txb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.add_paragraph() if i > 0 else tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(4)
        parts = re.split(r'(\*\*.+?\*\*)', line)
        for part in parts:
            run = p.add_run()
            if part.startswith('**') and part.endswith('**'):
                run.text = part[2:-2]
                run.font.bold = True
            else:
                run.text = re.sub(r'\*\*(.+?)\*\*', r'\1', part)
                run.font.bold = False
            run.font.size = Pt(size)
            run.font.color.rgb = color
            run.font.name = font
    return txb

def _clean(text):
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', str(text))
    text = re.sub(r'^#{1,3}\s+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\*\s+', '', text, flags=re.MULTILINE)
    return text.strip()

def _extract_bullets(text, max_items=4):
    lines = [re.sub(r'^[-・\*\d\.]+\s*', '', l).strip()
             for l in text.splitlines() if l.strip()]
    lines = [re.sub(r'\*\*(.+?)\*\*', r'\1', l) for l in lines]
    return [l for l in lines if l][:max_items]

def _parse_section(text, heading):
    if not text:
        return {"so_what": "", "why": [], "action": ""}
    pattern = rf'##\s+{re.escape(heading)}\s*\n(.*?)(?=\n##\s|\Z)'
    m = re.search(pattern, text, re.S)
    if not m:
        return {"so_what": "", "why": [], "action": ""}
    body = m.group(1)
    so_what = re.search(r'\*{0,2}\[SO WHAT\]\*{0,2}\s*\n?(.*?)(?=\*{0,2}\[WHY\]|\*{0,2}\[ACTION\]|\Z)', body, re.S | re.IGNORECASE)
    why     = re.search(r'\*{0,2}\[WHY\]\*{0,2}\s*\n?(.*?)(?=\*{0,2}\[SO WHAT\]|\*{0,2}\[ACTION\]|\Z)', body, re.S | re.IGNORECASE)
    action  = re.search(r'\*{0,2}\[ACTION\]\*{0,2}\s*\n?(.*?)(?=\*{0,2}\[SO WHAT\]|\*{0,2}\[WHY\]|\Z)', body, re.S | re.IGNORECASE)
    return {
        "so_what": _clean(so_what.group(1).strip()) if so_what else "",
        "why":     _extract_bullets(why.group(1) if why else body),
        "action":  _clean(action.group(1).strip()) if action else "",
    }

def _footer(slide, page_num, total):
    _add_rect(slide, Inches(0), _H - Inches(0.35), _W, Inches(0.02), _C_LGRAY)
    _add_text(slide, "AI Consulting", Inches(0.4), _H - Inches(0.32),
              Inches(4), Inches(0.28), 9, _C_LGRAY, italic=True)
    _add_text(slide, f"{page_num} / {total}", _W - Inches(1.2), _H - Inches(0.32),
              Inches(0.8), Inches(0.28), 9, _C_LGRAY, align=PP_ALIGN.RIGHT)

def _content_header(slide, title):
    _add_rect(slide, Inches(0), Inches(0), _W, Inches(0.06), _C_DARK)
    _add_text(slide, title, Inches(0.4), Inches(0.15),
              Inches(12), Inches(0.7), 28, _C_DARK, bold=True, font="Cambria")
    _add_rect(slide, Inches(0.4), Inches(0.85), Inches(12.5), Inches(0.02), _C_LGRAY)

def _so_what_bar(slide, text):
    _add_rect(slide, Inches(0.4), Inches(1.0), Inches(0.08), Inches(0.7), _C_MID)
    _add_rect(slide, Inches(0.5), Inches(1.0), Inches(12.4), Inches(0.7), _C_LIGHT)
    _add_text(slide, "SO WHAT", Inches(0.6), Inches(1.05),
              Inches(1.2), Inches(0.3), 9, _C_MID, bold=True)
    _add_text(slide, text[:180], Inches(1.9), Inches(1.05),
              Inches(10.8), Inches(0.6), 13, _C_DARK, bold=True)

def _next_step_bar(slide, text):
    _add_rect(slide, Inches(0.4), Inches(6.6), Inches(0.08), Inches(0.5), _C_MID)
    _add_text(slide, f"Next Step：{text[:150]}",
              Inches(0.6), Inches(6.65), Inches(12.5), Inches(0.4),
              11, _C_GRAY, italic=True)


# ===== スライドタイプ別レンダラー =====

def _render_cover(prs, client_name: str, **_):
    s = _blank(prs)
    _fill_bg(s, _C_DARK)
    _add_rect(s, Inches(0.6), Inches(0), Inches(0.08), _H, _C_WHITE)
    _add_rect(s, Inches(0.8), Inches(0), Inches(0.03), _H, _C_MID)
    _add_text(s, client_name, Inches(1.2), Inches(1.8),
              Inches(11), Inches(1.4), 48, _C_WHITE, bold=True, font="Cambria")
    _add_rect(s, Inches(1.2), Inches(3.3), Inches(6), Inches(0.03), _C_MID)
    _add_text(s, "AI導入提案書", Inches(1.2), Inches(3.5),
              Inches(10), Inches(0.7), 22, RGBColor(0xCC, 0xDD, 0xFF), font="Calibri")
    _add_text(s, date.today().strftime("%Y年%m月%d日"),
              Inches(1.2), Inches(4.5), Inches(6), Inches(0.4), 12, _C_LGRAY)
    _add_text(s, "Confidential", Inches(1.2), Inches(6.9),
              Inches(4), Inches(0.35), 10, _C_LGRAY, italic=True)

def _render_3column_card(prs, title: str, sec: dict, page_num: int, total: int, **_):
    """3列カード：エグゼクティブサマリー向け"""
    s = _blank(prs)
    _fill_bg(s, _C_WHITE)
    _content_header(s, title)
    _so_what_bar(s, sec["so_what"])
    for i, (b, col) in enumerate(zip(sec["why"][:3], _STEP_COLORS[:3])):
        cx = Inches(0.4 + i * 4.3)
        _add_rect(s, cx, Inches(1.9), Inches(4.0), Inches(0.06), col)
        _add_rect(s, cx, Inches(1.96), Inches(4.0), Inches(4.4), _C_LIGHT)
        _add_text(s, f"{i+1:02d}", cx + Inches(0.15), Inches(2.0),
                  Inches(0.8), Inches(0.7), 32, col, bold=True, font="Cambria")
        _add_multiline(s, [b], cx + Inches(0.15), Inches(2.8),
                       Inches(3.7), Inches(3.3), 13, _C_BLACK)
    if sec["action"]:
        _next_step_bar(s, sec["action"])
    _footer(s, page_num, total)

def _render_2column_list(prs, title: str, sec: dict, page_num: int, total: int, **_):
    """左リスト＋右ボックス：現状と課題向け"""
    s = _blank(prs)
    _fill_bg(s, _C_WHITE)
    _content_header(s, title)
    _so_what_bar(s, sec["so_what"])
    _add_rect(s, Inches(0.4), Inches(1.9), Inches(0.06), Inches(4.4), _C_MID)
    why_lines = [f"・{_clean(b)}" for b in sec["why"]]
    _add_multiline(s, why_lines, Inches(0.6), Inches(1.95),
                   Inches(5.8), Inches(4.3), 13, _C_BLACK)
    for i, b in enumerate(sec["why"][:3]):
        by = Inches(1.95 + i * 1.55)
        _add_rect(s, Inches(7.0), by, Inches(5.9), Inches(1.4), _C_LIGHT)
        _add_rect(s, Inches(7.0), by, Inches(0.06), Inches(1.4), _C_MID)
        _add_text(s, _clean(b)[:120], Inches(7.15), by + Inches(0.1),
                  Inches(5.6), Inches(1.2), 12, _C_BLACK)
    if sec["action"]:
        _next_step_bar(s, sec["action"])
    _footer(s, page_num, total)

def _render_step_flow(prs, title: str, sec: dict, page_num: int, total: int,
                      step_label: str = "STEP", **_):
    """横並びステップフロー：解決の方向性向け"""
    s = _blank(prs)
    _fill_bg(s, _C_WHITE)
    _content_header(s, title)
    _so_what_bar(s, sec["so_what"])
    steps = sec["why"] or ["現状把握", "課題整理", "AI導入", "運用定着"]
    for i, (step, col) in enumerate(zip(steps[:4], _STEP_COLORS)):
        sx = Inches(0.4 + i * 3.25)
        sw = Inches(3.1)
        _add_rect(s, sx, Inches(2.0), sw, Inches(0.5), col)
        _add_text(s, f"{step_label} {i+1}", sx + Inches(0.15), Inches(2.05),
                  sw, Inches(0.4), 12, _C_WHITE, bold=True)
        _add_rect(s, sx, Inches(2.5), sw, Inches(3.6), _C_LIGHT)
        _add_rect(s, sx, Inches(2.5), Inches(0.06), Inches(3.6), col)
        _add_text(s, _clean(step)[:120], sx + Inches(0.15), Inches(2.6),
                  sw - Inches(0.2), Inches(3.4), 13, _C_BLACK)
        if i < 3:
            _add_text(s, "▶", sx + sw + Inches(0.05), Inches(3.9),
                      Inches(0.2), Inches(0.4), 14, _C_LGRAY)
    _footer(s, page_num, total)

def _render_2column_split(prs, title: str, sec: dict, page_num: int, total: int, **_):
    """左右2分割：提案内容向け"""
    s = _blank(prs)
    _fill_bg(s, _C_WHITE)
    _content_header(s, title)
    _so_what_bar(s, sec["so_what"])
    bullets = sec["why"]
    mid = (len(bullets) + 1) // 2
    left_b, right_b = bullets[:mid], bullets[mid:]
    _add_rect(s, Inches(0.4), Inches(1.9), Inches(6.1), Inches(4.5), _C_LIGHT)
    _add_rect(s, Inches(0.4), Inches(1.9), Inches(0.06), Inches(4.5), _C_DARK)
    _add_text(s, "提案①", Inches(0.6), Inches(1.95), Inches(2), Inches(0.4), 10, _C_DARK, bold=True)
    _add_multiline(s, [f"・{_clean(b)}" for b in left_b],
                   Inches(0.6), Inches(2.4), Inches(5.7), Inches(3.8), 13, _C_BLACK)
    _add_rect(s, Inches(6.8), Inches(1.9), Inches(6.1), Inches(4.5), _C_LIGHT)
    _add_rect(s, Inches(6.8), Inches(1.9), Inches(0.06), Inches(4.5), _C_MID)
    _add_text(s, "提案②", Inches(7.0), Inches(1.95), Inches(2), Inches(0.4), 10, _C_MID, bold=True)
    _add_multiline(s, [f"・{_clean(b)}" for b in right_b],
                   Inches(7.0), Inches(2.4), Inches(5.7), Inches(3.8), 13, _C_BLACK)
    if sec["action"]:
        _next_step_bar(s, sec["action"])
    _footer(s, page_num, total)

def _render_4card_grid(prs, title: str, sec: dict, page_num: int, total: int,
                       card_labels: list = None, **_):
    """4列カードグリッド：期待効果向け"""
    s = _blank(prs)
    _fill_bg(s, _C_WHITE)
    _content_header(s, title)
    _so_what_bar(s, sec["so_what"])
    labels = card_labels or ["効果①", "効果②", "効果③", "効果④"]
    for i, (b, col, label) in enumerate(zip(sec["why"][:4], _STEP_COLORS, labels)):
        ex = Inches(0.4 + i * 3.25)
        ew = Inches(3.1)
        _add_rect(s, ex, Inches(2.0), ew, Inches(0.5), col)
        _add_text(s, label, ex + Inches(0.15), Inches(2.05), ew, Inches(0.4), 11, _C_WHITE, bold=True)
        _add_rect(s, ex, Inches(2.5), ew, Inches(3.6), _C_LIGHT)
        _add_rect(s, ex, Inches(2.5), Inches(0.06), Inches(3.6), col)
        _add_text(s, _clean(b)[:150], ex + Inches(0.15), Inches(2.6),
                  ew - Inches(0.2), Inches(3.4), 12, _C_BLACK)
    _footer(s, page_num, total)

def _render_timeline(prs, title: str, sec: dict, page_num: int, total: int, **_):
    """タイムライン：導入ステップ向け"""
    s = _blank(prs)
    _fill_bg(s, _C_WHITE)
    _content_header(s, title)
    _so_what_bar(s, sec["so_what"])
    phases = sec["why"] or ["要件定義", "PoC", "構築", "運用開始"]
    phase_labels = ["PHASE 1", "PHASE 2", "PHASE 3", "PHASE 4"]
    _add_rect(s, Inches(0.4), Inches(3.5), Inches(12.5), Inches(0.04), _C_LGRAY)
    for i, (phase, label, col) in enumerate(zip(phases[:4], phase_labels, _STEP_COLORS)):
        px = Inches(0.9 + i * 3.1)
        pw = Inches(2.8)
        _add_rect(s, px, Inches(2.0), pw, Inches(0.45), col)
        _add_text(s, label, px + Inches(0.1), Inches(2.05), pw, Inches(0.35), 11, _C_WHITE, bold=True)
        _add_rect(s, px + Inches(1.1), Inches(3.36), Inches(0.28), Inches(0.28), col)
        _add_rect(s, px + Inches(1.23), Inches(2.45), Inches(0.04), Inches(0.91), col)
        _add_rect(s, px, Inches(3.65), pw, Inches(2.7), _C_LIGHT)
        _add_rect(s, px, Inches(3.65), Inches(0.06), Inches(2.7), col)
        _add_text(s, _clean(phase)[:120], px + Inches(0.12), Inches(3.75),
                  pw - Inches(0.15), Inches(2.5), 12, _C_BLACK)
    _footer(s, page_num, total)

def _render_action_dark(prs, title: str, sec: dict, page_num: int, total: int,
                        client_name: str = "", **_):
    """濃紺背景＋番号付きアクション：次のアクション向け"""
    s = _blank(prs)
    _fill_bg(s, _C_DARK)
    _add_rect(s, Inches(0), Inches(0), Inches(0.06), _H, _C_MID)
    _add_text(s, title, Inches(0.5), Inches(0.5),
              Inches(12), Inches(0.9), 32, _C_WHITE, bold=True, font="Cambria")
    _add_rect(s, Inches(0.5), Inches(1.5), Inches(12), Inches(0.03), _C_MID)
    actions = sec["why"] or ([sec["so_what"]] if sec["so_what"] else [])
    for i, action in enumerate(actions[:4]):
        ay = Inches(1.8 + i * 1.3)
        _add_rect(s, Inches(0.5), ay, Inches(0.6), Inches(0.6), _C_MID)
        _add_text(s, str(i + 1), Inches(0.55), ay + Inches(0.05),
                  Inches(0.5), Inches(0.5), 18, _C_WHITE, bold=True, align=PP_ALIGN.CENTER)
        _add_text(s, _clean(action)[:150], Inches(1.3), ay + Inches(0.08),
                  Inches(11.5), Inches(0.9), 14, _C_WHITE)
    _add_rect(s, Inches(0), _H - Inches(0.4), _W, Inches(0.03), _C_MID)
    _add_text(s, client_name, Inches(0.5), _H - Inches(0.38), Inches(8), Inches(0.33), 10, _C_LGRAY)
    _add_text(s, f"{page_num} / {total}", _W - Inches(1.2), _H - Inches(0.38),
              Inches(0.8), Inches(0.33), 10, _C_LGRAY, align=PP_ALIGN.RIGHT)


# ===== スライド定義（順序・タイプ・セクション名のマッピング） =====

_SLIDE_DEFINITIONS = [
    {"renderer": _render_cover,         "section": None},
    {"renderer": _render_3column_card,  "section": "エグゼクティブサマリー", "title": "エグゼクティブサマリー"},
    {"renderer": _render_2column_list,  "section": "現状と課題",             "title": "現状と課題"},
    {"renderer": _render_step_flow,     "section": "解決の方向性",           "title": "解決の方向性"},
    {"renderer": _render_2column_split, "section": "提案内容",               "title": "提案内容"},
    {"renderer": _render_4card_grid,    "section": "期待効果",               "title": "期待効果"},
    {"renderer": _render_timeline,      "section": "導入ステップ",           "title": "導入ステップ"},
    {"renderer": _render_action_dark,   "section": "次のアクション",         "title": "次のアクション"},
]


@app.post("/export_pptx")
def export_pptx(req: ExportRequest):
    prs = Presentation()
    prs.slide_width  = _W
    prs.slide_height = _H

    total = len(_SLIDE_DEFINITIONS)
    for page_num, slide_def in enumerate(_SLIDE_DEFINITIONS, start=1):
        sec = _parse_section(req.proposal, slide_def["section"]) if slide_def["section"] else {}
        slide_def["renderer"](
            prs,
            title=slide_def.get("title", ""),
            sec=sec,
            page_num=page_num,
            total=total,
            client_name=req.client_name,
        )

    buf = BytesIO()
    try:
        prs.save(buf)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PPTX save failed: {e}")
    content = buf.getvalue()
    if len(content) < 100:
        raise HTTPException(status_code=500, detail=f"PPTX too small: {len(content)} bytes")
    filename = f"{req.client_name}_提案書.pptx"
    encoded = urllib.parse.quote(filename)
    disposition = (
        f"attachment; filename*=utf-8''{encoded}"
        if encoded != filename
        else f'attachment; filename="{filename}"'
    )
    return Response(
        content=content,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": disposition},
    )
