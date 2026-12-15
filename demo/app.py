"""Gradio demo: görsel + soru -> ajanın adımları canlı, yanında baseline cevabı.

Çalıştırma:  python -m demo.app            (config.yaml'daki model)
             python -m demo.app --mock     (API anahtarsız arayüz denemesi)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time

import cv2
import gradio as gr
import numpy as np

from agent.ask import AUTO, GENERAL, InputError, normalize_image, route_by_rules, route_category
from agent.loop import Agent
from common.config import load_config
from common.dataset import format_question, load_items
from common.images import load_image
from common.llm import LLM
from common.types import Item

# auto: sorudan yönlendir (agent.ask.route_category); general: verifier yok, tüm araçlar
CATEGORIES = [AUTO, "ocr", "counting", "chart", GENERAL]


# ------------------------------------------------------------------ baseline
def baseline_answer(item: Item, image: np.ndarray, llm: LLM) -> str:
    """Kişi B'nin baseline'ı varsa onu kullan (baseline.baseline.answer(item, image, llm) -> str),
    yoksa aynı LLM ile tek seferlik basit bir çağrı yap."""
    try:
        from baseline.baseline import answer as b_answer  # type: ignore
        return str(b_answer(item, image=image, llm=llm))
    except ImportError:
        prompt = format_question(item) + "\n\nAnswer concisely with only the final answer."
        return llm.chat(prompt, images=[image], tag=f"demo_baseline:{item.id}").text.strip()


# ------------------------------------------------------------------ yardımcılar
def parse_options(text: str) -> dict:
    """'A: 3\nB: 7' veya 'A. 3; B. 7' -> {'A': '3', 'B': '7'}"""
    opts = {}
    for part in (text or "").replace(";", "\n").splitlines():
        part = part.strip()
        if len(part) >= 2 and part[0].upper() in "ABCD" and part[1] in ".:)-":
            opts[part[0].upper()] = part[2:].strip()
    return opts


def step_markdown(step) -> str:
    if step.tool == "answer":
        md = f"### {step.idx + 1}. Aday cevap: `{step.params.get('answer')}`\n"
    else:
        md = f"### {step.idx + 1}. `{step.tool}`\n"
    if step.thought:
        md += f"**Düşünce:** {step.thought}\n\n"
    if step.tool not in ("answer", "invalid", "error"):
        md += f"**Parametreler:** `{json.dumps(step.params, ensure_ascii=False)}`\n\n"
    if step.observation_text:
        md += f"**Gözlem:** {step.observation_text}\n\n"
    if step.verifier is not None:
        v = step.verifier
        if v.ok:
            label = "✅ ONAY"
        elif (v.evidence or {}).get("unverifiable"):
            label = "⚪ DOĞRULANAMADI (ret değil, cevap kabul edildi)"
        else:
            label = "❌ RED"
        md += f"**Verifier:** {label} — {v.reason}"
        if v.suggested_answer:
            md += f" (öneri: `{v.suggested_answer}`)"
        md += "\n\n"
    return md


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ------------------------------------------------------------------ uygulama
def make_runner(agent: Agent):
    """Gradio'nun çağırdığı generator: (adımlar_md, galeri, final, baseline, istatistik) üretir."""

    def run(image, question, options_text, category, max_steps, use_verifier, with_baseline):
        if image is None or not (question or "").strip():
            yield "Görsel ve soru gerekli.", [], "", "", ""
            return
        try:  # Gradio RGB(A)/gri verir -> BGR uint8, 3 kanal (alfa beyaza, 16-bit 8-bit'e, dev görsel küçültülür)
            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
            elif image.ndim == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            bgr = normalize_image(image)
            opts = parse_options(options_text)
            q = question.strip()
            # auto: kurallar; belirsizse ajanın LLM'iyle tek metin çağrısı. Diğerleri: kullanıcının seçimi
            need_llm = (category or AUTO) == AUTO and route_by_rules(q) is None
            route = route_category(q, opts, category or AUTO, agent.llm if need_llm else None)
        except InputError as e:
            yield f"**HATA:** {e}", [], "", "", ""
            return
        item = Item(id=f"demo_{int(time.time() * 1000)}", image_path="", question=q,
                    answer="", category=route.category, meta={"options": opts} if opts else {})
        use_verifier = bool(use_verifier and route.category != GENERAL)  # general: verifier yok

        pool = cf.ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(baseline_answer, item, bgr, agent.llm) if with_baseline else None
        log_md, gallery, final, stats = "", [], "", ""
        baseline = "çalışıyor..." if fut else "(kapalı)"
        try:
            for ev in agent.iter_run(item, max_steps=int(max_steps), use_verifier=use_verifier, image=bgr):
                if ev.kind == "step":
                    log_md += step_markdown(ev.step)
                    if ev.image is not None:
                        gallery.append((bgr_to_rgb(ev.image), f"adım {ev.step.idx + 1}: {ev.step.tool}"))
                    yield log_md, gallery, final, baseline, stats
                else:
                    r = ev.result
                    final = r.final_answer
                    stats = (f"kategori: **{route.label()}** · durma: **{r.stopped_by}** · adım: {len(r.steps)} · LLM çağrısı: {r.n_calls} · "
                             f"maliyet: ${r.cost_usd:.4f} · süre: {r.meta.get('elapsed_s')} sn")
            if fut:
                try:
                    baseline = fut.result()
                except Exception as e:  # noqa: BLE001
                    baseline = f"HATA: {e}"
            yield log_md, gallery, final, baseline, stats
        except Exception as e:  # noqa: BLE001
            yield log_md + f"\n\n**HATA:** {e}", gallery, final, baseline, stats
        finally:
            pool.shutdown(wait=False)

    return run


def build_app(config: dict) -> gr.Blocks:
    agent = Agent(config=config, run_id="demo")
    run = make_runner(agent)
    try:
        examples = {it.id: it for it in load_items()}
    except FileNotFoundError:
        examples = {}

    def load_example(item_id):
        it = examples.get(item_id)
        if it is None:
            return gr.update(), "", "", "ocr", ""
        opts = "\n".join(f"{k}: {v}" for k, v in it.meta.get("options", {}).items())
        return bgr_to_rgb(load_image(it.image_path)), it.question, opts, it.category, f"Gold: **{it.answer}**"

    with gr.Blocks(title="Agentic Visual Tool Chaining") as app:
        gr.Markdown("# Agentic Visual Tool Chaining with Verification\n"
                    f"Model: `{agent.llm.provider}/{agent.llm.model}` · "
                    f"Araçlar: {', '.join(sorted(agent.executor.registry)) or '(henüz yok)'}")
        with gr.Row():
            with gr.Column(scale=1):
                if examples:
                    ex = gr.Dropdown(choices=list(examples), label="Veri setinden örnek (opsiyonel)")
                image = gr.Image(type="numpy", label="Görsel")
                question = gr.Textbox(label="Soru", lines=2)
                options = gr.Textbox(label="Şıklar (opsiyonel, her satıra 'A: ...')", lines=4)
                gold = gr.Markdown()
                with gr.Row():
                    category = gr.Dropdown(CATEGORIES, value=AUTO, label="Kategori (auto: sorudan seç)")
                    max_steps = gr.Slider(1, 12, value=agent.default_max_steps, step=1, label="max_steps")
                with gr.Row():
                    use_verifier = gr.Checkbox(value=True, label="Verifier açık")
                    with_baseline = gr.Checkbox(value=True, label="Baseline'ı da çalıştır")
                btn = gr.Button("Çalıştır", variant="primary")
            with gr.Column(scale=2):
                with gr.Row():
                    final = gr.Textbox(label="Ajan final cevabı")
                    base = gr.Textbox(label="Baseline (tek seferlik VLM) cevabı")
                stats = gr.Markdown()
                gallery = gr.Gallery(label="Ara görseller", columns=4, height=260)
                steps_md = gr.Markdown(label="Adımlar")
        if examples:
            ex.change(load_example, ex, [image, question, options, category, gold])
        btn.click(run, [image, question, options, category, max_steps, use_verifier, with_baseline],
                  [steps_md, gallery, final, base, stats])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock", action="store_true", help="LLM yerine mock (arayüz denemesi)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, {"llm": {"provider": "mock", "model": "mock"}} if args.mock else None)
    build_app(cfg).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
