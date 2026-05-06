import os
import sys
import json
import datetime
import threading

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
os.environ["no_proxy"] = "localhost,127.0.0.1"

# ── cuDNN DLL 路径（必须在任何 ctranslate2/faster-whisper import 之前）──
_cudnn_dirs = [
    r"D:\anaconda\Lib\site-packages\nvidia\cudnn\bin",
    r"D:\anaconda\Lib\site-packages\nvidia\cublas\bin",
    r"D:\anaconda\Lib\site-packages\ctranslate2",
]
os.environ["PATH"] = ";".join(_cudnn_dirs) + ";" + os.environ.get("PATH", "")

import gradio as gr
import stt
from knowledge_base.retriever import search, format_for_prompt
from resume_parser import extract_text, parse_resume, save_candidate, format_preview

# ── API 配置 ──────────────────────────────────────────────
API_KEY = os.environ.get("QWEN_API_KEY", "")  # 请设置环境变量 QWEN_API_KEY
MODEL   = "qwen3.6-flash-2026-04-16"

# ── 关键词高亮 ────────────────────────────────────────────
KEYWORDS = {
    "风险": "#e74c3c", "问题": "#e67e22", "困难": "#e67e22",
    "deadline": "#e74c3c", "截止": "#e74c3c",
    "确认": "#27ae60", "同意": "#27ae60", "决定": "#27ae60",
    "负责": "#2980b9", "跟进": "#2980b9", "落实": "#2980b9",
    "重要": "#e74c3c", "关键": "#e74c3c",
}

def highlight(text: str) -> str:
    for word, color in KEYWORDS.items():
        text = text.replace(
            word,
            f'<span style="color:{color};font-weight:bold;background:#fff3cd;'
            f'border-radius:3px;padding:0 2px">{word}</span>'
        )
    return text


# ── 共享状态 ──────────────────────────────────────────────
meeting_log           = []
current_candidate     = {"name": ""}   # 当前面试候选人
_last_saved_count     = {"n": 0}
_auto_save_path       = {"path": ""}
_parsed_resume        = {"data": None}

KB_PATH = "F:/MeetMind/knowledge_base/candidates.json"


# ── 候选人列表 ────────────────────────────────────────────
def get_candidate_names() -> list:
    try:
        with open(KB_PATH, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        names = [c.get("name", "") for c in candidates if c.get("name")]
        return names if names else ["（暂无候选人）"]
    except Exception:
        return ["（暂无候选人）"]

def get_candidate_info(name: str) -> dict:
    try:
        with open(KB_PATH, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        for c in candidates:
            if c.get("name") == name:
                return c
    except Exception:
        pass
    return {}


# ── 自动保存 ──────────────────────────────────────────────
def _auto_save_loop():
    MEETINGS_DIR = "F:/MeetMind/meetings"
    os.makedirs(MEETINGS_DIR, exist_ok=True)
    while True:
        threading.Event().wait(30)
        new_lines = meeting_log[_last_saved_count["n"]:]
        if not new_lines:
            continue
        if not _auto_save_path["path"]:
            ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            name = current_candidate["name"] or "unknown"
            _auto_save_path["path"] = os.path.join(MEETINGS_DIR, f"interview_{name}_{ts}.md")
            header = f"# 面试记录 — {name}  {ts}\n\n"
        else:
            header = ""
        try:
            with open(_auto_save_path["path"], "a", encoding="utf-8") as f:
                if header:
                    f.write(header)
                f.write("\n".join(new_lines) + "\n")
            _last_saved_count["n"] = len(meeting_log)
        except Exception as e:
            print(f"[自动保存失败] {e}", flush=True)

def _start_auto_save():
    threading.Thread(target=_auto_save_loop, daemon=True).start()


# ── STT ───────────────────────────────────────────────────
def on_transcript(timestamp: str, text: str):
    meeting_log.append(f"[{timestamp}] {text}")

def start_stt():
    _start_auto_save()
    threading.Thread(
        target=stt.start,
        kwargs={"on_transcript_callback": on_transcript, "model_size": "medium"},
        daemon=True,
    ).start()

_last_transcript_html = {"html": "", "count": 0}

def get_transcript_html() -> str:
    # 内容没变就返回缓存，避免 DOM 重绘闪烁
    if len(meeting_log) == _last_transcript_html["count"]:
        return _last_transcript_html["html"]
    if not meeting_log:
        html = '<p style="color:#aaa;font-style:italic">（等待发言...）</p>'
    else:
        lines = [
            f'<p style="margin:4px 0;font-size:14px">{highlight(line)}</p>'
            for line in meeting_log
        ]
        html = "".join(lines)
    _last_transcript_html["html"]  = html
    _last_transcript_html["count"] = len(meeting_log)
    return html


# ── 当前候选人状态栏 ──────────────────────────────────────
def get_candidate_banner() -> str:
    name = current_candidate["name"]
    if not name:
        return (
            '<div style="background:#fff3cd;border:1px solid #ffc107;border-radius:8px;'
            'padding:10px 16px;color:#856404;">'
            '⚠️ 尚未选择候选人，请先在「候选人管理」上传简历并保存，或在下方选择候选人。'
            '</div>'
        )
    info = get_candidate_info(name)
    position = info.get("position", "未知职位")
    return (
        f'<div style="background:#d4edda;border:1px solid #28a745;border-radius:8px;'
        f'padding:10px 16px;color:#155724;">'
        f'🎯 当前面试候选人：<strong>{name}</strong>　应聘职位：{position}'
        f'</div>'
    )

def auto_save_status() -> str:
    if not _auto_save_path["path"]:
        return "💾 自动保存：等待首条记录..."
    saved   = _last_saved_count["n"]
    total   = len(meeting_log)
    fname   = os.path.basename(_auto_save_path["path"])
    unsaved = total - saved
    if unsaved == 0:
        return f"💾 自动保存：已同步 {saved} 行 → {fname}"
    return f"💾 自动保存：{saved} 行已同步，{unsaved} 行待保存 → {fname}"


# ── 选择候选人（Tab2 切换用）────────────────────────────────
def select_candidate(name: str):
    if name and name != "（暂无候选人）":
        current_candidate["name"] = name
    return get_candidate_banner()


# ── LLM Worker ───────────────────────────────────────────
_llm_worker = None

def _start_llm_worker():
    global _llm_worker
    import subprocess
    _llm_worker = subprocess.Popen(
        [sys.executable, "F:/MeetMind/api_worker_persistent.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    ready_line = _llm_worker.stdout.readline()
    ready = json.loads(ready_line)
    if ready.get("ready"):
        print("[LLM Worker] 已就绪", flush=True)
    else:
        print("[LLM Worker] 启动异常：", ready_line, flush=True)

def call_llm(prompt: str) -> str:
    if _llm_worker is None:
        raise RuntimeError("LLM Worker 尚未启动")
    payload = json.dumps({"key": API_KEY, "model": MODEL, "prompt": prompt},
                         ensure_ascii=False)
    _llm_worker.stdin.write(payload + "\n")
    _llm_worker.stdin.flush()
    result_line = _llm_worker.stdout.readline()
    result = json.loads(result_line)
    if not result.get("ok"):
        raise RuntimeError(result.get("error", "未知错误"))
    return result["content"]


# ── 问答 ──────────────────────────────────────────────────
def _format_candidate_info(info: dict) -> str:
    """把候选人结构化数据转成可读文本"""
    if not info:
        return "（未找到候选人简历）"
    lines = []
    lines.append(f"姓名：{info.get('name', '')}　应聘职位：{info.get('position', '')}")
    edu = info.get("education", [])
    if edu:
        lines.append("教育背景：" + "；".join(
            f"{e.get('school','')} {e.get('degree','')} {e.get('major','')}" for e in edu))
    skills = info.get("skills", [])
    if skills:
        lines.append("技能：" + "、".join(skills))
    for exp in info.get("experience", []):
        lines.append(f"工作：{exp.get('company','')} | {exp.get('role','')} | {exp.get('duration','')}")
        lines.append(f"  {exp.get('description','')}")
    for proj in info.get("projects", []):
        lines.append(f"项目：{proj.get('name','')}（{'、'.join(proj.get('tech_stack',[]))}）")
        lines.append(f"  {proj.get('description','')}")
    return "\n".join(lines)


def chat(question: str, history: list):
    if not question.strip():
        return history, ""
    context = "\n".join(meeting_log[-50:]) or "（暂无面试记录）"
    name    = current_candidate["name"]

    # 优先直接取当前候选人简历，避免 BM25 检索到其他人
    if name:
        info       = get_candidate_info(name)
        kb_result  = _format_candidate_info(info)
    else:
        kb_result  = format_for_prompt(search(question, top_k=2))

    prompt = f"""你是智能面试助手，正在辅助面试候选人【{name or '未知'}】，请基于以下信息简洁回答。

【候选人简历】
{kb_result}

【本次面试记录】
{context}

【问题】{question}"""
    try:
        answer = call_llm(prompt)
    except Exception as e:
        answer = f"[错误] {e}"
    return list(history) + [[question, answer]], ""

def generate_summary():
    if not meeting_log:
        return [["系统", "暂无面试记录，请先开始面试。"]]
    context = "\n".join(meeting_log)
    name    = current_candidate["name"] or "未知候选人"
    prompt  = f"""请根据以下面试记录为候选人【{name}】生成结构化面试纪要：

1. **主要考察点**（2-4条）
2. **候选人核心回答**（关键问题的作答摘要）
3. **待跟进问题**
4. **初步印象**

## 面试记录
{context}"""
    try:
        summary = call_llm(prompt)
    except Exception as e:
        summary = f"生成失败：{e}"
    return [["面试纪要", summary]]

def export_meeting():
    if not meeting_log:
        return "⚠️ 暂无记录可导出"
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    name = current_candidate["name"] or "unknown"
    path = _auto_save_path["path"] or os.path.join(
               "F:/MeetMind/meetings", f"interview_{name}_{ts}.md")
    content = f"# 面试记录 — {name}  {ts}\n\n" + "\n".join(meeting_log) + "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    _last_saved_count["n"] = len(meeting_log)
    if not _auto_save_path["path"]:
        _auto_save_path["path"] = path
    return f"✅ 已保存：{path}"


def end_interview():
    """结束本次面试：保存记录并重置状态，为下一位候选人做准备"""
    if not meeting_log:
        return "⚠️ 暂无记录", get_candidate_banner()

    # 先保存
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    name = current_candidate["name"] or "unknown"
    path = _auto_save_path["path"] or os.path.join(
               "F:/MeetMind/meetings", f"interview_{name}_{ts}.md")
    content = f"# 面试记录 — {name}  {ts}\n\n" + "\n".join(meeting_log) + "\n"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    saved_path = path

    # 重置本次面试状态
    meeting_log.clear()
    _last_saved_count["n"] = 0
    _auto_save_path["path"] = ""
    current_candidate["name"] = ""

    msg = f"✅ 面试已结束，记录已保存：{saved_path}\n麦克风持续监听中，可开始下一位候选人面试。"
    return msg, get_candidate_banner()


# ── 简历上传与保存 ────────────────────────────────────────
def handle_upload(file):
    if file is None:
        return "请先上传文件", "（上传文件后显示）"
    try:
        file_path = file if isinstance(file, str) else file.name
        print(f"[简历上传] {file_path}", flush=True)
        raw  = extract_text(file_path)
        data = parse_resume(raw, call_llm)
        _parsed_resume["data"] = data
        preview = format_preview(data)
        return "✅ 解析成功，请确认信息后点击保存", preview
    except Exception as e:
        import traceback; traceback.print_exc()
        _parsed_resume["data"] = None
        return f"❌ 解析失败：{e}", "（解析出错）"

def handle_save():
    if not _parsed_resume["data"]:
        return "⚠️ 请先上传并解析简历", gr.Dropdown()
    try:
        path = save_candidate(_parsed_resume["data"])
        name = _parsed_resume["data"].get("name", "未知")
        # 保存后自动设为当前候选人
        current_candidate["name"] = name
        _parsed_resume["data"] = None
        names = get_candidate_names()
        return f"✅ {name} 已保存，并已设为当前面试候选人", gr.Dropdown(choices=names, value=name)
    except Exception as e:
        return f"❌ 保存失败：{e}", gr.Dropdown()


# ── 面试报告 ──────────────────────────────────────────────
def generate_report(candidate_name: str):
    if not candidate_name or candidate_name == "（暂无候选人）":
        return "⚠️ 请先选择候选人", ""
    if not meeting_log:
        return "⚠️ 暂无面试记录，请先完成面试", ""
    info = get_candidate_info(candidate_name)
    if not info:
        return f"⚠️ 未找到 {candidate_name} 的信息", ""

    edu_str  = "；".join(
        f"{e.get('school','')} {e.get('degree','')} {e.get('major','')}"
        for e in info.get("education", [])
    )
    exp_str  = "\n".join(
        f"- {e.get('company','')} | {e.get('role','')} | {e.get('duration','')}\n  {e.get('description','')}"
        for e in info.get("experience", [])
    )
    proj_str = "\n".join(
        f"- {p.get('name','')}（{'、'.join(p.get('tech_stack',[]))}）：{p.get('description','')}"
        for p in info.get("projects", [])
    )
    skills   = "、".join(info.get("skills", []))
    transcript = "\n".join(meeting_log)

    prompt = f"""你是一位专业的 HR 和技术面试官，请根据候选人简历和面试记录生成结构化评估报告。

## 候选人基本信息
- 姓名：{info.get('name', '')}
- 应聘职位：{info.get('position', '')}
- 教育背景：{edu_str}
- 技能：{skills}

## 工作经历
{exp_str}

## 项目经历
{proj_str}

## 面试对话记录
{transcript}

## 请生成以下格式的评估报告

### 一、技术能力评估
### 二、表达与沟通
### 三、亮点（2-3条）
### 四、不足与风险（2-3条）
### 五、综合评分
- 技术能力：X / 10
- 沟通表达：X / 10
- 综合潜力：X / 10

### 六、录用建议
✅ 建议录用 / ⚠️ 建议复试 / ❌ 暂不录用（给出简短理由）"""

    try:
        report   = call_llm(prompt)
        ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        save_dir = "F:/MeetMind/meetings"
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"report_{candidate_name}_{ts}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# 面试评估报告 — {candidate_name}\n\n{report}")
        return f"✅ 报告已生成并保存：{path}", report
    except Exception as e:
        return f"❌ 生成失败：{e}", ""


# ════════════════════════════════════════════════════════
# Gradio 界面
# ════════════════════════════════════════════════════════
with gr.Blocks(title="智能面试助手", theme=gr.themes.Soft()) as demo:

    gr.Markdown("# 🤖 智能面试助手")

    with gr.Tabs():

        # ────────────────────────────────────────
        # Tab 1：候选人管理
        # ────────────────────────────────────────
        with gr.Tab("📋 候选人管理"):
            gr.Markdown("### 第一步：上传候选人简历")
            gr.Markdown("支持 PDF / Word，上传后自动解析结构化信息，确认无误后保存。**保存后自动切换为当前面试候选人。**")

            with gr.Row():
                with gr.Column(scale=1):
                    file_input   = gr.File(label="上传简历", file_types=[".pdf", ".docx", ".doc"])
                    parse_status = gr.Textbox(label="解析状态", interactive=False, max_lines=1)
                    save_btn     = gr.Button("💾 确认保存到知识库", variant="primary")
                    save_status  = gr.Textbox(label="保存状态", interactive=False, max_lines=1)

                with gr.Column(scale=2):
                    preview_box = gr.Markdown(value="（上传文件后显示解析结果）")

            # Tab3 的候选人下拉在这里声明，save 后同步更新
            # （实际组件在 Tab3 中，通过 outputs 联动）
            file_input.change(fn=handle_upload, inputs=file_input, outputs=[parse_status, preview_box])

        # ────────────────────────────────────────
        # Tab 2：实时面试
        # ────────────────────────────────────────
        with gr.Tab("🎙️ 实时面试"):

            # 候选人选择栏
            with gr.Row():
                t2_candidate_dd = gr.Dropdown(
                    choices=get_candidate_names(),
                    label="选择本次面试候选人",
                    scale=4,
                )
                t2_refresh_btn  = gr.Button("🔄 刷新", scale=1)
                t2_confirm_btn  = gr.Button("✅ 确认选择", variant="primary", scale=1)

            candidate_banner = gr.HTML(value=get_candidate_banner)

            gr.Markdown("---")

            with gr.Row():
                # 左栏：实时转写
                with gr.Column(scale=1):
                    gr.Markdown("### 📝 实时面试记录")
                    gr.HTML(value=get_transcript_html, every=2)
                    with gr.Row():
                        export_btn = gr.Button("📥 导出记录", variant="secondary", scale=1)
                        end_btn    = gr.Button("⏹️ 结束面试", variant="stop", scale=1)
                    export_status = gr.Textbox(label="", interactive=False, max_lines=1)
                    gr.Textbox(value=auto_save_status, every=10, label="", interactive=False, max_lines=1)

                # 右栏：AI 问答
                with gr.Column(scale=1):
                    gr.Markdown("### 💬 向助手提问")
                    chatbot = gr.Chatbot(label="对话记录", height=380, bubble_full_width=False)
                    with gr.Row():
                        question_box = gr.Textbox(placeholder="输入问题，按 Enter 发送...", label="", scale=4, lines=1)
                        send_btn     = gr.Button("发送", variant="primary", scale=1)
                    summary_btn = gr.Button("📋 一键生成面试纪要", variant="secondary")

            # 事件绑定
            def refresh_t2():
                return gr.Dropdown(choices=get_candidate_names())

            t2_refresh_btn.click(fn=refresh_t2, outputs=t2_candidate_dd)
            t2_confirm_btn.click(fn=select_candidate, inputs=t2_candidate_dd, outputs=candidate_banner)
            export_btn.click(fn=export_meeting, outputs=export_status)
            end_btn.click(fn=end_interview, outputs=[export_status, candidate_banner])
            send_btn.click(fn=chat, inputs=[question_box, chatbot], outputs=[chatbot, question_box])
            question_box.submit(fn=chat, inputs=[question_box, chatbot], outputs=[chatbot, question_box])
            summary_btn.click(fn=generate_summary, outputs=chatbot)

        # ────────────────────────────────────────
        # Tab 3：面试报告
        # ────────────────────────────────────────
        with gr.Tab("📊 面试报告"):
            gr.Markdown("### 第三步：生成面试评估报告")
            gr.Markdown("面试结束后，选择候选人，系统结合简历 + 本次面试记录自动生成报告。")

            with gr.Row():
                t3_candidate_dd = gr.Dropdown(
                    choices=get_candidate_names(),
                    value=current_candidate["name"] or None,
                    label="选择候选人",
                    scale=4,
                )
                t3_refresh_btn = gr.Button("🔄 刷新列表", scale=1)
                report_btn     = gr.Button("📊 生成面试报告", variant="primary", scale=2)

            report_status = gr.Textbox(label="状态", interactive=False, max_lines=1)
            report_output = gr.Markdown(value="（点击生成后显示报告）")

            def refresh_t3():
                name = current_candidate["name"]
                return gr.Dropdown(choices=get_candidate_names(), value=name or None)

            t3_refresh_btn.click(fn=refresh_t3, outputs=t3_candidate_dd)
            report_btn.click(fn=generate_report, inputs=t3_candidate_dd, outputs=[report_status, report_output])

    # 保存后同步更新 Tab2 和 Tab3 的候选人下拉
    save_btn.click(
        fn=handle_save,
        outputs=[save_status, t2_candidate_dd],
    )

    demo.load(fn=start_stt)


if __name__ == "__main__":
    _start_llm_worker()
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True)
