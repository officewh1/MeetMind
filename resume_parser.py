"""
简历解析模块
支持 PDF / Word，提取纯文字后交给 LLM 结构化
"""
import json
import os
import docx
from pypdf import PdfReader


def extract_text(file_path: str) -> str:
    """从 PDF 或 Word 文件提取纯文字"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
        text = "\n".join(text_parts)
        if not text.strip():
            raise ValueError("PDF 中未提取到文字，可能是扫描件或图片格式，请改用 Word 版简历")
        return text

    elif ext in (".docx", ".doc"):
        doc = docx.Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    else:
        raise ValueError(f"不支持的文件格式：{ext}，请上传 PDF 或 Word 文件")


def parse_resume(raw_text: str, call_llm_fn) -> dict:
    """
    调用 LLM 将简历文字解析为结构化 JSON
    call_llm_fn: 传入 app.py 里的 call_llm 函数
    """
    prompt = f"""请从以下简历文字中提取结构化信息，严格按 JSON 格式返回，不要输出任何其他内容。

JSON 格式如下：
{{
  "name": "姓名",
  "phone": "电话（没有填空字符串）",
  "email": "邮箱",
  "position": "应聘职位",
  "education": [
    {{"school": "学校", "degree": "学历", "major": "专业", "year": "毕业年份"}}
  ],
  "experience": [
    {{"company": "公司", "role": "职位", "duration": "时间段", "description": "主要工作内容"}}
  ],
  "skills": ["技能1", "技能2"],
  "projects": [
    {{"name": "项目名", "description": "项目描述", "tech_stack": ["技术1", "技术2"]}}
  ],
  "self_intro": "自我评价（没有填空字符串）"
}}

简历内容：
{raw_text}"""

    result = call_llm_fn(prompt)

    # 提取 JSON 部分（LLM 有时会在前后加说明文字）
    start = result.find("{")
    end   = result.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError("LLM 未返回有效 JSON")
    return json.loads(result[start:end])


def save_candidate(data: dict, kb_dir: str = "F:/MeetMind/knowledge_base") -> str:
    """将候选人信息追加/更新到 candidates.json"""
    path = os.path.join(kb_dir, "candidates.json")

    with open(path, "r", encoding="utf-8") as f:
        candidates = json.load(f)

    # 同名候选人覆盖，否则追加
    name = data.get("name", "未知")
    for i, c in enumerate(candidates):
        if c.get("name") == name:
            candidates[i] = data
            break
    else:
        candidates.append(data)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(candidates, f, ensure_ascii=False, indent=2)

    return path


def format_preview(data: dict) -> str:
    """生成人类可读的预览文字（显示在 Gradio 里）"""
    lines = []
    lines.append(f"**姓名**：{data.get('name', '—')}")
    lines.append(f"**应聘职位**：{data.get('position', '—')}")
    lines.append(f"**电话**：{data.get('phone', '—')}　**邮箱**：{data.get('email', '—')}")

    edu = data.get("education", [])
    if edu:
        lines.append("\n**教育经历**")
        for e in edu:
            lines.append(f"- {e.get('school','')} {e.get('degree','')} {e.get('major','')} {e.get('year','')}")

    exp = data.get("experience", [])
    if exp:
        lines.append("\n**工作经历**")
        for e in exp:
            lines.append(f"- {e.get('company','')} | {e.get('role','')} | {e.get('duration','')}")
            lines.append(f"  {e.get('description','')}")

    skills = data.get("skills", [])
    if skills:
        lines.append(f"\n**技能**：{', '.join(skills)}")

    projects = data.get("projects", [])
    if projects:
        lines.append("\n**项目经历**")
        for p in projects:
            stack = ', '.join(p.get('tech_stack', []))
            lines.append(f"- **{p.get('name','')}**（{stack}）")
            lines.append(f"  {p.get('description','')}")

    intro = data.get("self_intro", "")
    if intro:
        lines.append(f"\n**自我评价**：{intro}")

    return "\n".join(lines)
