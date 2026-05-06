"""
知识库检索模块
使用 BM25 替代简单关键词匹配，词频越稀有权重越高
"""
import json
import os
import jieba
from rank_bm25 import BM25Okapi

KB_DIR = os.path.dirname(__file__)


def _load_all():
    """加载所有知识库文件"""
    records = []
    for fname in ["candidates.json", "company_policy.json", "past_meetings.json"]:
        path = os.path.join(KB_DIR, fname)
        try:
            with open(path, "r", encoding="utf-8") as f:
                for item in json.load(f):
                    item["_source"] = fname.replace(".json", "")
                    records.append(item)
        except Exception:
            pass
    return records


def _record_to_text(rec: dict) -> str:
    """把一条记录的所有文字字段拼成一个字符串"""
    parts = [
        rec.get("name", ""),
        rec.get("title", ""),
        rec.get("summary", ""),
        rec.get("content", ""),
        rec.get("notes", ""),
        rec.get("evaluation", ""),
        rec.get("position", ""),
        " ".join(rec.get("tags", [])),
        " ".join(rec.get("participants", [])),
        " ".join(rec.get("skills", [])),
    ]
    # 展开嵌套列表（experience / projects / education）
    for exp in rec.get("experience", []):
        parts.append(exp.get("company", "") + " " + exp.get("description", ""))
    for proj in rec.get("projects", []):
        parts.append(proj.get("name", "") + " " + proj.get("description", ""))
        parts += proj.get("tech_stack", [])
    for edu in rec.get("education", []):
        parts.append(edu.get("school", "") + " " + edu.get("major", ""))
    return " ".join(p for p in parts if p)


def _tokenize(text: str) -> list:
    """中文分词（jieba）+ 英文按空格切"""
    return list(jieba.cut(text.lower()))


def search(query: str, top_k: int = 3) -> list:
    """BM25 检索，返回 top_k 条最相关记录"""
    records = _load_all()
    if not records:
        return []

    # 建立语料库
    corpus = [_tokenize(_record_to_text(r)) for r in records]
    bm25   = BM25Okapi(corpus)

    # 查询分词
    query_tokens = _tokenize(query)
    scores = bm25.get_scores(query_tokens)

    # 取 top_k（过滤掉分数为 0 的）
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    results = []
    for idx, score in ranked[:top_k]:
        if score > 0:
            results.append(records[idx])

    return results


def format_for_prompt(results: list) -> str:
    """把检索结果格式化成给 LLM 的文本"""
    if not results:
        return "（未找到相关历史记录）"

    lines = []
    for rec in results:
        source = rec.get("_source", "")
        if source == "candidates":
            lines.append(
                f"【候选人记录】{rec.get('name','')} | {rec.get('date','')} | "
                f"应聘：{rec.get('position','')} | 评估：{rec.get('evaluation','')}\n"
                f"  {rec.get('summary','')}\n  备注：{rec.get('notes','')}"
            )
        elif source == "company_policy":
            lines.append(
                f"【公司政策】{rec.get('title','')}\n  {rec.get('content','')}"
            )
        elif source == "past_meetings":
            lines.append(
                f"【历史会议】{rec.get('date','')} {rec.get('title','')} | "
                f"参与：{', '.join(rec.get('participants',[]))}\n"
                f"  {rec.get('summary','')}"
            )
    return "\n\n".join(lines)


if __name__ == "__main__":
    test_queries = ["王浩 补贴 租房", "转正 政策", "高并发 分布式", "上周会议进度"]
    for q in test_queries:
        print(f"\n[查询] {q}")
        results = search(q)
        print(format_for_prompt(results))
        print("-" * 40)
