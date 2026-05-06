"""
常驻 LLM Worker 进程
在 CUDA 加载之前启动，全程监听 stdin，逐行处理请求
每行输入：JSON {"key":..., "model":..., "prompt":...}
每行输出：JSON {"ok": true, "content":...} 或 {"ok": false, "error":...}
"""
import sys
import json
import requests

def handle(data: dict) -> dict:
    try:
        resp = requests.post(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers={"Authorization": f"Bearer {data['key']}",
                     "Content-Type": "application/json"},
            json={"model": data["model"],
                  "messages": [{"role": "user", "content": data["prompt"]}],
                  "enable_thinking": False},
            timeout=90,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return {"ok": True, "content": content}
    except Exception as e:
        return {"ok": False, "error": str(e)}

if __name__ == "__main__":
    # 启动信号，让父进程知道 worker 已就绪
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            data   = json.loads(line)
            result = handle(data)
        except Exception as e:
            result = {"ok": False, "error": f"解析请求失败: {e}"}
        print(json.dumps(result, ensure_ascii=False), flush=True)
